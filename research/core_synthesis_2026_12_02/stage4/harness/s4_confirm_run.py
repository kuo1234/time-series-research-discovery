#!/usr/bin/env python3
"""Label-free runner for Stage 4 confirmation numeric inputs.

This module deliberately has no metrics or label loader. It reads only the
INCART numeric NPZ schema and the verified MCM Timestamp/Value exports.
Execution is opt-in. Before freeze, an explicit owner-directed override is
required; the default workflow is a label-free --dry-run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

import s4_baselines as baselines
import s4_vit4ts as vit


INCART_FIELDS = frozenset({"x", "record_id", "patient_id", "fs", "train_end"})
MCM_COLUMNS = (
    "dataset", "domain", "group_id", "series_id", "length", "values_path",
    "values_file_sha256", "raw_values_sha256_le_f64", "all_finite",
    "constant_or_degenerate",
)
CPU_METHODS = ["MatrixProfile", "Sub_PCA", "POLY", "IForest", "KShapeAD", "Sub_KNN"]
PREREG_CPU_METHODS = ["MatrixProfile", "Sub_PCA", "POLY", "IForest"]
PREREG_AUXILIARY_METHODS = [
    "discord_multiscale", "train_AB_join", "NUM_knn1_m4", "DIFF",
]
PREREG_ARM_READOUTS = {
    "ORIG": ["LMP", "PONLY"],
    "FIXED": ["LMP", "PONLY"],
    "AP_k3_ovl": ["LMP", "PONLY"],
    "AP_k3_ovl_PCW": ["LMP", "PONLY"],
    "AP_k3_ovl_W": ["PONLY"],
    "AP_k3_ovl_PC": ["PONLY"],
}
RARITY_ARM_READOUTS = {
    f"AP_x{int(round(fraction * 100)):02d}_ovl{suffix}": ["LMP", "PONLY"]
    for fraction in vit.RARITY_FRACTIONS
    for suffix in ("", "_PCW")
}
PREREG_PLUS_RARITY_ARM_READOUTS = {
    **PREREG_ARM_READOUTS,
    **RARITY_ARM_READOUTS,
}
DEFAULT_HOME = Path.home()
DEFAULT_INCART = DEFAULT_HOME / "core2612/S4_DATA/confirm_incart_v1/numeric_npz"
DEFAULT_MCM_ROOT = DEFAULT_HOME / "core2612/S4_DATA/confirm_v1"
DEFAULT_OUT = DEFAULT_HOME / "core2612/S4_DATA/confirm_v1/results/stage4_confirm_v1"
DEFAULT_UPSTREAM = DEFAULT_HOME / "core2612/S4_BENCH/code/upstream/src"
DEFAULT_WEIGHTS = (
    DEFAULT_HOME / ".claude-science-scratch/weights/"
    "vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_sha256(values: np.ndarray) -> str:
    canonical = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return hashlib.sha256(canonical.view(np.uint8)).hexdigest()


def z_array_sha256(values: np.ndarray) -> str:
    x = np.asarray(values, dtype=np.float64)
    scale = float(np.std(x))
    normalized = (x - float(np.mean(x))) / (scale if scale > 1e-12 else 1.0)
    return array_sha256(normalized)


def _is_true(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}


def _safe_path(path: Path, root: Path, *, expected_prefix: tuple[str, ...] | None = None) -> Path:
    root = root.expanduser().resolve(strict=True)
    resolved = path.expanduser().resolve(strict=True)
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"input path escapes its approved root: {path}") from exc
    if any(part.casefold() == "sealed" for part in relative.parts):
        raise ValueError(f"refusing sealed input path: {path}")
    if expected_prefix and tuple(relative.parts[:len(expected_prefix)]) != expected_prefix:
        raise ValueError(f"input is outside the approved values directory: {path}")
    return resolved


@dataclass
class ConfirmSeries:
    series_id: str
    dataset: str
    family: str
    group_id: str
    input_path: str
    input_format: str
    input_file_sha256: str
    input_npz_sha256: str | None
    length: int
    train_end: int | None
    n_views: int
    raw_sha256: str
    z_sha256: str
    x: np.ndarray = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_numeric_values(x: np.ndarray, *, series_id: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if not len(x):
        raise ValueError(f"{series_id}: empty numeric series")
    if not np.isfinite(x).all():
        raise ValueError(f"{series_id}: non-finite numeric values")
    if np.all(x == x[0]):
        raise ValueError(f"{series_id}: constant numeric series")
    return x


def load_incart_file(path: Path, root: Path) -> ConfirmSeries:
    safe = _safe_path(path, root)
    with np.load(safe, allow_pickle=False) as archive:
        keys = frozenset(archive.files)
        if keys != INCART_FIELDS:
            raise ValueError(
                f"{safe.name}: expected only {sorted(INCART_FIELDS)}, found {sorted(keys)}"
            )
        x = _validate_numeric_values(archive["x"], series_id=safe.stem)
        record_id = str(archive["record_id"].item())
        patient_id = str(archive["patient_id"].item())
        fs = float(archive["fs"].item())
        train_end = int(archive["train_end"].item())
    if not record_id or not patient_id or fs <= 0:
        raise ValueError(f"{safe.name}: invalid numeric metadata")
    if not 0 < train_end < len(x):
        raise ValueError(f"{safe.name}: train_end is outside the numeric series")
    npz_sha = file_sha256(safe)
    sid = f"CONFIRM::INCART::{record_id}"
    return ConfirmSeries(
        series_id=sid,
        dataset="Confirm-INCART",
        family="INCART",
        group_id=f"INCART_PATIENT::{patient_id}",
        input_path=str(safe),
        input_format="numeric_npz",
        input_file_sha256=npz_sha,
        input_npz_sha256=npz_sha,
        length=len(x),
        train_end=train_end,
        n_views=vit.views_for_length(len(x)),
        raw_sha256=array_sha256(x),
        z_sha256=z_array_sha256(x),
        x=x,
        metadata={"record_id": record_id, "patient_id": patient_id, "fs": fs},
    )


def read_mcm_values(path: Path, root: Path, *, expected_length: int,
                    expected_sha256: str) -> tuple[np.ndarray, Path, str]:
    safe = _safe_path(path, root, expected_prefix=("values", "mcm"))
    actual_sha256 = file_sha256(safe)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"{safe}: numeric values file hash differs from verified manifest")
    values: list[float] = []
    with safe.open("r", encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        header = next(rows, None)
        if header is None or [part.strip().casefold() for part in header] != ["timestamp", "value"]:
            raise ValueError(f"{safe}: expected exactly Timestamp and Value columns")
        for line_no, row in enumerate(rows, start=2):
            if len(row) != 2:
                raise ValueError(f"{safe}:{line_no}: expected exactly two numeric-export columns")
            # The first field is retained only as row structure; it is never
            # interpreted, joined, or used to derive any detector score.
            values.append(float(row[1]))
    x = _validate_numeric_values(np.asarray(values, dtype=np.float64), series_id=safe.name)
    if len(x) != int(expected_length):
        raise ValueError(f"{safe}: {len(x)} values; verified manifest expects {expected_length}")
    return x, safe, actual_sha256


def load_mcm_manifest(manifest_path: Path, mcm_root: Path) -> tuple[list[ConfirmSeries], list[dict]]:
    root = mcm_root.expanduser().resolve(strict=True)
    safe_manifest = _safe_path(manifest_path, root)
    frame = pd.read_csv(safe_manifest, usecols=list(MCM_COLUMNS))
    frame = frame[frame["dataset"].astype(str).eq("Microsoft Cloud Monitoring")]
    series: list[ConfirmSeries] = []
    excluded: list[dict] = []
    for row in frame.itertuples(index=False, name="MCMRow"):
        series_id = str(row.series_id)
        relative = Path(str(row.values_path))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{series_id}: unsafe verified values_path")
        input_path = _safe_path(root / relative, root, expected_prefix=("values", "mcm"))
        input_sha = file_sha256(input_path)
        n = int(row.length)
        reason = None
        if input_sha != str(row.values_file_sha256):
            reason = "numeric_file_hash_mismatch"
        elif n < vit.W:
            reason = "shorter_than_240_point_window"
        elif not _is_true(row.all_finite):
            reason = "verified_manifest_nonfinite"
        elif _is_true(row.constant_or_degenerate):
            reason = "verified_manifest_constant_or_degenerate"
        if reason:
            excluded.append({
                "series_id": f"CONFIRM::{series_id}",
                "group_id": str(row.group_id),
                "input_path": str(input_path),
                "input_file_sha256": input_sha,
                "input_npz_sha256": None,
                "length": n,
                "n_views": 0,
                "excluded_reason": reason,
            })
            continue
        x, safe, actual_sha = read_mcm_values(
            input_path, root, expected_length=n,
            expected_sha256=str(row.values_file_sha256),
        )
        raw_sha = array_sha256(x)
        if raw_sha != str(row.raw_values_sha256_le_f64):
            raise ValueError(f"{series_id}: numeric values hash differs from verified manifest")
        domain = str(row.domain)
        series.append(ConfirmSeries(
            series_id=f"CONFIRM::{series_id}",
            dataset="Confirm-MCM",
            family="MCM",
            group_id=str(row.group_id),
            input_path=str(safe),
            input_format="verified_tsv_timestamp_value",
            input_file_sha256=actual_sha,
            input_npz_sha256=None,
            length=len(x),
            train_end=None,
            n_views=vit.views_for_length(len(x)),
            raw_sha256=raw_sha,
            z_sha256=z_array_sha256(x),
            x=x,
            metadata={"domain": domain, "verified_manifest": str(safe_manifest)},
        ))
    return series, excluded


def code_hashes() -> tuple[dict[str, str], str]:
    here = Path(__file__).resolve().parent
    files = {
        "s4_confirm_run.py": Path(__file__).resolve(),
        "s4_vit4ts.py": here / "s4_vit4ts.py",
        "s4_nuisance.py": here / "s4_nuisance.py",
        "s4_baselines.py": here / "s4_baselines.py",
    }
    hashes = {name: file_sha256(path) for name, path in files.items()}
    bundle = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return hashes, bundle


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, default=str) + "\n")
    tmp.replace(path)


def _entry(series: ConfirmSeries) -> dict:
    return {
        "series_id": series.series_id,
        "dataset": series.dataset,
        "family": series.family,
        "group_id": series.group_id,
        "input_path": series.input_path,
        "input_format": series.input_format,
        "input_file_sha256": series.input_file_sha256,
        "input_npz_sha256": series.input_npz_sha256,
        "raw_values_sha256_le_f64": series.raw_sha256,
        "length": series.length,
        "train_end": series.train_end,
        "n_views": series.n_views,
        "estimated_image_forwards": series.n_views,
        "metadata": series.metadata,
        "status": "not_executed",
    }


def _build_model(torch, args):
    mu, ClipAD, preprocess, draw_image, head = vit.load_source(
        args.upstream_src, args.expected_commit
    )
    import open_clip

    create_model_and_transforms = open_clip.create_model_and_transforms

    def _create_pinned(model_name, *pos, **kw):
        if model_name == "ViT-B-16-plus-240" and kw.get("pretrained") == "laion400m_e31":
            kw["pretrained"] = str(args.weights_path)
        return create_model_and_transforms(model_name, *pos, **kw)

    open_clip.create_model_and_transforms = _create_pinned
    model = ClipAD(
        model_name="ViT-B-16-plus-240", device=torch.device("cuda"),
        image_size=(240, 240),
    )
    model.eval()
    return mu, model, preprocess, draw_image, head


def count_s4_gpu_processes(gpu_output: str, proc_root: Path = Path("/proc")) -> int:
    s4_gpu_pids = set()
    for line in gpu_output.splitlines():
        parts = [part.strip() for part in line.split(",", 1)]
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid, process_name = int(parts[0]), parts[1].lower()
        if "vllm" in process_name or "mps-server" in process_name:
            continue
        try:
            command = (proc_root / str(pid) / "cmdline").read_bytes().replace(
                b"\0", b" "
            ).decode(errors="replace")
        except OSError:
            command = ""
        if "/core2612/S4_" in command and "python" in command.lower():
            s4_gpu_pids.add(pid)
    return len(s4_gpu_pids)


def process_budget() -> dict:
    return vit.runtime_policy_snapshot()


def run_confirmation(args, series: list[ConfirmSeries], manifest: dict) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("confirmation ViT4TS execution requires CUDA")
    budgets = process_budget()
    available_gib = vit.host_available_gib()
    vit.validate_runtime_start(budgets, available_gib)
    args.query_batch, args.ref_batch = vit.scoring_blocks_for_policy(
        budgets, args.query_batch, args.ref_batch
    )
    memory_fraction = float(budgets["memory_fraction"])
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    torch.manual_seed(vit.SEED)
    np.random.seed(vit.SEED % (2**32))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    already = vit.own_ledger_forwards()
    planned = sum(s.n_views for s in series)
    if already + planned > vit.S4_BENCH_CUMULATIVE_FORWARD_CAP:
        raise RuntimeError(
            f"planned cumulative forwards {already}+{planned} exceed "
            f"S4_BENCH cap {vit.S4_BENCH_CUMULATIVE_FORWARD_CAP}"
        )
    model_context = _build_model(torch, args)
    mu, model, preprocess, draw_image, upstream_head = model_context
    manifest["execution"] = {
        "status": "running",
        **budgets,
        "host_available_gib": available_gib,
        "device": torch.cuda.get_device_name(0),
        "memory_fraction": memory_fraction,
        "prior_forward_total": already,
        "planned_forward": planned,
        "cumulative_forward_total": already + planned,
        "cumulative_forward_cap": vit.S4_BENCH_CUMULATIVE_FORWARD_CAP,
        "forward_cap_authorization": vit.S4_BENCH_FORWARD_CAP_AUTHORIZATION,
        "upstream_commit": upstream_head,
        "scoring_blocks": {
            "image_batch_size": args.batch_size,
            "query_batch": args.query_batch,
            "reference_batch": args.ref_batch,
        },
        "tf32_enabled_for_scoring_only": False,
        "tf32_coarse_fp32_refinement": False,
        "tf32_refinement_candidate_margin": None,
        "arm_profile": args.arms,
        "cpu_baseline_profile": args.arms,
        "cpu_baselines_deferred": bool(args.defer_cpu_baselines),
        "metrics_computed": False,
        "labels_read": False,
    }
    _atomic_json(args.manifest_out, manifest)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    vit_args = SimpleNamespace(
        out_dir=args.out_dir / "vit4ts",
        scratch_dir=args.scratch_dir,
        marker_size=0.1,
        batch_size=args.batch_size,
        query_batch=args.query_batch,
        ref_batch=args.ref_batch,
        exact_max_windows=1500,
        sample_refs=1500,
        profile_max_windows=3000,
        quantify_approx=False,
        tf32=False,
        tf32_refine=False,
        arms=args.arms,
        memory_fraction=memory_fraction,
        runtime_policy=budgets,
        host_available_gib=available_gib,
        code_sha256=manifest["code_bundle_sha256"],
        weights_sha256=manifest["weights_sha256"],
        package_versions=vit.package_versions(),
        _approx_quantified_count=0,
    )
    baselines.args_code_sha256 = manifest["code_bundle_sha256"]
    baselines.args_package_versions = baselines.package_versions()
    baseline_dir = args.out_dir / "baselines"
    results_by_id = {item["series_id"]: item for item in manifest["series"]}

    for item in series:
        record = {
            "x": item.x,
            "id": item.series_id,
            "sha256": np.asarray(item.raw_sha256),
            "z_sha256": np.asarray(item.z_sha256),
            "input_file_sha256": np.asarray(item.input_file_sha256),
            "meta": {
                "source_dataset": item.dataset,
                "source_file": item.input_path,
                "group_id": item.group_id,
                **item.metadata,
            },
        }
        t0 = time.perf_counter()
        status = "ok"
        try:
            gpu_result = vit.score_one(
                record, vit_args, mu, model, preprocess, draw_image, upstream_head
            )
        except Exception as exc:
            status = "failed"
            gpu_result = {
                "id": item.series_id,
                "status": "failed",
                "error": repr(exc),
                "n_forward": item.n_views,
                "failure_stage": getattr(vit_args, "_active_stage", "unknown"),
            }
        elapsed = time.perf_counter() - t0
        ledger_row = {
            "agent": "S4_BENCH",
            "utc": vit.datetime.now(vit.timezone.utc).isoformat(),
            "purpose": f"stage4-confirm-{args.arms}-v1:{item.series_id}",
            "n_forward": int(gpu_result.get("n_forward", item.n_views)),
            "gpu_seconds": float(gpu_result.get("gpu_seconds", elapsed)),
            "device": torch.cuda.get_device_name(0),
            "code_sha256": manifest["code_bundle_sha256"],
            "inputs_sha256": item.raw_sha256,
            "status": status,
            "failure_stage": gpu_result.get("failure_stage"),
            "cuda_peak_allocated_bytes": gpu_result.get("cuda_peak_allocated_bytes"),
            "cuda_peak_reserved_bytes": gpu_result.get("cuda_peak_reserved_bytes"),
        }
        vit.append_jsonl(vit.REMOTE_LEDGER, ledger_row)
        vit.append_jsonl(vit.LOCAL_PENDING, ledger_row)
        results_by_id[item.series_id]["vit4ts"] = gpu_result
        results_by_id[item.series_id]["status"] = status
        _atomic_json(args.manifest_out, manifest)
        if status != "ok":
            manifest["execution"]["status"] = "failed"
            _atomic_json(args.manifest_out, manifest)
            raise RuntimeError(f"confirmation ViT4TS failed; stopped without retry: {gpu_result}")
        if args.defer_cpu_baselines:
            results_by_id[item.series_id]["cpu_baselines"] = {
                "status": "deferred",
                "worker": "s4_confirm_cpu_worker.py",
            }
            _atomic_json(args.manifest_out, manifest)
            continue

        row = SimpleNamespace(
            id=item.series_id,
            dataset=item.dataset,
            family=item.family,
            T=item.length,
            train_end=item.train_end or 0,
            group_id=item.group_id,
        )
        cpu_t0 = time.perf_counter()
        prereg = args.arms in {"prereg", "prereg_plus_rarity"}
        selected_cpu_methods = PREREG_CPU_METHODS if prereg else CPU_METHODS
        selected_auxiliary_methods = PREREG_AUXILIARY_METHODS if prereg else None
        omitted_methods = {}
        if prereg:
            omitted_methods.update({
                "KShapeAD": "not in the PREREG confirmation baseline profile",
                "Sub_KNN": "not in the PREREG confirmation baseline profile",
                "lvl": "not in the PREREG confirmation baseline profile",
            })
        if item.train_end is None or item.train_end <= 0:
            omitted_methods["train_AB_join"] = (
                "no protocol-defined train prefix in the numeric MCM input"
            )
        try:
            baseline_result = baselines.run_one_array(
                row, item.x, item.raw_sha256, baseline_dir, selected_cpu_methods,
                include_auxiliary=True,
                input_npz_sha256=item.input_npz_sha256,
                input_file_sha256=item.input_file_sha256,
                include_train_ab_join=item.train_end is not None and item.train_end > 0,
                auxiliary_methods=selected_auxiliary_methods,
                omitted_methods=omitted_methods,
            )
            baseline_result["cpu_seconds"] = time.perf_counter() - cpu_t0
            results_by_id[item.series_id]["cpu_baselines"] = baseline_result
        except Exception as exc:
            results_by_id[item.series_id]["cpu_baselines"] = {
                "status": "failed", "error": repr(exc),
                "cpu_seconds": time.perf_counter() - cpu_t0,
            }
        _atomic_json(args.manifest_out, manifest)

    manifest["execution"]["status"] = "complete"
    manifest["execution"]["cpu_baselines_deferred"] = bool(args.defer_cpu_baselines)
    manifest["execution"]["metrics_computed"] = False
    manifest["execution"]["labels_read"] = False
    _atomic_json(args.manifest_out, manifest)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true",
                      help="list label-free inputs and estimated ViT image forwards only")
    mode.add_argument("--execute", action="store_true",
                      help="score numeric series without reading labels or computing metrics")
    ap.add_argument("--freeze-commit", default=None,
                    help="optional frozen code commit")
    ap.add_argument("--freeze-push-confirmed", action="store_true",
                    help="record that the frozen code was pushed")
    ap.add_argument("--owner-authorized-execute", action="store_true",
                    help="explicit owner authorization for a pre-freeze execution")
    ap.add_argument("--sources", nargs="+", choices=("incart", "mcm"),
                    default=("incart", "mcm"))
    ap.add_argument("--series-ids", nargs="*", default=None,
                    help="optional exact ID shard for parallel label-free execution")
    ap.add_argument("--incart-dir", type=Path, default=DEFAULT_INCART)
    ap.add_argument("--mcm-root", type=Path, default=DEFAULT_MCM_ROOT)
    ap.add_argument("--mcm-manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--manifest-out", type=Path, default=None)
    ap.add_argument("--scratch-dir", type=Path,
                    default=DEFAULT_HOME / "core2612/S4_BENCH/tmp/confirm_v1")
    ap.add_argument("--upstream-src", type=Path, default=DEFAULT_UPSTREAM)
    ap.add_argument("--expected-commit", default=vit.EXPECTED_COMMIT)
    ap.add_argument("--weights-path", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--query-batch", type=int, default=48)
    ap.add_argument("--ref-batch", type=int, default=512)
    ap.add_argument(
        "--arms", choices=("all", "prereg", "prereg_plus_rarity"), default="all",
        help=(
            "all detector arms, the preregistered confirmation subset, or "
            "prereg plus exploratory proportional-rarity arms"
        ),
    )
    ap.add_argument(
        "--defer-cpu-baselines", action="store_true",
        help="run ViT4TS only; execute the CPU baseline profile with s4_confirm_cpu_worker.py",
    )
    args = ap.parse_args()
    if args.execute:
        frozen_and_pushed = bool(args.freeze_commit and args.freeze_push_confirmed)
        if not frozen_and_pushed and not args.owner_authorized_execute:
            ap.error(
                "--execute before freeze requires --owner-authorized-execute; "
                "otherwise provide --freeze-commit and --freeze-push-confirmed"
            )
        if args.freeze_commit and len(args.freeze_commit) < 7:
            ap.error("--freeze-commit must be a commit hash or immutable revision")
        if args.freeze_push_confirmed and not args.freeze_commit:
            ap.error("--freeze-push-confirmed requires --freeze-commit")
    if not (1 <= args.batch_size <= 128):
        ap.error("--batch-size must be in [1,128]")
    if args.query_batch < 1 or args.ref_batch < 1:
        ap.error("--query-batch and --ref-batch must be positive")
    if args.mcm_manifest is None:
        args.mcm_manifest = args.mcm_root / "audit/confirm_series_label_free_v1_verified.csv"
    if args.manifest_out is None:
        args.manifest_out = args.out_dir / "confirm_run_manifest.json"
    return args


def main() -> None:
    args = parse_args()

    incart_root = args.incart_dir.expanduser().resolve(strict=True)
    if "sealed" in {part.casefold() for part in incart_root.parts}:
        raise ValueError("INCART numeric input root may not be inside a sealed directory")
    series: list[ConfirmSeries] = []
    excluded: list[dict] = []
    if "incart" in args.sources:
        for path in sorted(incart_root.glob("*.npz")):
            series.append(load_incart_file(path, incart_root))
    if "mcm" in args.sources:
        mcm_series, mcm_excluded = load_mcm_manifest(args.mcm_manifest, args.mcm_root)
        series.extend(mcm_series)
        excluded.extend(mcm_excluded)

    if args.series_ids is not None:
        requested = set(args.series_ids)
        available = {item.series_id for item in series}
        available.update(str(item["series_id"]) for item in excluded)
        unknown = sorted(requested - available)
        if unknown:
            raise ValueError(f"requested confirmation IDs are unknown: {unknown}")
        series = [item for item in series if item.series_id in requested]
        excluded = [item for item in excluded if str(item["series_id"]) in requested]

    ids = [item.series_id for item in series]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate confirmation series IDs")
    code_components, code_bundle = code_hashes()
    weights_path = args.weights_path.expanduser().resolve(strict=True)
    weights_sha = file_sha256(weights_path)
    if weights_sha != vit.WEIGHTS_SHA256:
        raise RuntimeError(f"unexpected ViT checkpoint SHA-256: {weights_sha}")

    out_dir = args.out_dir.expanduser().resolve()
    manifest_path = args.manifest_out.expanduser().resolve()
    for candidate in (out_dir, manifest_path):
        if "sealed" in {part.casefold() for part in candidate.parts}:
            raise ValueError("confirmation outputs may not be placed in a sealed directory")
    run_manifest = {
        "schema": "stage4-confirm-run-v1",
        "run_mode": "dry-run" if args.dry_run else "execute",
        "created_utc": vit.datetime.now(vit.timezone.utc).isoformat(),
        "metrics_computed": False,
        "labels_read": False,
        "sealed_paths_read": False,
        "freeze": {
            "commit": args.freeze_commit,
            "push_confirmed": bool(args.freeze_push_confirmed),
        },
        "execution_authorization": (
            "owner_directed_pre_freeze"
            if args.execute and args.owner_authorized_execute
            else "frozen_and_pushed" if args.execute else "dry_run"
        ),
        "code_sha256": code_components["s4_confirm_run.py"],
        "code_bundle_sha256": code_bundle,
        "code_components_sha256": code_components,
        "weights_path": str(weights_path),
        "weights_sha256": weights_sha,
        "expected_upstream_commit": args.expected_commit,
        "package_versions": {
            "vit4ts": vit.package_versions(),
            "cpu_baselines": baselines.package_versions(),
        },
        "input_roots": {
            "incart_numeric_npz": str(incart_root) if "incart" in args.sources else None,
            "mcm_root": str(args.mcm_root.resolve()) if "mcm" in args.sources else None,
            "mcm_verified_manifest": str(args.mcm_manifest.resolve()) if "mcm" in args.sources else None,
        },
        "cpu_baseline_profile": args.arms,
        "cpu_baselines_deferred": bool(args.defer_cpu_baselines),
        "cpu_baseline_methods": (
            PREREG_CPU_METHODS + PREREG_AUXILIARY_METHODS
            if args.arms in {"prereg", "prereg_plus_rarity"}
            else CPU_METHODS + [
                "discord_multiscale", "train_AB_join", "NUM_knn1_m4", "lvl", "DIFF"
            ]
        ),
        "vit4ts": {
            "arm_profile": args.arms,
            "arms": (
                list(
                    PREREG_PLUS_RARITY_ARM_READOUTS
                    if args.arms == "prereg_plus_rarity"
                    else PREREG_ARM_READOUTS
                )
                if args.arms in {"prereg", "prereg_plus_rarity"}
                else [
                    "ORIG", "FIXED", "AP_k1_ovl", "AP_k3_ovl", "AP_k1_ovl_PC",
                    "AP_k3_ovl_PC", "AP_k3_ovl_W", "AP_k3_ovl_PCW",
                    "AP_k3_ovl_NW", "AP_k3_ovl_NWP",
                ]
            ),
            "arm_readouts": (
                (
                    PREREG_PLUS_RARITY_ARM_READOUTS
                    if args.arms == "prereg_plus_rarity"
                    else PREREG_ARM_READOUTS
                )
                if args.arms in {"prereg", "prereg_plus_rarity"}
                else {name: ["LMP", "PONLY"] for name in (
                    "ORIG", "FIXED", "AP_k1_ovl", "AP_k3_ovl",
                    "AP_k1_ovl_PC", "AP_k3_ovl_PC", "AP_k3_ovl_W",
                    "AP_k3_ovl_PCW", "AP_k3_ovl_NW", "AP_k3_ovl_NWP",
                )}
            ),
            "rarity_fractional_lower_tail": (
                {
                    "fractions": list(vit.RARITY_FRACTIONS),
                    "per_query_count": "ceil(X * allowed_reference_count), clamped to >=1",
                    "aggregation": "mean of that many smallest per-window distances",
                    "reference_distance_matrix_reused": True,
                }
                if args.arms == "prereg_plus_rarity" else None
            ),
            "readouts": ["LMP", "PONLY"],
            "marker_size": 0.1,
            "window": vit.W,
            "stride": vit.STEP,
            "reference_policy": "exact_all_refs_through_1500_else_uniform_1500",
            "scoring_tf32": False,
            "tf32_coarse_fp32_refinement": False,
            "tf32_refinement_candidate_margin": None,
        },
        "series": [_entry(item) for item in series],
        "excluded_series": excluded,
        "total_series": len(series),
        "excluded_count": len(excluded),
        "planned_image_forwards": sum(item.n_views for item in series),
        "cumulative_forward_cap": vit.S4_BENCH_CUMULATIVE_FORWARD_CAP,
        "forward_cap_authorization": vit.S4_BENCH_FORWARD_CAP_AUTHORIZATION,
        "output_paths": {
            "vit4ts": str(out_dir / "vit4ts"),
            "baselines": str(out_dir / "baselines"),
            "manifest": str(manifest_path),
        },
    }
    if args.execute:
        for output_subdir in (out_dir / "vit4ts", out_dir / "baselines"):
            if output_subdir.exists() and any(output_subdir.iterdir()):
                raise RuntimeError(
                    f"refusing to overwrite existing confirmation outputs: {output_subdir}"
                )
        run_confirmation(args, series, run_manifest)
    else:
        _atomic_json(manifest_path, run_manifest)
        print(json.dumps({
            "run_mode": "dry-run",
            "series": len(series),
            "excluded": len(excluded),
            "planned_image_forwards": run_manifest["planned_image_forwards"],
            "manifest": str(manifest_path),
            "code_sha256": run_manifest["code_sha256"],
            "code_bundle_sha256": code_bundle,
            "weights_sha256": weights_sha,
            "metrics_computed": False,
            "labels_read": False,
            "sealed_paths_read": False,
        }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
