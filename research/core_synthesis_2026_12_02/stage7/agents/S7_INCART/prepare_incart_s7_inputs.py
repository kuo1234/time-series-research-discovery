#!/usr/bin/env python3
"""Label-free S7 INCART transfer inputs (plan + script; NOT executed yet).

For each of the 75 INCART records (D-B: first 40,000 points of the numeric
NPZ) this writes, under a fresh output directory:

* ``tokens/<stem>.npy``  layer-12 column means, float16 ``[663, 15, 896]``;
* ``scores/<stem>.npz``  six fixed S7 point scores (P4 order
  ``B0, R1a, R1b-x30, R1b-k3, R2, B0__T7_k3``) and ``PT``, float32 ``[40000]``;
* ``manifest.json``      hashes, geometry, provenance, ``labels_read: false``.

Only ``record_id, patient_id, cohort`` are read from the cohort CSV; the
eligibility/exclusion/label-status columns are never parsed, and no path under
``unsealed*``/``sealed`` is touched.  The formal backend reuses the S7 code
paths: S4_BENCH ``render_views`` + pinned ClipAD layer-12 P tokens, the P2
``column_average_layer12`` reduction, S7 ``score_preregistered_points`` (all
views as references, 663 < 1,500) and P4 ``p4_pt.point_expert``.

Default is ``--plan`` (prints what would run).  ``--execute`` additionally
requires ``--confirm-gpu-run``, host ``kuo``/``spark-3994``, and a shared GPU
slot 6–9 obtained through the same reservation as the P4 runner.
"""
from __future__ import annotations

import argparse
import json
import shutil
import socket
import sys
import time
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import incart_contract as c  # noqa: E402

HOME = Path.home()
CORE = HOME / "core2612"
DEFAULT_PATHS = {
    "cohort_csv": CORE / "S5_P4/inputs/incart_s5_cohorts_v1.csv",
    "patient_map": CORE / "S4_DATA/confirm_incart_v1/metadata/patient_map.csv",
    "numeric_manifest": CORE / "S4_DATA/confirm_incart_v1/metadata/numeric_manifest.json",
    "numeric_dir": CORE / "S4_DATA/confirm_incart_v1/numeric_npz",
    "output_dir": CORE / "S7_INCART_INPUTS_v1",
    # Same harness the P4 runner loads (repo stage4/harness); pin by SHA in the manifest.
    "harness_dir": c.AGENTS.parents[1] / "stage4/harness",
    "weights": HOME / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt",
}
COHORT_SHA256 = "28f7dc593a425fdf1299466d9c3fb48835273277953af1397b308b85034f3ff6"
ALLOWED_NPZ_KEYS = {"x", "record_id", "patient_id", "fs", "train_end"}
COHORT_COLUMNS = ["record_id", "patient_id", "cohort"]
EXPECTED_COHORTS = {"INCART-S": 34, "INCART-P": 16, "INCART-E_or_S4noPos": 25}
FORBIDDEN_PATH_PARTS = ("unsealed", "unsealed_s5", "sealed", "labels")


class Backend(Protocol):
    name: str

    def provenance(self) -> dict: ...

    def render_encode(self, record_id: str, x: np.ndarray, work: Path
                      ) -> tuple[np.ndarray, np.ndarray, str]: ...

    def visual_scores(self, record_id: str, tokens225: np.ndarray, starts: np.ndarray,
                      image_sha256: str, length: int, work: Path) -> dict[str, np.ndarray]: ...


def _assert_label_free_path(path: Path) -> None:
    parts = {p.lower() for p in Path(path).resolve().parts}
    bad = [p for p in FORBIDDEN_PATH_PARTS if p in parts]
    c.require(not bad, f"label-free preparation refuses path {path} ({bad})")


def build_source_index(
    *,
    cohort_csv: Path,
    patient_map: Path,
    numeric_dir: Path,
    crop_points: int = c.CROP_POINTS,
    expected_cohort_sha256: str | None = COHORT_SHA256,
    formal: bool = True,
) -> list[dict]:
    """Read-only, label-free source index: identity, patient, cohort, numeric hash."""
    for path in (cohort_csv, patient_map, numeric_dir):
        _assert_label_free_path(path)
    if expected_cohort_sha256 is not None:
        c.require(c.file_sha256(cohort_csv) == expected_cohort_sha256,
                  "INCART cohort CSV SHA-256 differs from the frozen S5 cohort")
    # Deliberately restrict columns: eligibility/exclusion/label status are label-derived.
    cohort = pd.read_csv(cohort_csv, usecols=COHORT_COLUMNS, dtype=str)
    cohort["patient_id"] = cohort.patient_id.map(c.normalize_patient)
    pmap = pd.read_csv(patient_map, usecols=["record_id", "patient_id"], dtype=str)
    pmap["patient_id"] = pmap.patient_id.map(c.normalize_patient)
    merged = cohort.merge(pmap, on="record_id", suffixes=("", "_map"), validate="one_to_one")
    c.require(len(merged) == len(cohort) and merged.patient_id.eq(merged.patient_id_map).all(),
              "cohort and patient_map disagree")
    if formal:
        c.require(len(cohort) == c.N_RECORDS and cohort.record_id.is_unique,
                  "INCART source index must contain 75 unique records")
        c.require(cohort.cohort.value_counts().to_dict() == EXPECTED_COHORTS,
                  "INCART cohort counts differ from the frozen S5 split")
    rows = []
    for row in merged.sort_values("record_id", kind="stable").itertuples(index=False):
        record_id = str(row.record_id)
        path = Path(numeric_dir) / f"{record_id}.npz"
        c.require(path.is_file(), f"missing numeric NPZ for {record_id}")
        with np.load(path, allow_pickle=False) as archive:
            keys = set(archive.files)
            c.require(keys <= ALLOWED_NPZ_KEYS and "x" in keys, f"{record_id}: NPZ schema")
            x = np.asarray(archive["x"], dtype=np.float64)
            src_record = str(np.asarray(archive["record_id"]).item())
            src_patient = c.normalize_patient(np.asarray(archive["patient_id"]).item())
            fs = float(np.asarray(archive["fs"]).item())
            train_end = int(np.asarray(archive["train_end"]).item())
        c.require(src_record == record_id and src_patient == row.patient_id,
                  f"{record_id}: NPZ identity differs from cohort/patient map")
        if formal:
            c.require(fs == c.SAMPLING_RATE_HZ and train_end == c.TRAIN_END,
                      f"{record_id}: violates the INCART numeric contract")
        c.require(x.ndim == 1 and len(x) >= crop_points, f"{record_id}: too short")
        crop = np.ascontiguousarray(x[:crop_points])
        c.require(np.isfinite(crop).all(), f"{record_id}: non-finite waveform")
        rows.append({
            "record_id": record_id,
            "patient_id": str(row.patient_id),
            "cohort": str(row.cohort),
            "numeric_npz_sha256": c.file_sha256(path),
            "source_length": int(len(x)),
            "length": int(crop_points),
            "crop_float64_sha256": c.sha256_bytes(crop.tobytes()),
            "_x": crop,
        })
    return rows


def column_average_layer12(tokens225: np.ndarray) -> np.ndarray:
    """Same reduction as ``encode_s7_p2_tokens.column_average_layer12``."""
    values = np.asarray(tokens225, dtype=np.float32)
    c.require(values.ndim == 3 and values.shape[1:] == (225, c.D_TOKEN),
              f"expected [N,225,896], got {values.shape}")
    c.require(np.isfinite(values).all(), "non-finite layer-12 tokens")
    return values.reshape(len(values), 15, 15, c.D_TOKEN).mean(axis=1).astype(np.float32)


def pt_scores(x: np.ndarray) -> np.ndarray:
    """P4-A2 PT expert (imported from S7_P4 so the definition cannot drift)."""
    p4_dir = c.AGENTS / "S7_P4"
    if str(p4_dir) not in sys.path:
        sys.path.insert(0, str(p4_dir))
    import p4_pt

    return np.asarray(p4_pt.point_expert(x), dtype=np.float32)


def prepare(
    rows: Sequence[Mapping],
    backend: Backend,
    output_dir: Path,
    *,
    scratch_dir: Path,
    formal: bool = True,
    pause=None,
) -> dict:
    """Create the INCART input set.  Refuses to reuse a non-empty output directory."""
    output_dir = Path(output_dir)
    _assert_label_free_path(output_dir)
    c.require(not (output_dir / "manifest.json").exists(), "inputs already finalised")
    (output_dir / "tokens").mkdir(parents=True, exist_ok=True)
    (output_dir / "scores").mkdir(parents=True, exist_ok=True)
    started = time.time()
    out_rows = []
    for index, row in enumerate(rows, 1):
        if pause is not None:
            pause()
        record_id = str(row["record_id"])
        stem = c.safe_stem(record_id)
        token_path = output_dir / "tokens" / f"{stem}.npy"
        score_path = output_dir / "scores" / f"{stem}.npz"
        c.require(not token_path.exists() and not score_path.exists(),
                  f"{record_id}: partial output exists; resume is not implemented")
        x = np.asarray(row["_x"], dtype=np.float64)
        length = int(row["length"])
        starts_expected = c.registered_starts(length)
        work = Path(scratch_dir) / stem
        work.mkdir(parents=True, exist_ok=True)
        try:
            t0 = time.perf_counter()
            tokens225, starts, image_sha = backend.render_encode(record_id, x, work)
            t1 = time.perf_counter()
            starts = np.asarray(starts, dtype=np.int64)
            c.require(np.array_equal(starts, starts_expected), f"{record_id}: 240/60 starts")
            c.require(tokens225.shape == (len(starts), 225, c.D_TOKEN), f"{record_id}: tokens")
            if formal:
                c.require(len(starts) == c.N_WINDOWS, f"{record_id}: expected 663 windows")
            visual = backend.visual_scores(record_id, tokens225, starts, image_sha, length, work)
            t2 = time.perf_counter()
            columns = column_average_layer12(tokens225).astype(np.float16)
            c.require(np.isfinite(columns).all(), f"{record_id}: fp16 token overflow")
            del tokens225
        finally:
            shutil.rmtree(work, ignore_errors=True)
        scores = {}
        for name in c.FIXED_SCORES:
            value = np.asarray(visual[name], dtype=np.float32)
            c.require(value.shape == (length,) and np.isfinite(value).all(),
                      f"{record_id}/{name}: invalid point score")
            scores[name] = value
        scores[c.PT_SCORE] = pt_scores(x)
        c.require(scores[c.PT_SCORE].shape == (length,), f"{record_id}: PT length")
        np.save(token_path, columns, allow_pickle=False)
        c.atomic_npz(score_path, scores)
        out_rows.append({
            "record_id": record_id,
            "patient_id": row["patient_id"],
            "cohort": row["cohort"],
            "length": length,
            "n_windows": int(len(starts)),
            "starts_sha256": c.array_sha256(starts),
            "numeric_npz_sha256": row["numeric_npz_sha256"],
            "crop_float64_sha256": row["crop_float64_sha256"],
            "image_sha256": image_sha,
            "token_file": f"tokens/{stem}.npy",
            "token_sha256": c.array_sha256(columns),
            "token_file_sha256": c.file_sha256(token_path),
            "score_file": f"scores/{stem}.npz",
            "score_file_sha256": c.file_sha256(score_path),
            "score_sha256": {k: c.array_sha256(v) for k, v in scores.items()},
            "seconds": {"render_encode": t1 - t0, "visual_scores": t2 - t1},
        })
        print(f"INCART S7 inputs {index}/{len(rows)} {record_id}", flush=True)
    ids = [r["record_id"] for r in out_rows]
    if formal:
        c.require(len(ids) == c.N_RECORDS, "incomplete INCART input set")
    manifest = {
        "schema": c.INPUT_SCHEMA,
        "status": "PASS_LABEL_FREE_INPUTS",
        "backend": backend.name,
        "synthetic": backend.name != "s7-formal",
        "crop_points": int(rows[0]["length"]) if rows else None,
        "window": c.WINDOW,
        "stride": c.STRIDE,
        "token_shape_per_record": [c.N_WINDOWS if formal else None, c.N_COLS, c.D_TOKEN],
        "token_dtype": "float16",
        "score_names": list(c.INPUT_SCORES),
        "record_ids_sha256": c.id_list_sha256(ids),
        "records": out_rows,
        "provenance": backend.provenance(),
        "code_sha256": {
            p.name: c.file_sha256(p) for p in (
                Path(__file__).resolve(), HERE / "incart_contract.py",
                c.AGENTS / "S7_P4/p4_pt.py",
            )
        },
        "labels_read": False,
        "label_paths_accessed": False,
        "eligibility_columns_read": False,
        "metrics_computed": False,
        "wall_seconds": time.time() - started,
        "created_utc": c.utc_now(),
    }
    manifest["manifest_sha256"] = c.atomic_json(output_dir / "manifest.json", manifest)
    return manifest


class S7FormalBackend:
    """Kuo-only GPU backend mirroring the S7 P1/P2 encoders.  Not run here."""

    name = "s7-formal"

    def __init__(self, args):
        import torch
        import open_clip

        self.args = args
        for path in (Path(args.harness_dir), c.AGENTS / "S7_P1", c.AGENTS / "S7_P2"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        import s4_vit4ts
        import s7_streaming_scores as store

        self.torch, self.s4, self.store = torch, s4_vit4ts, store
        c.require(torch.cuda.is_available(), "formal INCART encode requires CUDA")
        torch.cuda.set_per_process_memory_fraction(float(args.memory_fraction), device=0)
        torch.manual_seed(s4_vit4ts.SEED)
        np.random.seed(s4_vit4ts.SEED % (2**32))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        _mu, ClipAD, self.preprocess, self.draw_image, self.commit = s4_vit4ts.load_source(
            Path(args.upstream_src).expanduser().resolve(strict=True), args.expected_commit)
        weights = Path(args.weights).expanduser().resolve(strict=True)
        self.weight_sha = c.file_sha256(weights)
        c.require(self.weight_sha == s4_vit4ts.WEIGHTS_SHA256, "unexpected encoder weights")
        original = open_clip.create_model_and_transforms

        def pinned(model_name, *pos, **kw):
            if model_name == "ViT-B-16-plus-240" and kw.get("pretrained") == "laion400m_e31":
                kw["pretrained"] = str(weights)
            return original(model_name, *pos, **kw)

        open_clip.create_model_and_transforms = pinned
        self.model = ClipAD(model_name="ViT-B-16-plus-240", device=torch.device("cuda:0"),
                            image_size=(240, 240))
        self.model.eval()
        self.score_root = Path(args.scratch_dir) / "score_store"

    def provenance(self) -> dict:
        return {
            "host": socket.gethostname(),
            "upstream_commit": self.commit,
            "weights_sha256": self.weight_sha,
            "harness_s4_vit4ts_sha256": c.file_sha256(Path(self.s4.__file__)),
            "s7_streaming_scores_sha256": c.file_sha256(Path(self.store.__file__)),
            "renderer": "s4_vit4ts.render_views marker 0.1 (pinned ARM64 host)",
            "encoder_layer": 12,
            "reference_policy": "s7_p1.reference_ids (all views <= 1500)",
            "query_batch": int(self.args.query_batch),
            "ref_batch": int(self.args.ref_batch),
            "memory_fraction": float(self.args.memory_fraction),
            "encode_batch_size": int(self.args.batch_size),
        }

    def render_encode(self, record_id, x, work):
        torch = self.torch
        _z, images = self.s4.render_views(x, self.preprocess, self.draw_image, 0.1, work / "render")
        starts = np.arange(0, len(x) - c.WINDOW + 1, c.STRIDE, dtype=np.int64)
        image_sha = self.s4.array_sha256(images)
        tokens = np.empty((len(starts), 225, c.D_TOKEN), dtype=np.float32)
        with torch.no_grad():
            for lo in range(0, len(starts), int(self.args.batch_size)):
                hi = min(lo + int(self.args.batch_size), len(starts))
                batch = torch.from_numpy(np.ascontiguousarray(images[lo:hi], dtype=np.float32)
                                         ).to("cuda", dtype=torch.float32)
                _l, _m, patch, _e, _lm, _mm = self.model.encode_image(batch, self.s4.PATCH)
                tokens[lo:hi] = patch.squeeze(2).float().cpu().numpy()
        torch.cuda.synchronize()
        return tokens, starts, image_sha

    def visual_scores(self, record_id, tokens225, starts, image_sha256, length, work):
        meta = self.store.score_preregistered_points(
            tokens225, starts, series_id=f"INCART::{record_id}", series_length=length,
            image_sha256=image_sha256, score_dir=self.score_root, scratch_dir=work / "pcw",
            harness_dir=Path(self.args.harness_dir), query_batch=int(self.args.query_batch),
            ref_batch=int(self.args.ref_batch), device="cuda",
            provenance={"memory_fraction": float(self.args.memory_fraction)},
        )
        folder = self.store.score_store_dir(self.score_root, f"INCART::{record_id}")
        out = {}
        for arm in c.FIXED_SCORES:
            value = np.load(folder / f"{arm}.npy", allow_pickle=False)
            c.require(self.store.sha256_array(value)
                      == meta["point_scores"][arm]["point_score_sha256"], f"{record_id}/{arm} hash")
            out[arm] = value
        return out


def plan_text(paths: Mapping[str, Path]) -> str:
    return "\n".join([
        "S7 INCART label-free input plan (nothing is executed in --plan mode)",
        f"  read  cohort (record_id, patient_id, cohort only): {paths['cohort_csv']}",
        f"  read  patient map:                                {paths['patient_map']}",
        f"  read  numeric NPZ x[:40000] (75 files):            {paths['numeric_dir']}",
        "  never read: eligible/exclusion/labels_unsealed_s4 columns, sealed/, unsealed*/",
        f"  write tokens/ scores/ manifest.json under:         {paths['output_dir']}",
        "  per record: render 663 views -> ClipAD layer-12 P tokens [663,225,896] ->",
        "              S7 score_preregistered_points (keep B0,R1a,R1b-x30,R1b-k3,R2,B0__T7_k3)",
        "              + column means fp16 [663,15,896] + PT (p4_pt.point_expert)",
        "  GPU: one shared slot 6-9, memory fraction 0.05, P4 reservation rules",
    ])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for key, value in DEFAULT_PATHS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=Path, default=value)
    parser.add_argument("--scratch-dir", type=Path, default=CORE / "S7_INCART_SCRATCH_v1")
    parser.add_argument("--upstream-src", type=Path,
                        help="immutable 0be0fc5 upstream src tree used by the S7 P1/P2 encoders")
    parser.add_argument("--expected-commit", default="0be0fc5")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--query-batch", type=int)
    parser.add_argument("--ref-batch", type=int)
    parser.add_argument("--memory-fraction", type=float, default=0.05)
    parser.add_argument("--limit", type=int, help="pilot: first N records (not a final set)")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-gpu-run", action="store_true")
    args = parser.parse_args(argv)
    paths = {k: getattr(args, k) for k in DEFAULT_PATHS}
    print(plan_text(paths))
    if not args.execute:
        return 0
    c.require(args.confirm_gpu_run, "--execute also needs --confirm-gpu-run")
    c.require(socket.gethostname().split(".")[0] in ("kuo", "spark-3994"), "kuo only")
    c.require(args.query_batch and args.ref_batch,
              "--query-batch/--ref-batch must be copied from the DEV S7 scoring blocks")
    c.require(args.upstream_src is not None, "--upstream-src is required")
    rows = build_source_index(cohort_csv=args.cohort_csv, patient_map=args.patient_map,
                              numeric_dir=args.numeric_dir)
    if args.limit:
        rows = rows[: args.limit]
    sys.path.insert(0, str(c.AGENTS / "S7_P4"))
    from run_p4_unattended import reservation  # shared slot 6-9, 0.05, <=10 procs

    with reservation(False) as guard:
        backend = S7FormalBackend(args)
        manifest = prepare(rows, backend, args.output_dir, scratch_dir=args.scratch_dir,
                           formal=not args.limit, pause=guard)
    print(json.dumps({k: manifest[k] for k in ("status", "record_ids_sha256", "manifest_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
