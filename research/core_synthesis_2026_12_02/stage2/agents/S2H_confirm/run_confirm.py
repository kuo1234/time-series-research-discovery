#!/usr/bin/env python3
"""S2H v2 pipeline with canonical-ledger-gated CONF2 and GENSMOKE CPU rehearsal.

``cpu-smoke`` only uses GENSMOKE fixtures and synthetic tokens. CONF2 data and
ViT forwards are reachable only through the explicit ``run-confirm`` mode.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = next(
    (p for p in HERE.parents if (p / "research/core_synthesis_2026_12_02").is_dir()),
    None,
)
if ROOT is None:
    ROOT = Path(os.environ.get("TSRD_CORE_ROOT", HERE))
OUT = HERE.resolve()
sys.path.insert(0, str(HERE))

import s2_fixture_v2 as fx  # noqa: E402

I96_LOCAL = ROOT / "research/i96_r1_temporal_refinement_2026_11_27/code"
I96_REMOTE = Path.home() / "i96_r1" / "code_v5"
S2C_LOCAL = ROOT / "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc"
S2C_REMOTE = OUT / "deps/s2c"
S2B_LOCAL = ROOT / "research/core_synthesis_2026_12_02/stage2/agents/S2B_routing"
LEDGER_DIR = ROOT / "research/core_synthesis_2026_12_02/stage2/ledger"
UPSTREAM_REMOTE = Path.home() / "vlm4ts_repo" / "src"
WEIGHTS = (
    Path.home()
    / ".claude-science-scratch/weights/"
    / "vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
)
MAX_BASES = 12
FROZEN_CONFIRM_BASE_COUNT = 9
FORWARDS_PER_BASE = fx.CONDITIONS_PER_BASE * fx.N_VIEWS
DET_FAR = 0.001
EVAL_FAR = 0.01
BOOT_N = 10_000
BOOTSTRAP_SEED = 202701010000
PREREG_CONFIRM_SHA256 = (
    "e126d04a7ddf4643ecd9879d850b31645f3d9d08c9183f3e6a295b34557143fe"
)
EXPECTED_RUNTIME_VERSIONS = {
    "numpy": "1.26.4",
    "torch": "2.13.0+cu130",
    "open_clip_torch": "3.2.0",
    "matplotlib": "3.10.7",
}
EXPECTED_PYTHON_EXECUTABLE = (
    Path.home() / "vlm4ts_phase_r/venv/bin/python3"
)

METHOD_CONTROLS = (
    "BASE_LMP",
    "BASE_P",
    "NUM_knn1_m4",
    "ZFUSE_NUM",
)
METHOD_CANDIDATES = (
    "STITCHED_PRESERVE_DET_TRIM_NUM",
    "PRESERVE_VIEWEX_DET_TRIM_NUM",
    "SCALE_SAFE_VIEWEX_DET_TRIM_NUM",
)
ALL_METHODS = METHOD_CONTROLS + METHOD_CANDIDATES
PRIMARY_METHOD = "STITCHED_PRESERVE_DET_TRIM_NUM"
SCOPE_DESCRIPTIONS = {
    "BUMP16_a0.5": (
        "短時程弱 BUMP scope check；獨立報告，不併入 primary 判定。"
    ),
    "VAR64_a0.06": (
        "局部變異弱事件 scope check；獨立報告，不併入 primary 判定。"
    ),
    "FREQ96_a0.1": (
        "局部頻率變化弱事件 scope check；獨立報告，不併入 primary 判定。"
    ),
}


def validate_candidate_methods(candidate_methods: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    methods = tuple(dict.fromkeys(str(name) for name in candidate_methods))
    if not methods:
        raise ValueError("at least one candidate method is required")
    unknown = sorted(set(methods) - set(METHOD_CANDIDATES))
    if unknown:
        raise ValueError(f"unsupported candidate methods: {unknown}")
    if PRIMARY_METHOD not in methods:
        raise ValueError(f"primary candidate {PRIMARY_METHOD} must be included")
    return methods


def verify_confirmation_prereg() -> tuple[Path, str]:
    candidates = (
        ROOT / "research/core_synthesis_2026_12_02/stage2/PREREG_CONFIRM.md",
        OUT / "PREREG_CONFIRM.md",
    )
    path = next((item for item in candidates if item.is_file()), None)
    if path is None:
        raise FileNotFoundError("frozen PREREG_CONFIRM.md is unavailable")
    actual = sha_file(path)
    if actual != PREREG_CONFIRM_SHA256:
        raise RuntimeError(
            f"PREREG_CONFIRM SHA mismatch: expected {PREREG_CONFIRM_SHA256}, got {actual}"
        )
    return path, actual


def confirmation_capacity(snapshot: dict) -> dict:
    """Read the canonical phase cap and currently unreserved capacity."""
    try:
        confirm = snapshot["summary"]["phase_caps"]["confirm"]
        cap = int(confirm["cap"])
        remaining = int(confirm["remaining"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "canonical snapshot lacks summary.phase_caps.confirm.cap/remaining"
        ) from exc
    if cap < 0 or remaining < 0 or remaining > cap:
        raise ValueError("canonical confirmation cap/remaining is invalid")
    return {
        "cap": cap,
        "remaining": remaining,
        "used_or_reserved": int(confirm.get("used_or_reserved", cap - remaining)),
        "max_whole_bases_now": min(MAX_BASES, remaining // FORWARDS_PER_BASE),
    }


def resolve_base_ids(n_bases: int) -> list[dict]:
    """Balance a 1–12 base plan over the three registered process families."""
    if not isinstance(n_bases, int) or not 1 <= n_bases <= MAX_BASES:
        raise ValueError(f"n_bases must be an integer in 1..{MAX_BASES}")
    return [
        {
            "family": fx.GENERATORS[index % len(fx.GENERATORS)],
            "seed": 202701010001 + index,
        }
        for index in range(n_bases)
    ]


def build_confirmation_plan(
    n_bases: int,
    candidate_methods: list[str] | tuple[str, ...],
    snapshot: dict,
) -> dict:
    methods = validate_candidate_methods(candidate_methods)
    if set(methods) != set(METHOD_CANDIDATES):
        raise ValueError("CONF2 candidates must exactly match frozen PREREG_CONFIRM.md")
    if n_bases != FROZEN_CONFIRM_BASE_COUNT:
        raise ValueError(
            f"frozen PREREG_CONFIRM.md requires exactly "
            f"{FROZEN_CONFIRM_BASE_COUNT} bases"
        )
    methods = METHOD_CANDIDATES
    prereg_path, prereg_sha = verify_confirmation_prereg()
    base_ids = resolve_base_ids(n_bases)
    capacity = confirmation_capacity(snapshot)
    planned = len(base_ids) * FORWARDS_PER_BASE
    if planned > capacity["remaining"]:
        raise ValueError(
            f"{n_bases} bases require {planned} forwards "
            f"({FORWARDS_PER_BASE}/base), but canonical confirm remaining is "
            f"{capacity['remaining']} (cap {capacity['cap']}); "
            f"at most {capacity['max_whole_bases_now']} whole bases fit"
        )
    family_counts = {
        family: sum(row["family"] == family for row in base_ids)
        for family in fx.GENERATORS
    }
    return {
        "status": "FROZEN",
        "preregistration": prereg_path.name,
        "prereg_sha256": prereg_sha,
        "seed_namespace": fx.CONF2_NAMESPACE,
        "base_ids": base_ids,
        "n_bases": n_bases,
        "candidate_methods": list(methods),
        "primary_method": PRIMARY_METHOD,
        "primary_endpoints": [
            "WS weak_local_ap",
            "WS strong_coverage_1pct",
            "WS shift128_inner64_coverage_1pct",
            "WS far_point_1pct",
            "WS fa_ep_per_1k_1pct",
            "WS vus_pr",
            "S strong_coverage_1pct",
            "S shift128_inner64_coverage_1pct",
            "N0/N1 and BEN_LVL/BEN_AMP false-alarm guardrails",
        ],
        "threshold_policy": "outer-LOBO; DET_FAR=0.001; evaluation FAR=0.01",
        "decision_rules": "followup2 22-item criteria; scope checks are secondary",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "planned_encode_forwards": planned,
        "canonical_confirm_cap": capacity["cap"],
        "canonical_confirm_remaining_at_plan": capacity["remaining"],
        "max_whole_bases_at_plan": capacity["max_whole_bases_now"],
        "family_counts": family_counts,
        "scope_descriptions": dict(SCOPE_DESCRIPTIONS),
        "max_encode_forwards": planned,
    }


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def scoped_output(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(OUT):
        raise ValueError(f"output must stay under the S2H directory: {OUT}")
    return resolved


def freeze_protocol_sha(path: Path) -> str:
    """Stable digest excluding the later render-gate hash addendum."""
    value = json.loads(path.read_text())
    value.pop("render_gate_sha256", None)
    return sha_json(value)


def validate_runtime_versions(actual: dict) -> None:
    mismatches = {
        name: {"expected": expected, "actual": actual.get(name)}
        for name, expected in EXPECTED_RUNTIME_VERSIONS.items()
        if actual.get(name) != expected
    }
    if mismatches:
        raise RuntimeError(f"unverified S2H runtime versions: {mismatches}")


def validate_python_executable(executable: str) -> None:
    expected = os.path.abspath(str(EXPECTED_PYTHON_EXECUTABLE))
    actual = os.path.abspath(executable)
    if actual != expected:
        raise RuntimeError(f"S2H must run with {expected}; got {actual}")


def runtime_manifest() -> dict:
    import torch

    try:
        open_clip_version = importlib.metadata.version("open_clip_torch")
    except importlib.metadata.PackageNotFoundError:
        try:
            open_clip_version = importlib.metadata.version("open-clip-torch")
        except importlib.metadata.PackageNotFoundError:
            open_clip_version = None
    runtime = {
        "python": platform.python_version(),
        "python_executable": os.path.abspath(sys.executable),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": importlib.import_module("matplotlib").__version__,
        "pillow": importlib.import_module("PIL").__version__,
        "torch": torch.__version__,
        "open_clip_torch": open_clip_version,
    }
    validate_runtime_versions(runtime)
    validate_python_executable(runtime["python_executable"])
    return runtime


def i96_sources() -> tuple[Path, Path]:
    code = I96_REMOTE if I96_REMOTE.is_dir() else I96_LOCAL
    vendor = code / "vendor_i94"
    if not vendor.is_dir():
        raise FileNotFoundError(f"i96 code/vendor_i94 not found under {code}")
    for entry in (str(vendor), str(code)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    return code, vendor


def render_case(case: dict) -> tuple[np.ndarray, np.ndarray]:
    i96_sources()
    import i94_pipeline as pl

    x = np.asarray(case["x"], dtype=np.float64)
    own = pl.Own()
    z = own(x)
    if z.shape != (fx.T,) or not np.isfinite(z).all():
        raise ValueError(f"invalid OWN transform for {case['name']}")
    imgs = np.stack(pl.render_series(x, own, pl.draw))
    if imgs.shape != (fx.N_VIEWS, 240, 240) or imgs.dtype != np.uint8:
        raise ValueError(f"renderer contract failed for {case['name']}: {imgs.shape}")
    return z, imgs


def plot_visibility_ok(
    images: np.ndarray,
    base_images: np.ndarray,
    events: list[dict],
) -> int:
    visible_count = 0
    for event in events:
        a, b = int(event["start"]), int(event["end"])
        visible = False
        for vi, start in enumerate(fx.STARTS):
            lo, hi = max(a, start), min(b, start + fx.WIN)
            if lo >= hi:
                continue
            c0 = max(0, lo - start - 1)
            c1 = min(fx.WIN, hi - start + 1)
            if np.any(images[vi, :, c0:c1] != base_images[vi, :, c0:c1]):
                visible = True
                break
        if not visible:
            continue
        visible_count += 1
    return visible_count


def distribution_summary(x: np.ndarray) -> dict:
    from scipy.ndimage import uniform_filter1d

    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean()
    denom = float(centered @ centered) + 1e-15
    acf = {}
    for lag in (1, 10, 60):
        acf[str(lag)] = float(centered[:-lag] @ centered[lag:] / denom)
    local_sd = np.sqrt(
        np.maximum(uniform_filter1d(centered**2, size=120, mode="nearest"), 0)
    )
    q01, q99 = np.quantile(x, (0.01, 0.99))
    chunk_ranges = np.asarray(
        [fx.robust_range(x[start:start + 360]) for start in range(0, fx.T, 360)],
        dtype=float,
    )
    return {
        "mean": float(np.mean(x)),
        "sd": float(np.std(x)),
        "q01_q99": float(q99 - q01),
        "acf": acf,
        "rolling_sd_q90_over_q10": float(
            np.quantile(local_sd, 0.9) / max(np.quantile(local_sd, 0.1), 1e-12)
        ),
        "robust_detrended_range_Rb": fx.robust_range(x),
        "chunk_Rb_360": chunk_ranges.tolist(),
        "chunk_Rb_max_over_min": float(chunk_ranges.max() / chunk_ranges.min()),
    }


def load_i94_fixture():
    _, vendor = i96_sources()
    import i94_fixture

    if Path(i94_fixture.__file__).resolve() != (vendor / "i94_fixture.py").resolve():
        raise RuntimeError("loaded i94 fixture is not the expected local vendor")
    return i94_fixture


def cpu_score_contract_smoke() -> dict:
    """Exercise score/stitch math on synthetic tokens; never constructs a ViT."""
    try:
        import torch
    except ImportError:
        return {"status": "SKIPPED_TORCH_UNAVAILABLE", "vit_forward": False}

    torch.set_num_threads(2)
    torch.manual_seed(fx.GENSMOKE_SEEDS[0])
    rng = np.random.default_rng(fx.GENSMOKE_SEEDS[0])
    fake_tokens = rng.standard_normal(
        (fx.N_VIEWS, 15, 15, 896), dtype=np.float32
    )
    P = torch.from_numpy(fake_tokens.reshape(fx.N_VIEWS, 225, 896))
    code, _vendor = i96_sources()
    sys.path.insert(0, str(UPSTREAM_REMOTE))
    import i94_pipeline as pl
    import i96_core as core
    import models.model_utils as mu
    from models.clip_vision import multi_scale_aggregation
    from models.model_utils import patch_scale

    reference = pl.ViT4TSScorer.__new__(pl.ViT4TSScorer)
    reference.torch = torch
    reference.mu = mu
    reference.msa = multi_scale_aggregation
    reference.MASK = patch_scale(image_size=(240, 240))
    reference_lmp = reference.arms(P, None, which=("OEWK",))["OEWK"]
    our_lmp_views, our_p_views = _token_score_views(fake_tokens)
    our_lmp = core.stitch(our_lmp_views, fx.STARTS, T_=fx.T)
    our_p = core.stitch(our_p_views, fx.STARTS, T_=fx.T)
    core_p = core.score_grid(
        torch.from_numpy(fake_tokens.reshape(fx.N_VIEWS, 15, 15, 896)),
        core.coarse_centres(),
        np.asarray(fx.STARTS),
    )
    lmp_error = float(np.max(np.abs(our_lmp - reference_lmp)))
    p_error = float(np.max(np.abs(our_p - core_p)))
    if lmp_error > 1e-6 or p_error > 1e-6:
        raise AssertionError(
            f"CPU score/stitch parity failed: LMP={lmp_error}, P={p_error}"
        )
    return {
        "status": "PASS_RANDOM_TOKEN_SCORE_CONTRACT",
        "token_source": "NumPy random tensor; not produced by ViT",
        "token_sha256": fx.array_sha(fake_tokens),
        "lmp_max_abs_vs_i94_pipeline": lmp_error,
        "p_max_abs_vs_i96_core": p_error,
        "vit_forward": False,
        "device": "cpu",
        "torch": torch.__version__,
        "source_sha256": {
            "i96_core.py": sha_file(code / "i96_core.py"),
            "i94_pipeline.py": sha_file(code / "vendor_i94/i94_pipeline.py"),
        },
    }


def cpu_s2b_interface_smoke(
    cases: dict,
    candidate_methods: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Run GENSMOKE raw cases through random-token scoring and S2B outer-LOBO."""
    try:
        import torch
    except ImportError:
        return {
            "status": "SKIPPED_TORCH_UNAVAILABLE",
            "vit_forward": False,
            "encode_forwards": 0,
            "conf2_generated": False,
        }

    torch.set_num_threads(2)
    i96_sources()
    sys.path.insert(0, str(UPSTREAM_REMOTE))
    import i96_core as core

    items = {}
    for (base, cond), case in sorted(cases.items()):
        raw = np.asarray(case["x"], dtype=np.float64)
        token_seed = int.from_bytes(
            hashlib.sha256(f"GENSMOKE_FAKE_TOKEN:{base}:{cond}".encode()).digest()[:8],
            "little",
        ) % (2**63 - 1)
        token_rng = np.random.default_rng(token_seed)
        fake_tokens = token_rng.standard_normal(
            (fx.N_VIEWS, 225, 896), dtype=np.float32
        )
        lmp_views, basep_views = _token_score_views(fake_tokens)
        lmp = np.asarray(
            core.stitch(lmp_views, fx.STARTS, T_=fx.T), dtype=np.float64
        )
        basep = np.asarray(
            core.stitch(basep_views, fx.STARTS, T_=fx.T), dtype=np.float64
        )
        del fake_tokens
        num = numeric_knn1_m4(raw)
        items[(base, cond)] = {
            "lmp_views": lmp_views,
            "lmp": lmp,
            "basep": basep,
            "tile": basep,  # S2B API placeholder; NUM-branch methods never read it.
            "num": num,
            "raw": raw,
        }
    s2b = load_s2b_modules()
    sources = code_source_manifest()
    methods = validate_candidate_methods(candidate_methods or METHOD_CANDIDATES)
    plan = {
        "candidate_methods": list(methods),
        "primary_method": PRIMARY_METHOD,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "s2b_source_sha256": sources["s2b"],
        "s2c_source_sha256": sources["s2c"],
    }
    smoke_bases = sorted({base for base, _cond in cases})
    gate = _fold_gate(items, smoke_bases, "", s2b)
    invariance = s2b[0].test_candidate_invariance(
        items[sorted(items)[0]], gate
    )
    result = evaluate_outer_lobo(cases, items, plan)
    found_methods = {
        row["method"] for row in result["condition_metrics"]
    }
    expected_methods = set(METHOD_CONTROLS + methods)
    if not expected_methods.issubset(found_methods):
        raise AssertionError(
            f"S2B interface omitted methods: {expected_methods - found_methods}"
        )
    if len(result["thresholds"]) != len(fx.GENERATORS) * len(expected_methods):
        raise AssertionError("S2B outer-LOBO did not produce every method threshold")
    return {
        "status": "PASS_GENSMOKE_FAKE_TOKEN_S2B_OUTER_LOBO",
        "score_source": (
            "deterministic NumPy random token tensors + raw-derived NUM; "
            "not ViT output or confirmation evidence"
        ),
        "methods": sorted(found_methods),
        "n_base": len(fx.GENERATORS),
        "n_condition": len(cases),
        "condition_metric_rows": len(result["condition_metrics"]),
        "threshold_rows": len(result["thresholds"]),
        "mask_diagnostic_rows": len(result["mask_diagnostics"]),
        "thresholds": result["thresholds"],
        "metric_summary": result["metric_summary"],
        "paired_deltas": result["paired_deltas"],
        "outer_lobo": result["outer_lobo"],
        "followup2_decision_rows": result["followup2_decision_rows"],
        "followup2_decision_summary": result["followup2_decision_summary"],
        "secondary_comparisons": result["secondary_comparisons"],
        "candidate_invariance": invariance,
        "source_sha256": sources,
        "scope_checks": result["scope_checks"],
        "scope_metric_summary": [
            row for row in result["metric_summary"]
            if str(row["group"]).startswith("SCOPE|")
        ],
        "fake_token_scoring": {
            "token_shape_per_case": [fx.N_VIEWS, 225, 896],
            "token_source": "deterministic NumPy random tensors",
            "vit_forward": False,
            "encode_forwards": 0,
        },
        "vit_forward": False,
        "conf2_generated": False,
    }


def cpu_smoke(
    candidate_methods: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """GENSMOKE-only generation/render sanity.  This function has no encoder path."""
    runtime = runtime_manifest()
    if fx.verify_known_seed_disjointness()["overlap"]:
        raise RuntimeError("seed namespace overlap")
    i96_sources()
    importlib.import_module("i94_pipeline")
    smoke_bases = fx.bases("GENSMOKE")
    if len(smoke_bases) != len(fx.GENERATORS):
        raise AssertionError("CPU smoke must contain one base per v2 family")
    rows, hashes, by_family = [], [], {}
    vis_counts = []
    started = time.time()
    for base in smoke_bases:
        cases = fx.conditions(base, include_scope=True)
        if len(cases) != 27:
            raise AssertionError(f"{base.name}: expected 27 cases")
        n0_z, n0_img = render_case(cases["N0"])
        all_event_count = 0
        visible_events = 0
        for cond, case in cases.items():
            z, imgs = render_case(case)
            if not (z.min() >= -1e-8 and z.max() <= 1.0 + 1e-8):
                raise AssertionError(f"OWN plot clipping for {base.name}|{cond}")
            spans = fx.event_spans(case)
            for span in spans:
                if span[0] < 1 or span[1] >= fx.T or not fx.views_any(span):
                    raise AssertionError(f"event is outside the plot/view grid: {span}")
            if spans:
                all_event_count += len(spans)
                visible_events += plot_visibility_ok(
                    imgs, n0_img, case["labels"]["events"]
                )
            raw_digest = fx.raw_sha(case["x"])
            pixel_digest = fx.array_sha(imgs)
            hashes.append({
                "base": base.name,
                "condition": cond,
                "raw_sha256": raw_digest,
                "pixel_sha256": pixel_digest,
                "event_spans": [list(s) for s in spans],
                "own_min": float(z.min()),
                "own_max": float(z.max()),
            })
            rows.append({
                "base": base.name,
                "condition": cond,
                "raw_sd": float(np.std(case["x"])),
                "R_b": float(base.rb),
                "events": len(spans),
                "render_sha256": pixel_digest,
            })
        if visible_events != all_event_count:
            raise AssertionError(
                f"{base.name}: visible event count {visible_events}/{all_event_count}"
            )
        by_family[base.family] = distribution_summary(base.x0)
        vis_counts.append({
            "base": base.name,
            "event_spans": all_event_count,
            "visible_events": visible_events,
        })

    # Compare process descriptors only, never detection/performance.  Reuse the
    # same new smoke seed values under a distinct, legacy i94 namespace.
    old = load_i94_fixture()
    legacy = {
        family: distribution_summary(old.base_series(family, seed))
        for family, seed in zip(old.GENERATORS, fx.GENSMOKE_SEEDS)
    }
    score_contract = cpu_score_contract_smoke()
    smoke_cases = {
        (base.name, cond): case
        for base in smoke_bases
        for cond, case in fx.conditions(base, include_scope=True).items()
    }
    s2b_interface = cpu_s2b_interface_smoke(smoke_cases, candidate_methods)
    result = {
        "status": "GENSMOKE_CPU_ONLY",
        "fixture_version": fx.VERSION,
        "seed_audit": fx.verify_known_seed_disjointness(),
        "n_bases": len(smoke_bases),
        "conditions_per_base": 27,
        "rendered_images": len(hashes) * fx.N_VIEWS,
        "encode_forwards": 0,
        "vit_forward": False,
        "conf2_generated": False,
        "events_visible": vis_counts,
        "v2_distribution": by_family,
        "i94_distribution_same_integer_smoke_seeds": legacy,
        "score_contract_smoke": score_contract,
        "s2b_interface_smoke": s2b_interface,
        "cpu_seconds": float(time.time() - started),
        "runtime": runtime,
        "source_sha256": {
            "fixture": sha_file(HERE / "s2_fixture_v2.py"),
            "pipeline": sha_file(HERE / "run_confirm.py"),
        },
        "hash_manifest_sha256": sha_json(hashes),
        "cases": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cpu_sanity.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "cpu_render_hashes.json").write_text(
        json.dumps(hashes, separators=(",", ":")) + "\n"
    )
    return result


def read_freeze(path: Path) -> dict:
    freeze = json.loads(path.read_text())
    if freeze.get("status") != "FROZEN":
        raise PermissionError("freeze manifest status must be FROZEN")
    required = (
        "status",
        "preregistration",
        "prereg_sha256",
        "seed_namespace",
        "base_ids",
        "candidate_methods",
        "primary_method",
        "primary_endpoints",
        "threshold_policy",
        "decision_rules",
        "bootstrap_seed",
        "planned_encode_forwards",
        "max_encode_forwards",
        "s2b_source_sha256",
        "s2c_source_sha256",
    )
    missing = [key for key in required if key not in freeze]
    if missing:
        raise ValueError(f"freeze manifest is missing: {missing}")
    if freeze["seed_namespace"] != fx.CONF2_NAMESPACE:
        raise PermissionError("freeze manifest does not authorize S2H:CONF2:v1")
    _, prereg_sha = verify_confirmation_prereg()
    if freeze["prereg_sha256"] != prereg_sha:
        raise PermissionError("freeze manifest does not pin the finalized preregistration")
    if int(freeze["bootstrap_seed"]) != BOOTSTRAP_SEED:
        raise PermissionError("freeze manifest bootstrap seed differs from preregistration")
    if freeze["primary_method"] not in freeze["candidate_methods"]:
        raise ValueError("primary method must be in the frozen candidate list")
    if tuple(freeze["candidate_methods"]) != METHOD_CANDIDATES:
        raise ValueError("frozen candidates differ from finalized PREREG_CONFIRM.md")
    if not freeze["base_ids"]:
        raise ValueError("frozen base_ids cannot be empty")
    if len(freeze["base_ids"]) != FROZEN_CONFIRM_BASE_COUNT:
        raise ValueError("frozen base count differs from finalized PREREG_CONFIRM.md")
    if freeze["base_ids"] != resolve_base_ids(FROZEN_CONFIRM_BASE_COUNT):
        raise ValueError("frozen base IDs differ from finalized PREREG_CONFIRM.md")
    base_keys = {
        (str(item.get("family")), int(item.get("seed", -1)))
        for item in freeze["base_ids"]
    }
    if len(base_keys) != len(freeze["base_ids"]):
        raise ValueError("frozen base_ids contain duplicates")
    if len(base_keys) > MAX_BASES:
        raise ValueError(f"frozen base count exceeds the {MAX_BASES}-base plan limit")
    planned = len(base_keys) * FORWARDS_PER_BASE
    if int(freeze["planned_encode_forwards"]) != planned:
        raise ValueError(
            f"frozen plan says {freeze['planned_encode_forwards']} forwards; "
            f"the fixture requires {planned}"
        )
    if int(freeze["max_encode_forwards"]) > MAX_BASES * FORWARDS_PER_BASE:
        raise ValueError("freeze manifest exceeds the 12-base confirmation plan limit")
    if int(freeze["max_encode_forwards"]) < planned:
        raise ValueError("frozen encode cap is below the full fixture plan")
    if int(freeze["max_encode_forwards"]) != planned:
        raise ValueError("frozen encode cap must equal the preregistered plan")
    if not isinstance(freeze["s2b_source_sha256"], dict) or not freeze["s2b_source_sha256"]:
        raise ValueError("freeze must pin the S2B candidate source hashes")
    if not isinstance(freeze["s2c_source_sha256"], dict) or not freeze["s2c_source_sha256"]:
        raise ValueError("freeze must pin the S2C/score source hashes")
    return freeze


def _render_manifest(
    cases: dict, split: str, s2b_dir: Path | None = None
) -> dict:
    runtime = runtime_manifest()
    import i94_pipeline as pl

    hashes, rows = [], []
    for (base, cond), case in sorted(cases.items()):
        z, imgs = render_case(case)
        if z.min() < -1e-8 or z.max() > 1 + 1e-8:
            raise RuntimeError(f"OWN clipping gate failed for {base}|{cond}")
        spans = fx.event_spans(case)
        for a, b in spans:
            if a < 1 or b >= fx.T or not fx.views_any((a, b)):
                raise RuntimeError(f"event view/plot gate failed for {base}|{cond}")
        rows.append({
            "base": base,
            "condition": cond,
            "raw_sha256": fx.raw_sha(case["x"]),
            "pixel_sha256": fx.array_sha(imgs),
            "n_views": len(imgs),
            "events": [dict(e) for e in case["labels"].get("events", [])],
        })
        hashes.append(imgs)
    _, vendor = i96_sources()
    sources = code_source_manifest(s2b_dir)
    return {
        "schema": "S2H_RENDER_GATE/1",
        "split": split,
        "fixture_version": fx.VERSION,
        "fixture_sha256": sha_file(HERE / "s2_fixture_v2.py"),
        "pipeline_sha256": sha_file(HERE / "run_confirm.py"),
        "renderer_sha256": sha_file(vendor / "i94_pipeline.py"),
        "code_source_sha256": sources,
        "runtime": runtime,
        "conditions": rows,
        "batch_pixel_sha256": fx.array_sha(np.stack(hashes)),
        "encode_forwards": 0,
    }


def freeze_render_gate(
    freeze_path: Path,
    output_path: Path,
    s2b_dir: Path | None = None,
) -> dict:
    runtime_manifest()
    freeze = read_freeze(freeze_path)
    verify_frozen_code_sources(freeze, s2b_dir)
    bases = fx.bases(
        "CONF2", authorization=freeze,
    )
    if len(bases) != len(freeze["base_ids"]):
        raise AssertionError("frozen base list does not match generated bases")
    cases = {
        (base.name, cond): case
        for base in bases
        for cond, case in fx.conditions(base, include_scope=True).items()
    }
    gate = _render_manifest(cases, "CONF2", s2b_dir)
    gate["freeze_protocol_sha256"] = freeze_protocol_sha(freeze_path)
    gate["freeze_manifest_id"] = freeze.get("manifest_id", "")
    output_path = scoped_output(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(gate, indent=2) + "\n")
    return gate


def validate_render_gate(
    freeze_path: Path,
    gate_path: Path,
    cases: dict,
    s2b_dir: Path | None = None,
) -> tuple[dict, list[dict]]:
    freeze = read_freeze(freeze_path)
    sources = verify_frozen_code_sources(freeze, s2b_dir)
    gate = json.loads(gate_path.read_text())
    expected_gate_sha = freeze.get("render_gate_sha256")
    actual_gate_sha = sha_file(gate_path)
    if not expected_gate_sha or expected_gate_sha != actual_gate_sha:
        raise RuntimeError("render gate SHA is not frozen in the Owner manifest")
    if gate.get("schema") != "S2H_RENDER_GATE/1" or gate.get("split") != "CONF2":
        raise RuntimeError("invalid CONF2 render-gate schema/split")
    if gate.get("freeze_protocol_sha256") != freeze_protocol_sha(freeze_path):
        raise RuntimeError("render gate was generated from a different freeze manifest")
    if gate.get("fixture_sha256") != sha_file(HERE / "s2_fixture_v2.py"):
        raise RuntimeError("fixture source SHA differs from render gate")
    if gate.get("pipeline_sha256") != sha_file(HERE / "run_confirm.py"):
        raise RuntimeError("pipeline source SHA differs from render gate")
    _, vendor = i96_sources()
    if gate.get("renderer_sha256") != sha_file(vendor / "i94_pipeline.py"):
        raise RuntimeError("renderer source SHA differs from render gate")
    if gate.get("code_source_sha256") != sources:
        raise RuntimeError("S2B/S2C source SHA differs from render gate")
    if gate.get("runtime") != runtime_manifest():
        raise RuntimeError("render-gate runtime differs from encode runtime")
    rows = gate.get("conditions", [])
    expected = {(b, c) for b, c in cases}
    observed = {(row["base"], row["condition"]) for row in rows}
    if expected != observed:
        raise RuntimeError("render gate does not cover every frozen base-condition")
    by_key = {(r["base"], r["condition"]): r for r in rows}
    actual_pixel_arrays = []
    for key, case in sorted(cases.items()):
        z, imgs = render_case(case)
        row = by_key[key]
        if fx.raw_sha(case["x"]) != row["raw_sha256"]:
            raise RuntimeError(f"raw SHA mismatch at {key}")
        if fx.array_sha(imgs) != row["pixel_sha256"]:
            raise RuntimeError(f"pixel SHA mismatch at {key}")
        if z.min() < -1e-8 or z.max() > 1 + 1e-8:
            raise RuntimeError(f"OWN clipping gate failed at {key}")
        actual_pixel_arrays.append(imgs)
    if fx.array_sha(np.stack(actual_pixel_arrays)) != gate["batch_pixel_sha256"]:
        raise RuntimeError("full-batch pixel hash mismatch")
    return freeze, rows


def load_s2b_modules(s2b_dir: Path | None = None):
    """Load the actual S2B routing primitives; there is no hand-tuned local copy."""
    i96_sources()
    bundled = (
        OUT / "deps/research/core_synthesis_2026_12_02/stage2/agents/S2B_routing"
    )
    module_dir = s2b_dir or (S2B_LOCAL if S2B_LOCAL.is_dir() else bundled)
    if not module_dir.is_dir():
        raise FileNotFoundError(
            "S2B routing source unavailable; supply --s2b-dir with s2_harness.py "
            "and the adjacent followup1/followup2 modules"
        )
    sys.path[:0] = [
        str(module_dir),
        str(module_dir / "followup1"),
        str(module_dir / "followup2"),
    ]
    harness = importlib.import_module("s2_harness")
    part_a = importlib.import_module("run_part_a")
    followup1 = importlib.import_module("run_followup1")
    return harness, part_a, followup1


def load_d_scorer(s2b_dir: Path | None = None):
    module_dir = s2b_dir or (
        S2B_LOCAL if S2B_LOCAL.is_dir()
        else OUT / "deps/research/core_synthesis_2026_12_02/stage2/agents/S2B_routing"
    )
    pilot_d = module_dir / "pilot_d"
    if not pilot_d.is_dir():
        raise FileNotFoundError(f"Block D scorer directory not found: {pilot_d}")
    if str(pilot_d) not in sys.path:
        sys.path.insert(0, str(pilot_d))
    return importlib.import_module("score_block_d")


def code_source_manifest(s2b_dir: Path | None = None) -> dict:
    """Hash the candidate/scoring code that must be pinned before CONF2."""
    harness, part_a, followup1 = load_s2b_modules(s2b_dir)
    s2b_paths = {
        "s2_harness.py": Path(harness.__file__),
        "run_part_a.py": Path(part_a.__file__),
        "run_followup1.py": Path(followup1.__file__),
        "score_block_d.py": Path(load_d_scorer(s2b_dir).__file__),
        "analyze_headroom.py": Path(harness.h.__file__),
        "analyze_local_boundary.py": Path(harness.local.__file__),
    }
    code_dir, vendor = i96_sources()
    fork_path = S2C_LOCAL / "s2_fork_encoder.py"
    if not fork_path.is_file():
        fork_path = S2C_REMOTE / "s2_fork_encoder.py"
    if not fork_path.is_file():
        raise FileNotFoundError("S2C fork encoder source is unavailable")
    s2c_paths = {
        "s2_fork_encoder.py": fork_path,
        "i96_core.py": code_dir / "i96_core.py",
        "i94_pipeline.py": vendor / "i94_pipeline.py",
        "p2x_numeric.py": vendor / "p2x_numeric.py",
    }
    return {
        "s2b": {name: sha_file(path) for name, path in s2b_paths.items()},
        "s2c": {name: sha_file(path) for name, path in s2c_paths.items()},
    }


def verify_frozen_code_sources(freeze: dict, s2b_dir: Path | None = None) -> dict:
    actual = code_source_manifest(s2b_dir)
    expected = {
        "s2b": freeze["s2b_source_sha256"],
        "s2c": freeze["s2c_source_sha256"],
    }
    if actual != expected:
        raise RuntimeError("S2B/S2C source hashes differ from the frozen plan")
    return actual


def numeric_knn1_m4(raw: np.ndarray) -> np.ndarray:
    _, vendor = i96_sources()
    import p2x_numeric

    score = np.asarray(
        p2x_numeric.knn_profile(p2x_numeric.prep(raw), 4, 1), dtype=np.float64
    )
    if score.shape != (fx.T,) or not np.isfinite(score).all():
        raise ValueError("NUM_knn1_m4 returned an invalid score")
    return score


def _token_score_views(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return i96_core-compatible per-view LMP_OEWK and P/OEWK vectors."""
    _, vendor = i96_sources()
    sys.path.insert(0, str(UPSTREAM_REMOTE))
    import torch
    from models.clip_vision import multi_scale_aggregation
    from models.model_utils import patch_scale
    import i96_core as core

    token = torch.from_numpy(np.asarray(tokens, dtype=np.float32)).reshape(
        fx.N_VIEWS, 225, -1
    )
    mask = patch_scale(image_size=(240, 240))
    L, M, Lm, Mm = multi_scale_aggregation(token, 16, mask)
    allowed = core.disjoint_sets(np.asarray(fx.STARTS), win=fx.WIN)

    def member(mask_grid):
        m = mask_grid.T.long()
        out = torch.zeros(225, m.shape[0], dtype=torch.bool)
        for row in range(m.shape[0]):
            out[m[row], row] = True
        return out

    def harmonic_fast(sim, membership):
        inv = 1.0 / sim.double()
        n_members = membership.sum(1).double()
        denom = torch.where(
            membership.unsqueeze(0),
            inv.unsqueeze(1),
            torch.zeros((), dtype=torch.float64),
        ).sum(-1)
        return n_members / denom

    p_score = core.oewk(token, allowed, k=3)
    l_score = core.oewk(L, allowed, k=3)
    m_score = core.oewk(M, allowed, k=3)
    l_grid = harmonic_fast(l_score, member(Lm)).reshape(-1, 15, 15)
    m_grid = harmonic_fast(m_score, member(Mm)).reshape(-1, 15, 15)
    p_grid = p_score.reshape(-1, 15, 15)
    lmp_grid = torch.nan_to_num(
        (l_grid + m_grid + p_grid.double()) / 3.0,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    starts = np.asarray(fx.STARTS, dtype=int)
    lmp_views = core.grid_to_window_vectors(
        lmp_grid, core.coarse_centres()
    ).cpu().numpy()
    p_views = core.grid_to_window_vectors(
        p_grid, core.coarse_centres()
    ).cpu().numpy()
    return np.asarray(lmp_views, dtype=float), np.asarray(p_views, dtype=float)


def _load_encoder(freeze: dict):
    runtime = runtime_manifest()
    if platform.system() != "Linux":
        raise RuntimeError("CONF2 encode is pinned to the verified Linux/NumPy 1.26.4 runtime")
    code_dir = I96_REMOTE if I96_REMOTE.is_dir() else I96_LOCAL
    vendor = code_dir / "vendor_i94"
    sys.path[:0] = [str(code_dir), str(vendor)]
    fork_path = S2C_LOCAL / "s2_fork_encoder.py"
    if not fork_path.is_file():
        fork_path = S2C_REMOTE / "s2_fork_encoder.py"
    if not fork_path.is_file():
        raise FileNotFoundError("S2C fork encoder source must be present")
    sys.path.insert(0, str(fork_path.parent))
    fork_module = importlib.import_module("s2_fork_encoder")
    import i94_pipeline as pl

    if not WEIGHTS.is_file() or sha_file(WEIGHTS) != pl.WEIGHTS_SHA:
        raise RuntimeError("frozen CLIP weights are absent or have an unexpected SHA")
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: no forward may be attempted")
    source_sha256 = {
        "s2_fork_encoder.py": sha_file(fork_path),
        "i96_core.py": sha_file(code_dir / "i96_core.py"),
        "i94_pipeline.py": sha_file(vendor / "i94_pipeline.py"),
    }
    runtime = {
        **runtime,
    }
    return fork_module.ForkEncoder, pl, runtime, source_sha256


def canonical_ledger_client():
    package_candidates = (
        LEDGER_DIR,
        OUT / "deps/research/core_synthesis_2026_12_02/stage2/ledger",
        Path.home() / "core2612/S2_LEDGER",
    )
    package_dir = next(
        (path for path in package_candidates if (path / "canonical_ledger.py").is_file()),
        None,
    )
    if package_dir is None:
        raise FileNotFoundError(
            "canonical_ledger.py missing; expected the repo ledger package or "
            "~/core2612/S2_LEDGER"
        )
    if str(package_dir) not in sys.path:
        sys.path.insert(0, str(package_dir))
    module = importlib.import_module("canonical_ledger")
    mirror_dir = (
        LEDGER_DIR
        if package_dir == LEDGER_DIR
        else OUT / "stage2_ledger"
    )
    local_server_dir = Path.home() / "core2612/S2_LEDGER"
    if package_dir == local_server_dir:
        # S2H may run on the ledger host itself, where the workstation's SSH
        # alias is intentionally not resolvable. Keep the same client contract
        # and execute the canonical server handler against its shared lock.
        return module.CanonicalLedgerClient(
            mirror_dir / "canonical_stage2.jsonl",
            rpc=module._serve,
        )
    return module.CanonicalLedgerClient(
        mirror_dir / "canonical_stage2.jsonl"
    )


def encode_cases(
    cases: dict,
    images_by_key: dict,
    freeze: dict,
    render_rows: list[dict],
    ledger_client=None,
    gpu_hours_per_batch: float = 0.01,
) -> tuple[dict, dict]:
    """Forward after render validation; reserve every 21-view batch canonically."""
    import torch

    Encoder, _pl, encode_runtime, encode_sources = _load_encoder(freeze)
    ledger_client = ledger_client or canonical_ledger_client()
    canonical_ledger_path = Path(
        importlib.import_module("canonical_ledger").__file__
    )
    encode_sources = {
        **encode_sources,
        "canonical_ledger.py": sha_file(canonical_ledger_path),
    }
    planned = len(cases) * fx.N_VIEWS
    if planned != int(freeze.get("planned_encode_forwards", planned)):
        raise RuntimeError("plan encode count differs from generated condition plan")
    if not np.isfinite(gpu_hours_per_batch) or gpu_hours_per_batch <= 0:
        raise ValueError("gpu_hours_per_batch must be positive and finite")
    enc = Encoder(WEIGHTS, device="cuda", bs=64)
    token_by_key, ledger_rows = {}, []
    code_sha = sha_json({
        "run_confirm.py": sha_file(HERE / "run_confirm.py"),
        "s2_fixture_v2.py": sha_file(HERE / "s2_fixture_v2.py"),
        **encode_sources,
    })
    render_map = {(r["base"], r["condition"]): r for r in render_rows}

    for (base, cond), case in sorted(cases.items()):
        imgs = np.ascontiguousarray(images_by_key[(base, cond)], dtype=np.uint8)
        if fx.array_sha(imgs) != render_map[(base, cond)]["pixel_sha256"]:
            raise RuntimeError(f"pixels changed after render gate: {base}|{cond}")
        image_sha = fx.array_sha(imgs)
        inputs_sha = hashlib.sha256(
            (image_sha + pl_weights_sha()).encode()
        ).hexdigest()

        batch_id = f"S2H-{uuid.uuid4().hex}"
        reserved = ledger_client.reserve(
            agent="S2H_confirm",
            scope="confirmation",
            phase="confirm",
            n_forward=len(imgs),
            n_new_input_images=len(imgs),
            purpose=f"CONF2:{base}:{cond}:global21",
            code_sha256=code_sha,
            inputs_sha256=inputs_sha,
            gpu_job_id=f"S2H-{os.getpid()}-{batch_id}",
            gpu_device_hours_reserved=float(gpu_hours_per_batch),
            batch_id=batch_id,
            metadata={
                "split": "CONF2",
                "pixel_sha256": image_sha,
                "base": base,
                "condition": cond,
                "views": list(range(fx.N_VIEWS)),
            },
        )
        started = time.perf_counter()
        try:
            torch.cuda.synchronize()
            tokens = enc.tokens(imgs, layers=(12,))[12]
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            token_array = tokens.detach().float().cpu().numpy()
            if (
                token_array.shape != (fx.N_VIEWS, 15, 15, 896)
                or not np.isfinite(token_array).all()
            ):
                raise RuntimeError(
                    f"invalid token tensor for {base}|{cond}: {token_array.shape}"
                )
            ledger_client.finish(
                batch_id=batch_id,
                status="ok",
                gpu_device_hours_actual=seconds / 3600.0,
                result_metadata={
                    "gpu_seconds": seconds,
                    "token_sha256": fx.array_sha(token_array),
                },
            )
        except Exception as exc:
            seconds = time.perf_counter() - started
            ledger_client.finish(
                batch_id=batch_id,
                status="failed",
                gpu_device_hours_actual=seconds / 3600.0,
                result_metadata={"error": repr(exc)[:500]},
            )
            raise
        tokens = token_array
        token_by_key[(base, cond)] = tokens
        ledger_rows.append({
            "batch_id": batch_id,
            "reservation_event": reserved["row"],
            "base": base,
            "condition": cond,
            "n_forward": len(imgs),
            "gpu_seconds": seconds,
            "token_sha256": fx.array_sha(tokens),
        })
    return token_by_key, {
        "planned_forward": planned,
        "encoder_n_images": int(enc.n_images),
        "forward_batches": len(ledger_rows),
        "gpu_seconds": float(sum(r["gpu_seconds"] for r in ledger_rows)),
        "canonical_ledger_batches": len(ledger_rows),
        "runtime": encode_runtime,
        "source_sha256": encode_sources,
        "ledger_rows": ledger_rows,
    }


def pl_weights_sha() -> str:
    _, vendor = i96_sources()
    import i94_pipeline as pl

    return pl.WEIGHTS_SHA


def score_cases(cases: dict, tokens: dict) -> tuple[dict, dict]:
    scores, items = {}, {}
    for key, case in sorted(cases.items()):
        lmp_views, basep_views = _token_score_views(tokens[key])
        lmp = np.asarray(
            __import__("i96_core").stitch(lmp_views, fx.STARTS, T_=fx.T),
            dtype=np.float64,
        )
        basep = np.asarray(
            __import__("i96_core").stitch(basep_views, fx.STARTS, T_=fx.T),
            dtype=np.float64,
        )
        num = numeric_knn1_m4(case["x"])
        item = {
            "lmp_views": lmp_views,
            "lmp": lmp,
            "basep": basep,
            "tile": basep,  # API placeholder; not a tile score and unused by NUM arms.
            "num": num,
            "raw": np.asarray(case["x"], dtype=np.float64),
        }
        items[key] = item
        scores[key] = item
    return items, scores


def _make_methods(
    item: dict,
    gate: dict,
    s2b,
    s2b_dir: Path | None = None,
) -> tuple[dict, dict]:
    harness, part_a, followup1 = s2b
    d_scorer = load_d_scorer(s2b_dir)
    condition_inputs = harness.make_cond_inputs(item, gate)
    # The S2B whitelist is deliberately the only candidate input.  The caller
    # never passes labels, condition names, family names, or c-tilde availability.
    control = {
        "BASE_LMP": item["lmp"].copy(),
        "BASE_P": item["basep"].copy(),
        "NUM_knn1_m4": item["num"].copy(),
        "ZFUSE_NUM": harness.zfuse(item["lmp"], item["num"]),
    }
    method_scores, diagnostics = dict(control), {}
    preserve, preserve_diag = part_a.factor_score(
        item, gate, viewex=False, scale_safe=False, preserve=True
    )
    preserve_mask, preserve_mask_diag = harness.make_mask(
        "DET_TRIM", condition_inputs, "num"
    )
    preserve_diag = {
        **preserve_diag,
        **preserve_mask_diag,
        "mask": preserve_mask,
    }
    method_scores["STITCHED_PRESERVE_DET_TRIM_NUM"] = preserve
    diagnostics["STITCHED_PRESERVE_DET_TRIM_NUM"] = preserve_diag
    viewex_mask, viewex_mask_diag = harness.make_mask(
        "DET_TRIM", condition_inputs, "num"
    )
    viewex = d_scorer.candidate_score(item, viewex_mask, "D_VIEWEX")
    d_none = d_scorer.candidate_score(item, viewex_mask, "D_NONE")
    if not np.allclose(d_none, preserve, rtol=0.0, atol=1e-12):
        raise AssertionError("Block D D_NONE does not reproduce stitched primary")
    method_scores["PRESERVE_VIEWEX_DET_TRIM_NUM"] = viewex
    diagnostics["PRESERVE_VIEWEX_DET_TRIM_NUM"] = {
        **viewex_mask_diag,
        "mask": viewex_mask,
        "triggered": bool(viewex_mask.any()),
        "mask_points": int(viewex_mask.sum()),
        "need_forward_views": harness.views_for_mask(viewex_mask, footprint=16),
        "view_exclusion_footprint": 16,
        "block_d_method": "D_VIEWEX",
    }
    scale_safe, scale_diag = followup1.route_candidate(
        condition_inputs, "SCALE_SAFE_VIEWEX", "DET_TRIM", "NUM"
    )
    method_scores["SCALE_SAFE_VIEWEX_DET_TRIM_NUM"] = scale_safe
    diagnostics["SCALE_SAFE_VIEWEX_DET_TRIM_NUM"] = scale_diag
    for name, value in method_scores.items():
        if np.asarray(value).shape != (fx.T,) or not np.isfinite(value).all():
            raise ValueError(f"S2B method {name} returned invalid score")
    return method_scores, diagnostics


def _fold_gate(items: dict, bases: list[str], held: str, s2b) -> dict:
    harness, _part_a, _followup1 = s2b
    normal = [
        items[(base, cond)]
        for base in bases if base != held
        for cond in ("N0", "N1")
    ]
    threshold = harness.h.threshold_from
    return {
        "lmp_hi": threshold([item["lmp"] for item in normal], DET_FAR),
        "num_hi": threshold([item["num"] for item in normal], DET_FAR),
        "tile_hi": threshold([item["basep"] for item in normal], DET_FAR),
        "cp_hi": threshold([
            np.abs(np.diff(item["raw"], prepend=item["raw"][0]))
            for item in normal
        ], DET_FAR),
        "tile_low": float(np.quantile(
            np.concatenate([item["basep"] for item in normal]), 0.975
        )),
        "num_low": float(np.quantile(
            np.concatenate([item["num"] for item in normal]), 0.975
        )),
    }


def evaluate_outer_lobo(
    cases: dict,
    items: dict,
    freeze: dict,
    s2b_dir: Path | None = None,
) -> dict:
    """S2B v2 outer-LOBO: one other-base gate, then full-pipeline other-base tau."""
    s2b = load_s2b_modules(s2b_dir)
    sources = code_source_manifest(s2b_dir)
    for key in ("s2b", "s2c"):
        expected = freeze.get(f"{key}_source_sha256")
        if expected is not None and expected != sources[key]:
            raise RuntimeError(f"{key.upper()} source hashes differ from the plan")
    bases = sorted({base for base, _cond in cases})
    if len(bases) < 3:
        raise ValueError("outer-LOBO inference requires at least three independent bases")
    candidates = validate_candidate_methods(freeze["candidate_methods"])
    requested = tuple(dict.fromkeys(METHOD_CONTROLS + candidates))
    if not set(requested).issubset(ALL_METHODS):
        raise ValueError(f"unsupported frozen method set: {requested}")
    score_rows, threshold_rows, diagnostic_rows = [], [], []
    scores_by_fold = {}
    for held in bases:
        gate = _fold_gate(items, bases, held, s2b)
        fold_scores, fold_diags = {}, {}
        for key in sorted(cases):
            values, diagnostics = _make_methods(
                items[key], gate, s2b, s2b_dir
            )
            for method, value in values.items():
                fold_scores[(key[0], key[1], method)] = value
            for method, diag in diagnostics.items():
                fold_diags[(key[0], key[1], method)] = diag
        thresholds = {}
        for method in requested:
            normal = [
                fold_scores[(base, cond, method)]
                for base in bases if base != held
                for cond in ("N0", "N1")
            ]
            tau = s2b[0].h.threshold_from(normal, EVAL_FAR)
            thresholds[method] = tau
            threshold_rows.append({
                "held_base": held,
                "method": method,
                "threshold": tau,
                "calibration": "other bases N0/N1 after same frozen fold gate",
                "n_calibration_bases": len(bases) - 1,
                "gate_far": DET_FAR,
                "eval_far": EVAL_FAR,
                **gate,
            })
        for (base, cond, method), value in fold_scores.items():
            if base != held or method not in requested:
                continue
            labels = cases[(base, cond)]["labels"]
            metrics = s2b[0].h.metric_values(value, labels, thresholds[method], 1.0)
            group, position = s2b[0].group_for(cond), s2b[0].position_for(cond)
            score_rows.append({
                "base": base,
                "held_base": held,
                "condition": cond,
                "group": group,
                "position": position,
                "scope": cond.split("|")[1] if cond.startswith("W|") else "",
                "method": method,
                "tau": thresholds[method],
                **metrics,
            })
        for (base, cond, method), diag in fold_diags.items():
            if base != held or method not in freeze["candidate_methods"]:
                continue
            labels = cases[(base, cond)]["labels"]
            target_span = (
                s2b[0].h.span(labels, "strong")
                or s2b[0].h.span(labels, "weak")
            )
            mask = np.asarray(diag.get("mask", np.zeros(fx.T, dtype=bool)), dtype=bool)
            if target_span:
                target = s2b[0].event_zone(target_span, 8)
                overlap = int((mask & target).sum())
                precision, recall = overlap / max(int(mask.sum()), 1), overlap / int(target.sum())
            else:
                precision, recall = float("nan"), float("nan")
            diagnostic_rows.append({
                "base": base,
                "condition": cond,
                "group": s2b[0].group_for(cond),
                "method": method,
                "gate_triggered": bool(diag.get("gate_triggered", False)),
                "mask_triggered": bool(diag.get("triggered", diag.get("mask_points", 0) > 0)),
                "mask_points": int(diag.get("mask_points", np.asarray(diag.get("mask", [])).sum())),
                "mask_precision_event_pm8": precision,
                "mask_recall_event_pm8": recall,
                "need_forward_views": len(diag.get("need_forward_views", [])),
            })
        scores_by_fold[held] = fold_scores

    return summarize_outer_lobo(
        score_rows, threshold_rows, diagnostic_rows, freeze
    )


def _group_rows(rows: list[dict]):
    groups: dict[str, list[dict]] = {"ALL": rows}
    for name in ("N0", "N1", "BEN_LVL", "BEN_AMP", "W", "S", "WS"):
        subset = [row for row in rows if row["group"] == name]
        if subset:
            groups[name] = subset
    for event in fx.WEAK_SCOPE:
        subset = [
            row for row in rows
            if row["group"] == "W" and row["scope"] == event
        ]
        if subset:
            groups[f"SCOPE|{event}"] = subset
    for family in ("S", "WS"):
        for position in ("SAME", "NEAR", "FAR"):
            subset = [
                row for row in rows
                if row["group"] == family and row["position"] == position
            ]
            if subset:
                groups[f"{family}|{position}"] = subset
    return groups


def _bootstrap(values: np.ndarray, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    ids = rng.integers(0, len(values), size=(BOOT_N, len(values)))
    draws = values[ids].mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _finite_mean(values: list[float]) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if finite.size else float("nan")


def followup2_decisions(
    metric_summary: list[dict],
    paired_deltas: list[dict],
    candidate_methods: list[str] | tuple[str, ...],
) -> tuple[list[dict], dict]:
    """Apply the frozen 22-item followup2 guardrail table to each candidate."""
    absolute_index = {
        (row["group"], row["method"], row["metric"]): row
        for row in metric_summary
    }
    paired_index = {
        (row["group"], row["method"], row["control"], row["metric"]): row
        for row in paired_deltas
    }
    rows: list[dict] = []

    def add(candidate: str, criterion: str, rule: str, check, observed) -> None:
        rows.append({
            "candidate": candidate,
            "role": "primary" if candidate == PRIMARY_METHOD else "secondary",
            "criterion": criterion,
            "passed": bool(check),
            "observed": observed,
            "required": rule,
        })

    def paired(candidate: str, group: str, metric: str) -> dict | None:
        return paired_index.get((group, candidate, "ZFUSE_NUM", metric))

    def absolute(candidate: str, group: str, metric: str) -> dict | None:
        return absolute_index.get((group, candidate, metric))

    for candidate in candidate_methods:
        for metric, minimum in (
            ("shift128_inner64_coverage_1pct", 0.10),
            ("strong_coverage_1pct", 0.03),
        ):
            value = paired(candidate, "WS", metric)
            add(
                candidate, f"WS {metric}",
                f"mean difference >= {minimum}; 95% CI lower > 0",
                value is not None
                and value["mean_diff"] >= minimum
                and value["ci95_lo"] > 0,
                value,
            )
        for metric in ("weak_local_ap", "vus_pr"):
            value = paired(candidate, "WS", metric)
            add(
                candidate, f"WS {metric}", "95% CI lower >= -0.02",
                value is not None and value["ci95_lo"] >= -0.02, value,
            )
        for metric, upper in (
            ("far_point_1pct", 0.01),
            ("fa_ep_per_1k_1pct", 0.25),
        ):
            value = paired(candidate, "WS", metric)
            add(
                candidate, f"WS {metric}", f"95% CI upper <= {upper}",
                value is not None and value["ci95_hi"] <= upper, value,
            )
        for metric in (
            "strong_coverage_1pct", "shift128_inner64_coverage_1pct",
        ):
            value = paired(candidate, "S", metric)
            add(
                candidate, f"S {metric}", "95% CI lower >= -0.05",
                value is not None and value["ci95_lo"] >= -0.05, value,
            )
        for group in ("N0", "N1"):
            for metric, lower, upper in (
                ("far_point_1pct", -0.005, 0.005),
                ("fa_ep_per_1k_1pct", -0.25, 0.25),
            ):
                value = paired(candidate, group, metric)
                add(
                    candidate, f"{group} {metric}",
                    f"full 95% CI in [{lower}, {upper}]",
                    value is not None
                    and value["ci95_lo"] >= lower
                    and value["ci95_hi"] <= upper,
                    value,
                )
            value = absolute(candidate, group, "far_point_1pct")
            add(
                candidate, f"{group} candidate mean FAR",
                "candidate mean <= 0.02",
                value is not None and value["mean"] <= 0.02, value,
            )
        for group in ("BEN_LVL", "BEN_AMP"):
            for metric, upper in (
                ("far_point_1pct", 0.01),
                ("fa_ep_per_1k_1pct", 0.50),
            ):
                value = paired(candidate, group, metric)
                add(
                    candidate, f"{group} {metric}",
                    f"95% CI upper <= {upper}",
                    value is not None and value["ci95_hi"] <= upper, value,
                )
            value = absolute(candidate, group, "far_point_1pct")
            add(
                candidate, f"{group} candidate mean FAR",
                "candidate mean <= 0.05",
                value is not None and value["mean"] <= 0.05, value,
            )
            value = absolute(candidate, group, "fa_ep_per_1k_1pct")
            add(
                candidate, f"{group} candidate episodes",
                "candidate mean <= 3.5 episodes/1k",
                value is not None and value["mean"] <= 3.5, value,
            )

    counts = {}
    for candidate in candidate_methods:
        candidate_rows = [row for row in rows if row["candidate"] == candidate]
        if len(candidate_rows) != 22:
            raise AssertionError(
                f"{candidate}: expected 22 followup2 criteria, got {len(candidate_rows)}"
            )
        passed = sum(row["passed"] for row in candidate_rows)
        counts[candidate] = {
            "passed": passed,
            "total": len(candidate_rows),
            "binary_call": (
                ("REPRODUCED" if passed == 22 else "NOT_REPRODUCED")
                if candidate == PRIMARY_METHOD else "SECONDARY_ONLY"
            ),
        }
    return rows, counts


def prereg_hypothesis_summary(
    paired_deltas: list[dict],
    h1_summary: dict,
) -> dict:
    paired_index = {
        (row["group"], row["method"], row["control"], row["metric"]): row
        for row in paired_deltas
    }
    tests: dict[str, list[dict]] = {"H2": [], "H3": []}

    def add(
        hypothesis: str,
        group: str,
        method: str,
        control: str,
        metric: str,
        rule: str,
        check,
    ) -> None:
        observed = paired_index.get((group, method, control, metric))
        tests[hypothesis].append({
            "group": group,
            "method": method,
            "control": control,
            "metric": metric,
            "passed": bool(check(observed)) if observed is not None else False,
            "observed": observed,
            "required": rule,
        })

    viewex = "PRESERVE_VIEWEX_DET_TRIM_NUM"
    add(
        "H2", "WS", viewex, PRIMARY_METHOD, "weak_local_ap",
        "paired 95% CI lower > 0",
        lambda row: row["ci95_lo"] > 0,
    )
    add(
        "H2", "WS", viewex, PRIMARY_METHOD, "far_point_1pct",
        "paired 95% CI upper <= +0.01",
        lambda row: row["ci95_hi"] <= 0.01,
    )
    add(
        "H2", "WS", viewex, PRIMARY_METHOD, "fa_ep_per_1k_1pct",
        "paired 95% CI upper <= +0.25",
        lambda row: row["ci95_hi"] <= 0.25,
    )
    add(
        "H2", "S", viewex, PRIMARY_METHOD, "strong_coverage_1pct",
        "paired 95% CI lower >= -0.05",
        lambda row: row["ci95_lo"] >= -0.05,
    )
    add(
        "H3", "WS", PRIMARY_METHOD, "BASE_LMP", "weak_local_ap",
        "paired 95% CI lower > 0",
        lambda row: row["ci95_lo"] > 0,
    )
    add(
        "H3", "WS", PRIMARY_METHOD, "BASE_LMP", "vus_pr",
        "paired 95% CI lower > 0",
        lambda row: row["ci95_lo"] > 0,
    )
    add(
        "H3", "WS", PRIMARY_METHOD, "BASE_LMP", "far_point_1pct",
        "paired 95% CI upper < 0",
        lambda row: row["ci95_hi"] < 0,
    )

    h1_primary = h1_summary.get(PRIMARY_METHOD, {})
    h1_call = (
        "Reproduced"
        if h1_primary.get("passed") == h1_primary.get("total") == 22
        else "Not reproduced"
    )
    result = {
        "H1": {
            **h1_primary,
            "call": h1_call,
            "criteria_method": PRIMARY_METHOD,
            "control": "ZFUSE_NUM",
        }
    }
    for hypothesis, label in (
        ("H2", "View-exclusion adds weak-event localization"),
        ("H3", "Primary improves over original ViT4TS anchor"),
    ):
        passed = sum(row["passed"] for row in tests[hypothesis])
        total = len(tests[hypothesis])
        result[hypothesis] = {
            "call": (
                "Supported" if passed == total
                else "Not supported"
            ),
            "passed": passed,
            "total": total,
            "description": label,
            "criteria": tests[hypothesis],
        }
    return result


def summarize_outer_lobo(
    metric_rows: list[dict],
    threshold_rows: list[dict],
    diagnostic_rows: list[dict],
    freeze: dict,
) -> dict:
    base_metrics: dict[tuple[str, str, str], list[float]] = {}
    metric_names = sorted({
        key for row in metric_rows
        for key, value in row.items()
        if key not in {
            "base", "held_base", "condition", "group", "position", "scope",
            "method", "tau",
        }
        and isinstance(value, (int, float, np.number))
        and np.isfinite(value)
    })
    for row in metric_rows:
        if row["group"] == "W" and row.get("scope") in SCOPE_DESCRIPTIONS:
            groups = [f"SCOPE|{row['scope']}"]
        else:
            groups = [row["group"]]
        if row["group"] in ("S", "WS") and row.get("position"):
            groups.append(f"{row['group']}|{row['position']}")
        for metric in metric_names:
            if metric in row and np.isfinite(row[metric]):
                for group in groups:
                    base_metrics.setdefault(
                        (row["base"], group, row["method"], metric), []
                    ).append(float(row[metric]))
    per_base_rows = [
        {
            "base": base,
            "group": group,
            "method": method,
            "metric": metric,
            "mean": float(np.mean(values)),
            "n_condition": len(values),
        }
        for (base, group, method, metric), values in sorted(base_metrics.items())
    ]
    by_method_group_metric: dict[tuple[str, str, str], dict[str, float]] = {}
    for (base, group, method, metric), values in base_metrics.items():
        by_method_group_metric.setdefault((group, method, metric), {})[base] = float(np.mean(values))

    summary_rows = []
    for (group, method, metric), per_base in sorted(by_method_group_metric.items()):
        values = np.asarray(list(per_base.values()), dtype=float)
        lo, hi = _bootstrap(values, int(freeze["bootstrap_seed"]))
        summary_rows.append({
            "group": group,
            "method": method,
            "metric": metric,
            "mean": float(values.mean()),
            "ci95_lo": lo,
            "ci95_hi": hi,
            "n_base": len(values),
        })

    paired_rows = []
    controls = ("ZFUSE_NUM", "BASE_LMP", "BASE_P", "NUM_knn1_m4")
    candidate_methods = tuple(freeze["candidate_methods"])
    for group in sorted({r["group"] for r in summary_rows}):
        for method in candidate_methods:
            comparisons = list(controls)
            if method == "PRESERVE_VIEWEX_DET_TRIM_NUM":
                comparisons.append(PRIMARY_METHOD)
            for control in comparisons:
                for metric in metric_names:
                    m = by_method_group_metric.get((group, method, metric), {})
                    c = by_method_group_metric.get((group, control, metric), {})
                    paired = sorted(set(m) & set(c))
                    if len(paired) < 2:
                        continue
                    delta = np.asarray([m[b] - c[b] for b in paired])
                    lo, hi = _bootstrap(delta, int(freeze["bootstrap_seed"]))
                    paired_rows.append({
                        "group": group,
                        "method": method,
                        "control": control,
                        "metric": metric,
                        "mean_diff": float(delta.mean()),
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "n_pos": int((delta > 0).sum()),
                        "n_neg": int((delta < 0).sum()),
                        "n_base": len(delta),
                    })
    trigger_rows = []
    diagnostic_groups: dict[tuple[str, str], list[dict]] = {}
    for row in diagnostic_rows:
        diagnostic_groups.setdefault((row["group"], row["method"]), []).append(row)
    for (group, method), values in sorted(diagnostic_groups.items()):
        trigger_rows.append({
            "group": group,
            "method": method,
            "n_condition": len(values),
            "gate_trigger_rate": float(np.mean([r["gate_triggered"] for r in values])),
            "mask_trigger_rate": float(np.mean([r["mask_triggered"] for r in values])),
            "mean_mask_points": float(np.mean([r["mask_points"] for r in values])),
            "mean_mask_precision_event_pm8": _finite_mean(
                [r["mask_precision_event_pm8"] for r in values]
            ),
            "mean_mask_recall_event_pm8": _finite_mean(
                [r["mask_recall_event_pm8"] for r in values]
            ),
        })
    decisions, decision_counts = followup2_decisions(
        summary_rows, paired_rows, candidate_methods
    )
    hypothesis_summary = prereg_hypothesis_summary(
        paired_rows, decision_counts
    )
    scope_checks = []
    for scope, description in SCOPE_DESCRIPTIONS.items():
        group = f"SCOPE|{scope}"
        conditions = [
            row for row in metric_rows
            if row["group"] == "W" and row["scope"] == scope
        ]
        scope_checks.append({
            "scope": scope,
            "description": description,
            "n_base": len({row["base"] for row in conditions}),
            "n_condition": len({(row["base"], row["condition"]) for row in conditions}),
            "summary_group": group,
            "primary_decision_included": False,
        })
    result = {
        "condition_metrics": metric_rows,
        "per_base_metrics": per_base_rows,
        "metric_summary": summary_rows,
        "paired_deltas": paired_rows,
        "thresholds": threshold_rows,
        "mask_diagnostics": diagnostic_rows,
        "trigger_summary": trigger_rows,
        "followup2_decision_rows": decisions,
        "followup2_decision_summary": decision_counts,
        "confirm_hypotheses": hypothesis_summary,
        "secondary_comparisons": {
            "candidate_vs_controls": [
                "ZFUSE_NUM", "BASE_LMP", "BASE_P", "NUM_knn1_m4",
            ],
            "scope_only": list(SCOPE_DESCRIPTIONS),
            "scope_note": (
                "BUMP16, VAR64, and FREQ96 are reported separately; they do "
                "not enter the 22-item primary decision."
            ),
        },
        "scope_checks": scope_checks,
        "required_metric_names": [
            "weak_local_ap", "weak_recall_1pct", "weak_coverage_1pct",
            "strong_local_ap", "strong_coverage_1pct",
            "shift128_inner64_coverage_1pct", "far_point_1pct",
            "far_point_halo_1pct", "fa_ep_per_1k_1pct",
            "joint_recall_1pct", "vus_pr",
        ],
        "outer_lobo": {
            "gate_calibration": "other bases' N0/N1 only; DET_FAR=0.001",
            "same_gate_for_calibration_and_held": True,
            "evaluation_threshold": "other bases' N0/N1 after full candidate; FAR=0.01",
            "bootstrap_unit": "base; condition-equal-weight within base",
            "bootstrap_draws": BOOT_N,
            "bootstrap_seed": int(freeze["bootstrap_seed"]),
        },
    }
    return result


def run_confirm(
    n_bases: int,
    candidate_methods: list[str] | tuple[str, ...],
    s2b_dir: Path | None = None,
    ledger_client=None,
) -> dict:
    runtime_manifest()
    if n_bases < 3:
        raise ValueError("run-confirm needs at least three bases for outer-LOBO")
    ledger_client = ledger_client or canonical_ledger_client()
    snapshot = ledger_client.snapshot()
    plan = build_confirmation_plan(n_bases, candidate_methods, snapshot)
    sources = code_source_manifest(s2b_dir)
    plan["s2b_source_sha256"] = sources["s2b"]
    plan["s2c_source_sha256"] = sources["s2c"]
    plan["manifest_id"] = sha_json(plan)
    freeze_path = OUT / "confirm_freeze.json"
    if freeze_path.exists():
        existing = json.loads(freeze_path.read_text())
        if freeze_protocol_sha(freeze_path) != sha_json(plan):
            raise RuntimeError(
                "an existing CONF2 freeze manifest differs from this plan"
            )
    freeze_path.write_text(json.dumps(plan, indent=2) + "\n")
    read_freeze(freeze_path)
    verify_frozen_code_sources(plan, s2b_dir)
    summary = snapshot["summary"]
    gpu_cap = float(snapshot["policy"]["gpu_device_hours_cap"])
    gpu_remaining = gpu_cap - float(
        summary["gpu_device_hours_used_or_reserved"]
    )
    if gpu_remaining <= 0:
        raise RuntimeError("canonical GPU-device-hour budget is exhausted")
    gpu_hours_per_batch = min(0.01, gpu_remaining)
    bases = fx.bases("CONF2", authorization=plan)
    if len(bases) != n_bases:
        raise AssertionError("generated CONF2 base count differs from the main-model plan")
    cases = {
        (base.name, cond): case
        for base in bases
        for cond, case in fx.conditions(base, include_scope=True).items()
    }
    planned = len(cases) * fx.N_VIEWS
    if planned != int(plan["planned_encode_forwards"]):
        raise RuntimeError("generated conditions differ from the canonical forward plan")
    render_gate = _render_manifest(cases, "CONF2", s2b_dir)
    render_gate["freeze_protocol_sha256"] = freeze_protocol_sha(freeze_path)
    render_gate["freeze_manifest_id"] = plan["manifest_id"]
    render_gate_path = OUT / "confirm_render_gate.json"
    render_gate_path.write_text(json.dumps(render_gate, indent=2) + "\n")
    plan["render_gate_sha256"] = sha_file(render_gate_path)
    freeze_path.write_text(json.dumps(plan, indent=2) + "\n")
    render_rows = render_gate["conditions"]
    images_by_key = {
        key: render_case(case)[1] for key, case in sorted(cases.items())
    }
    tokens, encoder_stats = encode_cases(
        cases,
        images_by_key,
        plan,
        render_rows,
        ledger_client=ledger_client,
        gpu_hours_per_batch=gpu_hours_per_batch,
    )
    items, _score_items = score_cases(cases, tokens)
    evaluated = evaluate_outer_lobo(cases, items, plan, s2b_dir)
    result = {
        "status": "CONF2_EXECUTED",
        "seed_namespace": fx.CONF2_NAMESPACE,
        "plan": plan,
        "freeze_manifest_path": str(freeze_path),
        "freeze_manifest_sha256": sha_file(freeze_path),
        "render_gate_path": str(render_gate_path),
        "render_gate_sha256": sha_file(render_gate_path),
        "render_gate": render_gate,
        "fixture_sha256": sha_file(HERE / "s2_fixture_v2.py"),
        "pipeline_sha256": sha_file(HERE / "run_confirm.py"),
        "code_source_sha256": code_source_manifest(s2b_dir),
        "n_bases": len(bases),
        "n_conditions": len(cases),
        "encode_forwards_conservative": planned,
        "encode_stats": encoder_stats,
        "methods": list(METHOD_CONTROLS) + list(plan["candidate_methods"]),
        "conf2_generated": True,
        "vit_forward": True,
        "results": evaluated,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "confirm_results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("cpu-smoke", "plan", "freeze-render-gate", "run-confirm"),
        default="cpu-smoke",
    )
    parser.add_argument("--n-bases", type=int)
    parser.add_argument(
        "--candidates",
        nargs="+",
        choices=METHOD_CANDIDATES,
        default=list(METHOD_CANDIDATES),
    )
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--render-gate", type=Path)
    parser.add_argument("--s2b-dir", type=Path)
    args = parser.parse_args()

    # This mode is intentionally the default and cannot instantiate/import a ViT.
    if args.mode == "cpu-smoke":
        if args.n_bases not in (None, len(fx.GENERATORS)):
            parser.error(
                f"GENSMOKE has exactly {len(fx.GENERATORS)} registered bases"
            )
        result = cpu_smoke(args.candidates)
    elif args.mode == "plan":
        if args.n_bases is None:
            parser.error("--n-bases is required for --mode plan")
        ledger = canonical_ledger_client()
        result = build_confirmation_plan(
            args.n_bases, args.candidates, ledger.snapshot()
        )
        result["status"] = "PLAN_ONLY_NO_CONF2_NO_FORWARD"
    elif args.mode == "freeze-render-gate":
        if not args.freeze or not args.render_gate:
            parser.error("--freeze and --render-gate are required")
        result = freeze_render_gate(args.freeze, args.render_gate, args.s2b_dir)
    else:
        if args.n_bases is None:
            parser.error("--n-bases is required for --mode run-confirm")
        result = run_confirm(
            args.n_bases, args.candidates, args.s2b_dir
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
