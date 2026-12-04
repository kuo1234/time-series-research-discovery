#!/usr/bin/env python3
"""S2H v2 pipeline: GENSMOKE CPU preflight or frozen, gated CONF2 execution.

No CONF2 data is created unless a main-model FROZEN manifest is supplied.
No ViT forward can be reached from ``--mode cpu-smoke``.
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
UPSTREAM_REMOTE = Path.home() / "vlm4ts_repo" / "src"
WEIGHTS = (
    Path.home()
    / ".claude-science-scratch/weights/"
    / "vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
)
MAX_CONFIRM_FORWARD = 2_520
GLOBAL_FORWARD_CAP = 9_520
DET_FAR = 0.001
EVAL_FAR = 0.01
BOOT_N = 10_000

METHOD_CONTROLS = (
    "BASE_LMP",
    "BASE_P",
    "NUM_knn1_m4",
    "ZFUSE_NUM",
)
METHOD_CANDIDATES = (
    "STITCHED_PRESERVE_DET_TRIM_NUM",
    "VIEW_EXCLUDE_DET_TRIM_NUM",
    "VIEW_EXCLUDE_RAW0_DET_TRIM_NUM",
    "SCALE_SAFE_VIEWEX_DET_TRIM_NUM",
)
ALL_METHODS = METHOD_CONTROLS + METHOD_CANDIDATES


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


def runtime_manifest() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": importlib.import_module("matplotlib").__version__,
        "pillow": importlib.import_module("PIL").__version__,
    }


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


def cpu_s2b_interface_smoke(cases: dict) -> dict:
    """Exercise S2B routing/outer-LOBO with explicitly mocked visual scores."""
    from scipy.ndimage import uniform_filter1d

    items = {}
    for (base, cond), case in sorted(cases.items()):
        raw = np.asarray(case["x"], dtype=np.float64)
        # These score channels are deterministic API fixtures, not model output
        # and must never be read as detection evidence or saved as results.
        local_rng = np.random.default_rng(
            int(fx.raw_sha(raw)[:16], 16) % (2**63 - 1)
        )
        lmp = uniform_filter1d(raw, size=9, mode="nearest")
        basep = local_rng.normal(0, 1, fx.T)
        num = np.abs(np.diff(raw, prepend=raw[0]))
        lmp_views = np.stack([
            lmp[start:start + fx.WIN] for start in fx.STARTS
        ])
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
    plan = {
        "candidate_methods": list(METHOD_CANDIDATES),
        "primary_method": METHOD_CANDIDATES[0],
        "bootstrap_seed": fx.GENSMOKE_SEEDS[0],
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
    if not set(ALL_METHODS).issubset(found_methods):
        raise AssertionError(
            f"S2B interface omitted methods: {set(ALL_METHODS) - found_methods}"
        )
    if len(result["thresholds"]) != len(fx.GENERATORS) * len(ALL_METHODS):
        raise AssertionError("S2B outer-LOBO did not produce every method threshold")
    return {
        "status": "PASS_S2B_ROUTING_OUTER_LOBO_INTERFACE",
        "score_source": "deterministic mock arrays; not ViT/NUM evidence",
        "methods": sorted(found_methods),
        "n_base": len(fx.GENERATORS),
        "n_condition": len(cases),
        "condition_metric_rows": len(result["condition_metrics"]),
        "threshold_rows": len(result["thresholds"]),
        "mask_diagnostic_rows": len(result["mask_diagnostics"]),
        "candidate_invariance": invariance,
        "source_sha256": sources,
        "vit_forward": False,
        "confirm2_generated": False,
    }


def cpu_smoke() -> dict:
    """GENSMOKE-only generation/render sanity.  This function has no encoder path."""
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
    s2b_interface = cpu_s2b_interface_smoke(smoke_cases)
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
        "runtime": runtime_manifest(),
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
    if freeze["primary_method"] not in freeze["candidate_methods"]:
        raise ValueError("primary method must be in the frozen candidate list")
    if not set(freeze["candidate_methods"]).issubset(METHOD_CANDIDATES):
        raise ValueError("frozen candidate method is not implemented in this pipeline")
    if not freeze["base_ids"]:
        raise ValueError("frozen base_ids cannot be empty")
    base_keys = {
        (str(item.get("family")), int(item.get("seed", -1)))
        for item in freeze["base_ids"]
    }
    if len(base_keys) != len(freeze["base_ids"]):
        raise ValueError("frozen base_ids contain duplicates")
    if len(base_keys) < 3:
        raise ValueError("outer-LOBO requires at least three frozen base_ids")
    if len(base_keys) > MAX_CONFIRM_FORWARD // (fx.CONDITIONS_PER_BASE * fx.N_VIEWS):
        raise ValueError("frozen base count exceeds the confirmation encode reserve")
    planned = len(base_keys) * fx.CONDITIONS_PER_BASE * fx.N_VIEWS
    if int(freeze["planned_encode_forwards"]) != planned:
        raise ValueError(
            f"frozen plan says {freeze['planned_encode_forwards']} forwards; "
            f"the fixture requires {planned}"
        )
    if int(freeze["max_encode_forwards"]) > MAX_CONFIRM_FORWARD:
        raise ValueError("freeze manifest exceeds the reserved confirmation encode cap")
    if int(freeze["max_encode_forwards"]) < planned:
        raise ValueError("frozen encode cap is below the full fixture plan")
    if not isinstance(freeze["s2b_source_sha256"], dict) or not freeze["s2b_source_sha256"]:
        raise ValueError("freeze must pin the S2B candidate source hashes")
    if not isinstance(freeze["s2c_source_sha256"], dict) or not freeze["s2c_source_sha256"]:
        raise ValueError("freeze must pin the S2C/score source hashes")
    return freeze


def _render_manifest(
    cases: dict, split: str, s2b_dir: Path | None = None
) -> dict:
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
    runtime = runtime_manifest()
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


def code_source_manifest(s2b_dir: Path | None = None) -> dict:
    """Hash the candidate/scoring code that must be pinned before CONF2."""
    harness, part_a, followup1 = load_s2b_modules(s2b_dir)
    s2b_paths = {
        "s2_harness.py": Path(harness.__file__),
        "run_part_a.py": Path(part_a.__file__),
        "run_followup1.py": Path(followup1.__file__),
        "analyze_headroom.py": Path(harness.h.__file__),
        "analyze_local_boundary.py": Path(harness.local.__file__),
    }
    code_dir, vendor = i96_sources()
    fork_path = S2C_LOCAL / "s2_fork_encoder.py"
    ledger_path = S2C_LOCAL / "ledger_protocol.py"
    if not fork_path.is_file():
        fork_path = S2C_REMOTE / "s2_fork_encoder.py"
        ledger_path = S2C_REMOTE / "ledger_protocol.py"
    if not fork_path.is_file() or not ledger_path.is_file():
        raise FileNotFoundError("S2C encoder/ledger sources are unavailable")
    s2c_paths = {
        "s2_fork_encoder.py": fork_path,
        "ledger_protocol.py": ledger_path,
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


def _load_encoder_and_ledger(freeze: dict):
    if platform.system() != "Linux" or np.__version__ != "1.26.4":
        raise RuntimeError("CONF2 encode is pinned to the verified Linux/NumPy 1.26.4 runtime")
    code_dir = I96_REMOTE if I96_REMOTE.is_dir() else I96_LOCAL
    vendor = code_dir / "vendor_i94"
    sys.path[:0] = [str(code_dir), str(vendor)]
    fork_path = S2C_LOCAL / "s2_fork_encoder.py"
    ledger_path = S2C_LOCAL / "ledger_protocol.py"
    if not fork_path.is_file():
        fork_path = S2C_REMOTE / "s2_fork_encoder.py"
        ledger_path = S2C_REMOTE / "ledger_protocol.py"
    if not fork_path.is_file() or not ledger_path.is_file():
        raise FileNotFoundError("S2C encoder/ledger protocol must be present")
    sys.path.insert(0, str(fork_path.parent))
    fork_module = importlib.import_module("s2_fork_encoder")
    ledger_module = importlib.import_module("ledger_protocol")
    import i94_pipeline as pl

    if not WEIGHTS.is_file() or sha_file(WEIGHTS) != pl.WEIGHTS_SHA:
        raise RuntimeError("frozen CLIP weights are absent or have an unexpected SHA")
    torch = importlib.import_module("torch")
    if torch.__version__ != "2.13.0+cu130":
        raise RuntimeError(f"unexpected torch runtime: {torch.__version__}")
    try:
        open_clip_version = importlib.metadata.version("open_clip_torch")
    except importlib.metadata.PackageNotFoundError:
        open_clip_version = importlib.metadata.version("open-clip-torch")
    if open_clip_version != "3.2.0":
        raise RuntimeError(f"unexpected open_clip_torch runtime: {open_clip_version}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: no forward may be attempted")
    source_sha256 = {
        "s2_fork_encoder.py": sha_file(fork_path),
        "ledger_protocol.py": sha_file(ledger_path),
        "i96_core.py": sha_file(code_dir / "i96_core.py"),
        "i94_pipeline.py": sha_file(vendor / "i94_pipeline.py"),
    }
    runtime = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "open_clip_torch": open_clip_version,
    }
    return fork_module.ForkEncoder, ledger_module, pl, runtime, source_sha256


def _remote_ledger_writer(row: dict) -> None:
    """Mirror S2H ledger rows to the dedicated remote S2H directory."""
    remote_dir = Path.home() / "core2612/S2_S2H_confirm"
    remote_ledger = remote_dir / "ledger.jsonl"
    remote_lock = remote_dir / ".ledger_append.lock"
    remote_dir.mkdir(parents=True, exist_ok=True)
    import fcntl

    with remote_lock.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if remote_ledger.exists():
            for line in remote_ledger.read_text().splitlines():
                old = json.loads(line)
                if (old.get("batch_id"), old.get("status")) == (
                    row.get("batch_id"), row.get("status")
                ):
                    if old != row:
                        raise RuntimeError("divergent duplicate S2H ledger row")
                    return
        with remote_ledger.open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def encode_cases(
    cases: dict,
    images_by_key: dict,
    freeze: dict,
    render_rows: list[dict],
) -> tuple[dict, dict]:
    """Forward only after full render gate; every planned view is charged once."""
    import torch

    Encoder, ledger_module, _pl, encode_runtime, encode_sources = (
        _load_encoder_and_ledger(freeze)
    )
    planned = len(cases) * fx.N_VIEWS
    if planned != int(freeze.get("planned_encode_forwards", planned)):
        raise RuntimeError("frozen encode count differs from generated condition plan")
    if planned > min(MAX_CONFIRM_FORWARD, int(freeze.get("max_encode_forwards", MAX_CONFIRM_FORWARD))):
        raise RuntimeError(f"planned {planned} forwards exceeds the CONF2 cap")

    ledger_dir = OUT / "stage2_ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    coordinator = ledger_module.Stage2LedgerCoordinator(
        ledger_dir,
        agent="S2H_confirm",
        total_cap=GLOBAL_FORWARD_CAP,
        agent_cap=MAX_CONFIRM_FORWARD,
        remote_reader=ledger_module._read_remote_ledgers,
        remote_writer=_remote_ledger_writer,
    )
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

        def forward(batch=imgs):
            torch.cuda.synchronize()
            tokens = enc.tokens(batch, layers=(12,))[12]
            torch.cuda.synchronize()
            return tokens.detach().float().cpu().numpy()

        tokens, seconds, batch_id = coordinator.dispatch_batch(
            forward,
            n_forward=len(imgs),
            n_new_input_images=len(imgs),
            purpose=f"CONF2:{base}:{cond}:global21",
            code_sha256=code_sha,
            inputs_sha256=inputs_sha,
            metadata={
                "split": "CONF2",
                "pixel_sha256": image_sha,
                "base": base,
                "condition": cond,
                "views": list(range(fx.N_VIEWS)),
            },
        )
        if tokens.shape != (fx.N_VIEWS, 15, 15, 896) or not np.isfinite(tokens).all():
            raise RuntimeError(f"invalid token tensor for {base}|{cond}: {tokens.shape}")
        token_by_key[(base, cond)] = tokens
        ledger_rows.append({
            "batch_id": batch_id,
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


def _make_methods(item: dict, gate: dict, s2b) -> tuple[dict, dict]:
    harness, part_a, followup1 = s2b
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
    for scoring, name in (
        ("VIEW", "VIEW_EXCLUDE_DET_TRIM_NUM"),
        ("VIEW_RAW0", "VIEW_EXCLUDE_RAW0_DET_TRIM_NUM"),
    ):
        fn = harness.make_candidate("DET_TRIM", "NUM", scoring)
        value, diag = fn(condition_inputs)
        method_scores[name] = value
        diagnostics[name] = diag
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
    if (
        freeze.get("s2b_source_sha256") != sources["s2b"]
        or freeze.get("s2c_source_sha256") != sources["s2c"]
    ):
        raise RuntimeError("candidate/score source hashes are not frozen")
    bases = sorted({base for base, _cond in cases})
    if len(bases) < 3:
        raise ValueError("outer-LOBO inference requires at least three independent bases")
    requested = tuple(dict.fromkeys(
        METHOD_CONTROLS + tuple(freeze["candidate_methods"])
    ))
    if not set(requested).issubset(ALL_METHODS):
        raise ValueError(f"unsupported frozen method set: {requested}")
    score_rows, threshold_rows, diagnostic_rows = [], [], []
    scores_by_fold = {}
    for held in bases:
        gate = _fold_gate(items, bases, held, s2b)
        fold_scores, fold_diags = {}, {}
        for key in sorted(cases):
            values, diagnostics = _make_methods(items[key], gate, s2b)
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
        for metric in metric_names:
            if metric in row and np.isfinite(row[metric]):
                base_metrics.setdefault(
                    (row["base"], row["group"], row["method"], metric), []
                ).append(float(row[metric]))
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
            for control in controls:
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
    result = {
        "condition_metrics": metric_rows,
        "metric_summary": summary_rows,
        "paired_deltas": paired_rows,
        "thresholds": threshold_rows,
        "mask_diagnostics": diagnostic_rows,
        "trigger_summary": trigger_rows,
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
    freeze_path: Path,
    gate_path: Path,
    s2b_dir: Path | None = None,
) -> dict:
    freeze = read_freeze(freeze_path)
    frozen_sources = verify_frozen_code_sources(freeze, s2b_dir)
    bases = fx.bases("CONF2", authorization=freeze)
    if len(bases) != len(freeze["base_ids"]):
        raise AssertionError("generated CONF2 base count differs from freeze")
    cases = {
        (base.name, cond): case
        for base in bases
        for cond, case in fx.conditions(base, include_scope=True).items()
    }
    planned = len(cases) * fx.N_VIEWS
    if planned > MAX_CONFIRM_FORWARD:
        raise RuntimeError(
            f"full confirmation plan needs {planned} forwards > {MAX_CONFIRM_FORWARD}"
        )
    _freeze, render_rows = validate_render_gate(
        freeze_path, gate_path, cases, s2b_dir
    )
    images_by_key = {
        key: render_case(case)[1] for key, case in sorted(cases.items())
    }
    tokens, encoder_stats = encode_cases(cases, images_by_key, freeze, render_rows)
    items, _score_items = score_cases(cases, tokens)
    evaluated = evaluate_outer_lobo(cases, items, freeze, s2b_dir)
    result = {
        "status": "CONF2_EXECUTED",
        "seed_namespace": fx.CONF2_NAMESPACE,
        "freeze_sha256": sha_file(freeze_path),
        "render_gate_sha256": sha_file(gate_path),
        "fixture_sha256": sha_file(HERE / "s2_fixture_v2.py"),
        "pipeline_sha256": sha_file(HERE / "run_confirm.py"),
        "frozen_code_source_sha256": frozen_sources,
        "n_bases": len(bases),
        "n_conditions": len(cases),
        "encode_forwards_conservative": planned,
        "encode_stats": encoder_stats,
        "methods": list(METHOD_CONTROLS) + list(freeze["candidate_methods"]),
        "confirm2_generated": True,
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
        choices=("cpu-smoke", "freeze-render-gate", "run-confirm"),
        default="cpu-smoke",
    )
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--render-gate", type=Path)
    parser.add_argument("--s2b-dir", type=Path)
    args = parser.parse_args()

    # This mode is intentionally the default and cannot instantiate/import a ViT.
    if args.mode == "cpu-smoke":
        result = cpu_smoke()
    elif args.mode == "freeze-render-gate":
        if not args.freeze or not args.render_gate:
            parser.error("--freeze and --render-gate are required")
        result = freeze_render_gate(args.freeze, args.render_gate, args.s2b_dir)
    else:
        if not args.freeze or not args.render_gate:
            parser.error("--freeze and --render-gate are required")
        result = run_confirm(args.freeze, args.render_gate, args.s2b_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
