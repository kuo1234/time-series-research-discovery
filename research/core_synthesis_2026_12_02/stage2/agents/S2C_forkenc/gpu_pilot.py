#!/usr/bin/env python3
"""Bounded GPU parity and throughput checks; run only after raw/render gate passes."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import fcntl
import platform
from pathlib import Path

import numpy as np
import torch

HOME = Path.home()
I96 = HOME / "i96_r1" / "code_v5"
sys.path.insert(0, str(I96))
sys.path.insert(0, str(I96 / "vendor_i94"))

import i96_core as core  # noqa: E402
import i94_fixture as fx  # noqa: E402
import i94_pipeline as pl  # noqa: E402
from s2_fork_encoder import (  # noqa: E402
    ForkEncoder,
    Intervention,
    footprint,
    raster_diff_footprint,
    repair_render,
    view_overlaps_mask,
)
from ledger_protocol import (  # noqa: E402
    Stage2LedgerCoordinator,
    ledger_total,
)


OUT = HOME / "core2612" / "S2_S2C_forkenc"
P1 = HOME / "i96_r1" / "p1" / "run"
I1 = HOME / "i102" / "out" / "i1"
WEIGHTS = HOME / ".claude-science-scratch" / "weights" / "vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
CAP = 200
STAGE2_CAP = 9_520
LAYER_SET = tuple(range(1, 13))
P1_PARITY_KEY = ("AR2_202612010001", "S|SHIFT128_a3|SAME")
I1_KEY = ("AR2_202612010001", "WS|SPIKE4_a0.4|SHIFT128_a3|NEAR")
APPROVED_GPU_RUNTIME = {
    "torch": "2.13.0+cu130",
    "cuda": "13.0",
    "device": "NVIDIA GB10",
    "numpy": "1.26.4",
    "open_clip": "3.2.0",
}


def require(condition: object, message: str) -> None:
    """A safety check that remains active under `python -O`."""
    if not condition:
        raise RuntimeError(message)


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def raw_sha(series: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(series, dtype="<f8").view(np.uint8)
    ).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_sha() -> str:
    paths = (
        Path(__file__),
        Path(__file__).with_name("s2_fork_encoder.py"),
        Path(__file__).with_name("ledger_protocol.py"),
        Path(__file__).with_name("parity_replay.py"),
    )
    manifest = {path.name: file_sha(path) for path in paths}
    return hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def source_manifest() -> dict[str, str]:
    paths = (
        Path(__file__),
        Path(__file__).with_name("s2_fork_encoder.py"),
        Path(__file__).with_name("ledger_protocol.py"),
        Path(__file__).with_name("parity_replay.py"),
    )
    return {path.name: file_sha(path) for path in paths}


def runtime_manifest() -> dict:
    import open_clip

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": (
            torch.cuda.get_device_name()
            if torch.cuda.is_available()
            else "cuda-unavailable"
        ),
        "open_clip": getattr(open_clip, "__version__", "unknown"),
        "weights_sha256": core.WEIGHTS_SHA,
    }


def validate_render_gate() -> tuple[dict, dict]:
    parity = json.loads((OUT / "raw_render_parity_summary.json").read_text())
    require(
        parity.get("all_pass") is True,
        "raw/render parity failed; GPU gate closed",
    )
    current_runtime = runtime_manifest()
    for key, expected in APPROVED_GPU_RUNTIME.items():
        require(
            current_runtime.get(key) == expected,
            f"unapproved runtime {key}: "
            f"{current_runtime.get(key)!r} != {expected!r}",
        )
    require(
        parity.get("numpy") == current_runtime["numpy"],
        "NumPy differs from the raw/render replay runtime",
    )
    current_s2c_sources = source_manifest()
    require(
        current_s2c_sources == parity.get("s2c_source_sha256"),
        "S2C source SHA differs from the source-bound render replay",
    )

    source_hashes = {
        "i96_core.py": file_sha(I96 / "i96_core.py"),
        "i94_pipeline.py": file_sha(I96 / "vendor_i94" / "i94_pipeline.py"),
        "i94_fixture.py": file_sha(I96 / "vendor_i94" / "i94_fixture.py"),
    }
    expected_sources = {
        "i96_core.py": parity.get("i96_core_sha256"),
        "i94_pipeline.py": parity.get("pipeline_sha256"),
        "i94_fixture.py": parity.get("fixture_sha256"),
    }
    require(
        source_hashes == expected_sources,
        f"raw/render source SHA mismatch: {source_hashes} != {expected_sources}",
    )

    artifact_paths = {
        "expected_raw_inputs.csv": OUT / "verified_raw_inputs.csv",
        "p1_plan.json": P1 / "plan.json",
        "p1_cache_manifest.json": P1 / "cache_manifest.json",
        "i1_ledger.jsonl": I1 / "ledger.jsonl",
        "raw_render_parity_by_case.csv": OUT / "raw_render_parity_by_case.csv",
    }
    expected_artifacts = parity.get("artifact_sha256", {})
    actual_artifacts = {
        name: file_sha(path) for name, path in artifact_paths.items()
    }
    require(
        actual_artifacts == expected_artifacts,
        f"parity artifact SHA mismatch: {actual_artifacts} != {expected_artifacts}",
    )
    return current_runtime, {
        "parity_summary_sha256": file_sha(OUT / "raw_render_parity_summary.json"),
        "artifact_sha256": actual_artifacts,
        "source_sha256": source_hashes,
        "s2c_source_sha256": current_s2c_sources,
    }


def input_sha(images: np.ndarray, intervention: Intervention | None) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(images).view(np.uint8))
    if intervention is None:
        h.update(b"no_intervention")
    else:
        h.update(
            json.dumps(
                dict(
                    mode=intervention.mode,
                    layers=intervention.layers,
                    key_tokens=None
                    if intervention.key_tokens is None
                    else [sorted(set(map(int, x))) for x in intervention.key_tokens],
                    cls_mode=intervention.cls_mode,
                    symmetric=intervention.symmetric,
                    include_cls=intervention.include_cls,
                    window=intervention.window,
                ),
                sort_keys=True,
            ).encode()
        )
    h.update(core.pl.WEIGHTS_SHA.encode())
    return h.hexdigest()


def load_p1_tokens(base: str, cond: str) -> np.ndarray:
    manifest = json.loads((P1 / "cache_manifest.json").read_text())
    plan = json.loads((P1 / "plan.json").read_text())
    entries = {
        (e["base"], e["cond"]): e
        for e in manifest["entries"]
    }
    cases = {(c["base"], c["cond"]): c for c in plan["cases"]}
    entry = entries[(base, cond)]
    require(
        entry["raw_sha256"] == cases[(base, cond)]["raw_sha256"],
        f"P1 raw SHA mismatch for {base}|{cond}",
    )
    token_path = P1 / entry["cache_path"]
    require(
        file_sha(token_path) == entry["cache_sha256"],
        f"P1 token file SHA mismatch for {base}|{cond}",
    )
    with np.load(token_path) as z:
        tokens = np.asarray(z["global"], dtype=np.float32)
    require(
        array_sha(tokens) == entry["token_sha256"]["global"],
        f"P1 token array SHA mismatch for {base}|{cond}",
    )
    return tokens


def p1_entry(base: str, cond: str) -> tuple[dict, dict]:
    manifest = json.loads((P1 / "cache_manifest.json").read_text())
    plan = json.loads((P1 / "plan.json").read_text())
    entries = {(e["base"], e["cond"]): e for e in manifest["entries"]}
    cases = {(c["base"], c["cond"]): c for c in plan["cases"]}
    entry = entries[(base, cond)]
    case = cases[(base, cond)]
    require(
        entry["raw_sha256"] == case["raw_sha256"],
        f"P1 plan/manifest raw SHA mismatch for {base}|{cond}",
    )
    return entry, case


def cosine_stats(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float32).reshape(-1, a.shape[-1])
    b = np.asarray(b, dtype=np.float32).reshape(-1, b.shape[-1])
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cos = np.sum(a * b, axis=-1) / np.maximum(denom, 1e-20)
    return {
        "n": int(len(cos)),
        "min_cos": float(np.min(cos)),
        "mean_cos": float(np.mean(cos)),
        "median_cos": float(np.median(cos)),
    }


def read_stage2_ledger_layout() -> dict[str, list[dict]]:
    """Read the existing same-host `~/core2612/S2_*/ledger*.jsonl` mirrors."""
    root = HOME / "core2612"
    paths = set(root.glob("S2_*/ledger.jsonl"))
    paths.update(root.glob("S2_*/ledger/ledger.jsonl"))
    out: dict[str, list[dict]] = {}
    for path in sorted(paths):
        folder = path.parent.parent if path.parent.name == "ledger" else path.parent
        agent = folder.name.removeprefix("S2_")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        out.setdefault(agent, []).extend(rows)
    return out


def append_ledger_mirror(row: dict) -> None:
    """Append one coordinator row to the canonical GPU-host S2C ledger."""
    ledger = OUT / "ledger.jsonl"
    lock = OUT / ".ledger_append.lock"
    OUT.mkdir(parents=True, exist_ok=True)
    with lock.open("a+") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        if ledger.exists():
            for line in ledger.read_text().splitlines():
                old = json.loads(line)
                if (
                    row.get("batch_id")
                    and (old.get("batch_id"), old.get("status"))
                    == (row.get("batch_id"), row.get("status"))
                ):
                    if old != row:
                        raise RuntimeError("divergent duplicate batch/status in S2C ledger")
                    return
        data = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
        fd = os.open(ledger, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def encode_logged(
    enc: ForkEncoder,
    images: np.ndarray,
    purpose: str,
    code_hash: str,
    *,
    coordinator: Stage2LedgerCoordinator,
    original_images: np.ndarray,
    expected_original_sha256: str,
    source_indices: list[int],
    runtime_sha256: str,
    intervention: Intervention | None = None,
    new_inputs: int = 0,
    repair_recipe: dict | None = None,
) -> tuple[np.ndarray, float]:
    original_images = np.ascontiguousarray(original_images)
    images = np.ascontiguousarray(images)
    actual_original_sha = array_sha(original_images)
    if actual_original_sha != expected_original_sha256:
        raise RuntimeError(
            "original-condition pixel SHA mismatch before forward: "
            f"{actual_original_sha} != {expected_original_sha256}"
        )
    if len(source_indices) != len(images):
        raise ValueError("one source view index is required for every forward image")
    expected_source_images = original_images[np.asarray(source_indices, dtype=int)]
    if repair_recipe is None and not np.array_equal(images, expected_source_images):
        raise RuntimeError("forward images differ from the verified original views")
    if repair_recipe is not None and np.array_equal(images, expected_source_images):
        raise RuntimeError("repair recipe supplied but forward images are unmodified")

    image_bytes_sha = array_sha(images)
    recipe_json = (
        None
        if repair_recipe is None
        else json.dumps(repair_recipe, sort_keys=True, separators=(",", ":"))
    )
    recipe_sha = (
        None
        if recipe_json is None
        else hashlib.sha256(recipe_json.encode()).hexdigest()
    )
    metadata = {
        "runtime_sha256": runtime_sha256,
        "source_sha256": code_hash,
        "original_pixel_sha256": actual_original_sha,
        "forward_image_bytes_sha256": image_bytes_sha,
        "source_view_indices": [int(i) for i in source_indices],
        "repair_recipe_sha256": recipe_sha,
    }
    n_forward = int(len(images))

    def forward():
        # The durable reservation precedes both CUDA synchronization and
        # `tokens`; an exception at either point remains conservatively charged.
        torch.cuda.synchronize()
        tokens = enc.tokens(images, layers=(12,), intervention=intervention)[12]
        torch.cuda.synchronize()
        return tokens

    tokens, elapsed, _batch_id = coordinator.dispatch_batch(
        forward,
        n_forward=n_forward,
        n_new_input_images=new_inputs,
        purpose=purpose,
        code_sha256=code_hash,
        inputs_sha256=hashlib.sha256(
            (
                input_sha(images, intervention)
                + (recipe_sha or "")
                + expected_original_sha256
            ).encode()
        ).hexdigest(),
        metadata=metadata,
    )
    return tokens.detach().float().cpu().numpy(), elapsed


def _legacy_main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runtime, gate_artifacts = validate_render_gate()
    require(torch.cuda.is_available(), "CUDA is required for this bounded pilot")
    torch.set_num_threads(6)
    print(json.dumps(runtime, sort_keys=True), flush=True)

    sources = source_manifest()
    code_hash = source_sha()
    runtime_hash = hashlib.sha256(
        json.dumps(runtime, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    coordinator_dir = OUT / "stage2_ledger"
    coordinator_dir.mkdir(parents=True, exist_ok=True)
    coordinator = Stage2LedgerCoordinator(
        coordinator_dir,
        total_cap=STAGE2_CAP,
        agent_cap=CAP,
        remote_reader=read_stage2_ledger_layout,
        remote_writer=append_ledger_mirror,
    )
    already = ledger_total(coordinator_dir, remote_reader=read_stage2_ledger_layout)

    p1_base, p1_cond = P1_PARITY_KEY
    bases = {base.name: base for base in fx.bases("DEV", n_per_gen=2)}
    p1_cases = fx.conditions(
        bases[p1_base], fx.WEAK_CORE,
        ("SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3"), fx.POS_CORE,
    )
    p1_raw = np.asarray(p1_cases[p1_cond]["x"], dtype=np.float64)
    p1_entry_manifest, p1_case = p1_entry(p1_base, p1_cond)
    require(raw_sha(p1_raw) == p1_case["raw_sha256"], "P1 raw SHA mismatch")
    p1_images = np.stack(pl.render_series(p1_raw, pl.Own()))
    p1_pixel_sha = array_sha(p1_images)
    require(
        p1_pixel_sha == p1_entry_manifest["global_render_sha256"],
        "P1 rendered pixel SHA mismatch",
    )
    p1_reference = load_p1_tokens(p1_base, p1_cond)

    # Prepare the gold-mask I1 sanity input without reading CONFIRM material.
    i1_base, i1_cond = I1_KEY
    i1_cases = fx.conditions(
        bases[i1_base], fx.WEAK_CORE,
        ("SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3"), fx.POS_CORE,
    )
    i1_raw = np.asarray(i1_cases[i1_cond]["x"], dtype=np.float64)
    i1_entry_manifest, i1_case = p1_entry(i1_base, i1_cond)
    require(raw_sha(i1_raw) == i1_case["raw_sha256"], "I1 raw SHA mismatch")
    i1_own = pl.Own()
    i1_own_fit = i1_own.fit(i1_raw)
    i1_images = np.stack(pl.render_series(i1_raw, i1_own))
    i1_pixel_sha = array_sha(i1_images)
    require(
        i1_pixel_sha == i1_entry_manifest["global_render_sha256"],
        "I1 rendered pixel SHA mismatch",
    )

    strong_spans = [
        (int(event["start"]), int(event["end"]))
        for event in i1_cases[i1_cond]["labels"]["events"]
        if event["cls"] == "strong"
    ]
    require(len(strong_spans) == 1, "expected exactly one strong span")
    event_start, event_end = strong_spans[0]
    time_mask = np.zeros(core.T, dtype=bool)
    time_mask[event_start:event_end] = True
    overlapping = [
        i for i, start in enumerate(core.STARTS60)
        if view_overlaps_mask(time_mask, int(start), core.WIN)
    ]
    geometry_fps = {
        i: footprint(time_mask, int(core.STARTS60[i]), spill_px=1, rule="any")
        for i in overlapping
    }
    repair = repair_render(
        i1_raw, i1_own_fit, time_mask, "linear_interp", seed=20261203,
        starts=core.STARTS60,
    )
    repair_view_indices = list(repair.view_indices)
    require(
        set(overlapping).issubset(repair_view_indices),
        "repair render omitted an overlapping view",
    )
    repair_images = np.stack([repair.images_by_view[i] for i in repair_view_indices])
    raster_fps = {
        i: raster_diff_footprint(i1_images[i], repair.images_by_view[i])
        for i in repair_view_indices
    }
    key_sets = [raster_fps[i].token_indices.tolist() for i in overlapping]

    # Verify the archived I1 c-tilde render and token payload before dispatch.
    i1_rows = [
        json.loads(line) for line in (I1 / "ledger.jsonl").read_text().splitlines()
        if line.strip()
    ]
    i1_ledger = {row["key"]: row for row in i1_rows if row.get("key") != "smoke"}
    partner_cond = "N0" if i1_cond.startswith("S|") else f"W|{i1_cond.split('|')[1]}"
    partner_raw = np.asarray(i1_cases[partner_cond]["x"], dtype=np.float64)
    ctilde = i1_own.apply(partner_raw, i1_own_fit)
    ctilde_images = np.stack(
        [pl.draw(ctilde[start:start + core.WIN], int(start)) for start in core.STARTS60]
    )
    i1_record = i1_ledger[f"{i1_base}|{i1_cond}"]
    require(
        array_sha(ctilde_images) == i1_record["render_sha256"],
        "I1 c-tilde render SHA mismatch",
    )
    tilde_path = I1 / "tokens" / f"{i1_base}__{i1_cond.replace('|', '~')}.npz"
    require(
        file_sha(tilde_path) == i1_record["file_sha256"],
        "I1 c-tilde token file SHA mismatch",
    )
    with np.load(tilde_path) as data:
        i1_all_tilde = np.asarray(data["global_"], dtype=np.float32)
    require(
        array_sha(i1_all_tilde) == i1_record["token_sha256"],
        "I1 c-tilde token array SHA mismatch",
    )

    throughput_indices = [i % len(p1_images) for i in range(64)]
    throughput_images = p1_images[throughput_indices]
    throughput_mask = Intervention(
        mode="key_block", layers=LAYER_SET,
        key_tokens=[[0, 1, 15, 16]] * 64, cls_mode="none",
    )
    all_allow = Intervention(
        mode="key_block", layers=LAYER_SET,
        key_tokens=[[] for _ in p1_images], cls_mode="none",
    )
    i1_intervention = Intervention(
        mode="key_block", layers=LAYER_SET,
        key_tokens=key_sets, cls_mode="none",
    )
    planned = 21 + 21 + len(overlapping) + len(repair_view_indices) + 64 + 64
    require(
        already + planned <= CAP,
        f"S2C agent cap exceeded: {already}+{planned}>{CAP}",
    )
    require(
        already + planned <= STAGE2_CAP,
        f"Stage-2 cap exceeded: {already}+{planned}>{STAGE2_CAP}",
    )

    own_fit_recipe = {
        "const": bool(i1_own_fit["const"]),
        "line_sha256": array_sha(np.asarray(i1_own_fit["line"], dtype="<f8")),
        "lo": i1_own_fit.get("lo"),
        "hi": i1_own_fit.get("hi"),
        "fallback": i1_own_fit.get("fallback"),
    }
    repair_recipe = {
        "condition": f"{i1_base}|{i1_cond}",
        "mode": "linear_interp",
        "seed": 20261203,
        "spill_px_sample_margin": 1,
        "mask_sha256": hashlib.sha256(np.packbits(time_mask).tobytes()).hexdigest(),
        "own_fit": own_fit_recipe,
        "original_pixel_sha256": i1_pixel_sha,
        "repair_image_bytes_sha256": array_sha(repair_images),
        "view_indices": repair_view_indices,
        "geometry_patch_columns": {
            str(i): fp.patch_columns.tolist() for i, fp in geometry_fps.items()
        },
        "raster_patch_columns": {
            str(i): fp.patch_columns.tolist() for i, fp in raster_fps.items()
        },
    }
    pre_run_ledger_sha = (
        file_sha(OUT / "ledger.jsonl") if (OUT / "ledger.jsonl").exists() else None
    )
    (OUT / "pilot_inputs.json").write_text(
        json.dumps(
            {
                "p1_key": f"{p1_base}|{p1_cond}",
                "i1_key": f"{i1_base}|{i1_cond}",
                "i1_span": [event_start, event_end],
                "overlapping_views": overlapping,
                "repair_view_indices": repair_view_indices,
                "geometry_patch_counts": {
                    str(i): len(fp.patch_columns) for i, fp in geometry_fps.items()
                },
                "raster_patch_counts": {
                    str(i): len(fp.patch_columns) for i, fp in raster_fps.items()
                },
                "repair_image_bytes_sha256": array_sha(repair_images),
                "repair_recipe_sha256": hashlib.sha256(
                    json.dumps(repair_recipe, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
                "planned_n_forward": planned,
                "prior_ledger_n_forward": already,
                "source_manifest": sources,
                "source_sha256": code_hash,
                "runtime": runtime,
                "runtime_sha256": runtime_hash,
                "gate_artifacts": gate_artifacts,
                "pre_run_s2c_ledger_sha256": pre_run_ledger_sha,
                "p1_original_pixel_sha256": p1_pixel_sha,
                "i1_original_pixel_sha256": i1_pixel_sha,
                "i1_ctilde_pixel_sha256": array_sha(ctilde_images),
            },
            indent=2,
        ) + "\n"
    )

    enc = ForkEncoder(WEIGHTS, device="cuda", bs=64)
    rows: list[dict] = []

    plain, sec = encode_logged(
        enc, p1_images, "p1_no_intervention_parity_21", code_hash,
        coordinator=coordinator, original_images=p1_images,
        expected_original_sha256=p1_pixel_sha,
        source_indices=list(range(len(p1_images))), runtime_sha256=runtime_hash,
        new_inputs=21,
    )
    p1_diff = np.abs(plain - p1_reference)
    p1_cos = cosine_stats(plain, p1_reference)
    rows.append({
        "check": "p1_no_intervention", "n_forward": 21, "seconds": sec,
        "max_abs": float(p1_diff.max()), "mean_abs": float(p1_diff.mean()), **p1_cos,
    })
    if p1_diff.max() > 1e-4 or p1_cos["min_cos"] < 0.9999:
        (OUT / "gpu_parity.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
        raise SystemExit("no-intervention P1 encoder parity failed")

    allowed, sec = encode_logged(
        enc, p1_images, "p1_all_allowed_mask_parity_21", code_hash,
        coordinator=coordinator, original_images=p1_images,
        expected_original_sha256=p1_pixel_sha,
        source_indices=list(range(len(p1_images))), runtime_sha256=runtime_hash,
        intervention=all_allow, new_inputs=0,
    )
    allow_diff = np.abs(allowed - plain)
    allow_cos = cosine_stats(allowed, plain)
    rows.append({
        "check": "all_allowed_vs_no_mask", "n_forward": 21, "seconds": sec,
        "max_abs": float(allow_diff.max()), "mean_abs": float(allow_diff.mean()), **allow_cos,
    })

    i1_masked, sec = encode_logged(
        enc, i1_images[overlapping], "i1_gold_key_block_overlapping_views", code_hash,
        coordinator=coordinator, original_images=i1_images,
        expected_original_sha256=i1_pixel_sha, source_indices=overlapping,
        runtime_sha256=runtime_hash, intervention=i1_intervention,
        new_inputs=len(overlapping),
    )
    i1_orig = load_p1_tokens(i1_base, i1_cond)[overlapping].reshape(len(overlapping), 225, -1)
    i1_tilde_overlap = i1_all_tilde[overlapping].reshape(len(overlapping), 225, -1)
    fork_flat = i1_masked.reshape(len(overlapping), 225, -1)
    outside_rows = []
    for position, keys in enumerate(key_sets):
        outside = np.ones(225, dtype=bool)
        outside[np.asarray(keys, dtype=int)] = False
        outside_rows.append((position, outside))
    fork_out = np.concatenate([fork_flat[position, mask] for position, mask in outside_rows])
    orig_out = np.concatenate([i1_orig[position, mask] for position, mask in outside_rows])
    tilde_out = np.concatenate([i1_tilde_overlap[position, mask] for position, mask in outside_rows])
    rows.append({
        "check": "gold_key_block_outside_vs_i1_tilde",
        "n_forward": len(overlapping), "seconds": sec,
        "n_outside_tokens": int(len(fork_out)),
        "fork_vs_tilde": cosine_stats(fork_out, tilde_out),
        "original_c_vs_tilde": cosine_stats(orig_out, tilde_out),
    })

    i1_repaired, sec = encode_logged(
        enc, repair_images, "i1_linear_interp_repair_overlapping_views", code_hash,
        coordinator=coordinator, original_images=i1_images,
        expected_original_sha256=i1_pixel_sha, source_indices=repair_view_indices,
        runtime_sha256=runtime_hash, new_inputs=len(repair_view_indices),
        repair_recipe=repair_recipe,
    )
    repair_flat = i1_repaired.reshape(len(repair_view_indices), 225, -1)
    repair_tilde = i1_all_tilde[repair_view_indices].reshape(len(repair_view_indices), 225, -1)
    repair_outside_rows = []
    for position, view_index in enumerate(repair_view_indices):
        outside = np.ones(225, dtype=bool)
        keys = raster_fps[view_index].token_indices
        outside[np.asarray(keys, dtype=int)] = False
        repair_outside_rows.append((position, outside))
    repair_out = np.concatenate([
        repair_flat[position, mask] for position, mask in repair_outside_rows
    ])
    repair_tilde_out = np.concatenate([
        repair_tilde[position, mask] for position, mask in repair_outside_rows
    ])
    rows.append({
        "check": "linear_interp_repair_vs_i1_tilde",
        "n_forward": len(repair_view_indices), "seconds": sec,
        "all_tokens": cosine_stats(repair_flat, repair_tilde),
        "outside_raster_footprint_tokens": cosine_stats(repair_out, repair_tilde_out),
    })

    _, sec_plain = encode_logged(
        enc, throughput_images, "throughput_batch64_no_mask", code_hash,
        coordinator=coordinator, original_images=p1_images,
        expected_original_sha256=p1_pixel_sha, source_indices=throughput_indices,
        runtime_sha256=runtime_hash, new_inputs=0,
    )
    _, sec_mask = encode_logged(
        enc, throughput_images, "throughput_batch64_key_block", code_hash,
        coordinator=coordinator, original_images=p1_images,
        expected_original_sha256=p1_pixel_sha, source_indices=throughput_indices,
        runtime_sha256=runtime_hash, intervention=throughput_mask, new_inputs=0,
    )
    throughput = {
        "batch_size": 64,
        "no_mask_seconds": sec_plain,
        "no_mask_img_s": 64.0 / sec_plain,
        "masked_seconds": sec_mask,
        "masked_img_s": 64.0 / sec_mask,
        "estimated_7000_forward_gpu_hours_no_mask": 7000.0 / (64.0 / sec_plain) / 3600.0,
        "estimated_7000_forward_gpu_hours_masked": 7000.0 / (64.0 / sec_mask) / 3600.0,
    }
    summary = {
        "encode_n_forward": sum(int(row["n_forward"]) for row in rows) + 128,
        "ledger_n_forward": ledger_total(
            coordinator_dir, remote_reader=read_stage2_ledger_layout
        ),
        "cap": CAP,
        "stage2_cap": STAGE2_CAP,
        "source_manifest": sources,
        "source_sha256": code_hash,
        "runtime": runtime,
        "runtime_sha256": runtime_hash,
        "gate_artifacts": gate_artifacts,
        "s2c_ledger_sha256": file_sha(OUT / "ledger.jsonl"),
        "p1_parity_pass": p1_diff.max() <= 1e-4 and p1_cos["min_cos"] >= 0.9999,
        "all_allowed_exact_path": {
            "max_abs": float(allow_diff.max()),
            "mean_abs": float(allow_diff.mean()),
            **allow_cos,
            "numerically_matches": allow_diff.max() <= 1e-4 and allow_cos["min_cos"] >= 0.9999,
        },
        "parity_rows": rows,
        "throughput": throughput,
        "versions": enc.versions,
    }
    (OUT / "gpu_parity.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    raise RuntimeError(
        "legacy gpu_pilot entry is disabled; use the explicit pilot_v1p "
        "CPU-preflight command. GPU dispatch remains unauthorized."
    )


if __name__ == "__main__":
    main()
