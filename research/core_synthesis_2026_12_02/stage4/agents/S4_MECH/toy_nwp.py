#!/usr/bin/env python3
"""Controlled quasi-periodic toy experiment with real ViT4TS CLIP forwards."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
STAGE4 = HERE.parents[1]
MAIN = STAGE4 / "agents/S4_MAIN"
sys.path.insert(0, str(MAIN))
import lab  # noqa: E402
from e6_view_nuisance import variants  # noqa: E402
from e1_scale_align import sub_refs  # noqa: E402

SEED_START = 202712060301
T, W, S = 1440, 240, 60
METHODS = {"BASE": "X12", "W": "W12", "PW": "PW12", "NWP": "NWP12"}
EVENTS = ("clean", "morphology_cycle", "noise_burst", "level_shift", "single_spike")
REGIMES = {
    "phase_low_amp_low": (0.001, 0.04),
    "phase_high_amp_low": (0.012, 0.04),
    "phase_low_amp_high": (0.001, 0.30),
    "phase_high_amp_high": (0.012, 0.30),
}


def series_for(seed, phase_jitter, amp_depth):
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float64)
    period = 64.0
    phase = np.cumsum(rng.normal(0.0, phase_jitter, T))
    phase += rng.uniform(0, 2 * np.pi)
    amp_phase = rng.uniform(0, 2 * np.pi)
    amp = 1.0 + amp_depth * (
        0.75 * np.sin(2 * np.pi * t / (8 * period) + amp_phase)
        + 0.25 * np.sin(2 * np.pi * t / (3 * period) + 0.7 * amp_phase)
    )
    angle = 2 * np.pi * t / period + phase
    clean = amp * (np.sin(angle) + 0.18 * np.sin(2 * angle + 0.3))
    clean += rng.normal(0.0, 0.045, T)
    return clean, angle, rng


def inject(clean, angle, rng, event):
    x = clean.copy()
    if event == "clean":
        return x, None
    if event == "morphology_cycle":
        a, b = 704, 768
        x[a:b] += 0.75 * np.sin(3 * angle[a:b] + 0.25)
    elif event == "noise_burst":
        a, b = 704, 752
        x[a:b] += rng.normal(0.0, 1.2 * np.std(clean), b - a)
    elif event == "level_shift":
        a, b = 704, 832
        x[a:b] += 1.2 * np.std(clean)
    elif event == "single_spike":
        a, b = 736, 737
        x[a] += 5.0 * np.std(clean)
    else:
        raise ValueError(event)
    return x, (a, b)


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_ledger(row):
    local = STAGE4 / "ledger/stage4_ledger.jsonl"
    local.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, sort_keys=True) + "\n"
    with local.open("a") as f:
        f.write(line)
    # The remote entry mirrors the local one, as required by the shared brief.
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "kuo",
         "cat >> ~/core2612/S4_LEDGER/stage4_ledger.jsonl"],
        input=line, text=True, capture_output=True, timeout=40,
    )
    if proc.returncode:
        raise RuntimeError(f"remote ledger append failed: {proc.stderr}")


def main():
    import torch
    import i94_eval

    rows = []
    n_forward = 0
    encode_seconds = score_seconds = knn_gpu_seconds = 0.0
    input_hashes = []
    status = "ok"
    encoder = lab.enc()
    started = time.perf_counter()
    try:
        n_case = len(REGIMES) * 5 * len(EVENTS)
        case_i = 0
        for seed_offset in range(5):
            seed = SEED_START + seed_offset
            for regime, (phase_jitter, amp_depth) in REGIMES.items():
                clean, angle, rng = series_for(seed, phase_jitter, amp_depth)
                for event in EVENTS:
                    case_i += 1
                    x, span = inject(clean, angle, rng, event)
                    y = np.zeros(T, dtype=np.int8)
                    if span:
                        y[span[0]:span[1]] = 1
                    z = lab.own(x)
                    starts = lab.starts_of(T, W, S)
                    imgs = np.stack([lab.draw(z[s:s + W]) for s in starts]).astype(np.uint8)
                    input_hashes.append(sha_array(imgs))
                    t0 = time.perf_counter()
                    # One image consumes one forward; count the attempted batch
                    # before entering the encoder so a failed forward is not lost.
                    n_forward += len(imgs)
                    with torch.inference_mode():
                        out = encoder.tokens(imgs, layers=(12,))
                    torch.mps.synchronize()
                    encode_seconds += time.perf_counter() - t0
                    tok = out[12].detach().float().cpu().numpy().reshape(len(imgs), 225, -1)

                    t1 = time.perf_counter()
                    feat, trace_ratio = variants(tok, starts)
                    ref = sub_refs(len(starts), 400)
                    excl = lab.overlap_excl(starts, W)[:, ref]
                    row0 = {
                        "seed": seed, "regime": regime, "phase_jitter_sd": phase_jitter,
                        "amplitude_modulation_depth": amp_depth, "condition": event,
                        "event_start": span[0] if span else -1, "event_end": span[1] if span else -1,
                        "T": T, "period": 64, "n_views": len(starts),
                        "nuis_trace_ratio": trace_ratio, "input_sha256": sha_array(imgs),
                    }
                    for label, arm in METHODS.items():
                        torch.mps.synchronize()
                        tknn = time.perf_counter()
                        grid = lab.knn_grid(feat[arm], feat[arm][ref], excl, k=3, mode="cross")
                        torch.mps.synchronize()
                        knn_gpu_seconds += time.perf_counter() - tknn
                        score = lab.readout(grid, starts, T, W)
                        row0.update({
                            f"{label}|AUC_PR": float(average_precision_score(y, score)) if y.any() else np.nan,
                            f"{label}|VUS_PR": float(i94_eval.vus_pr(y, score, window=16)) if y.any() else np.nan,
                            f"{label}|event_peak_z": (
                                float((score[span[0]:span[1]].max() - np.median(score[~y.astype(bool)])) /
                                      (1.4826 * np.median(np.abs(score[~y.astype(bool)] -
                                                               np.median(score[~y.astype(bool)]))) + 1e-12))
                                if span else np.nan
                            ),
                        })
                    score_seconds += time.perf_counter() - t1
                    rows.append(row0)
                    print(f"{case_i:03d}/{n_case} seed={seed} {regime} {event} "
                          f"forwards={n_forward} enc_s={encode_seconds:.1f}", flush=True)
                    del out, tok, feat, imgs
        out_df = pd.DataFrame(rows)
        out_df.to_csv(HERE / "toy_mechanism.csv", index=False)
        delta_rows = []
        for group, cols in {
            "AUC_PR": {m: f"{m}|AUC_PR" for m in METHODS},
            "VUS_PR": {m: f"{m}|VUS_PR" for m in METHODS},
            "event_peak_z": {m: f"{m}|event_peak_z" for m in METHODS},
        }.items():
            for event in EVENTS[1:]:
                sub = out_df[out_df.condition == event]
                for method in ("NWP", "W", "PW"):
                    d = (sub[cols[method]] - sub[cols["BASE"]]).to_numpy(float)
                    d = d[np.isfinite(d)]
                    delta_rows.append({
                        "metric": group, "condition": event, "method": method,
                        "delta_vs_BASE_mean": float(d.mean()) if len(d) else np.nan,
                        "positive_cases": int((d > 1e-12).sum()),
                        "negative_cases": int((d < -1e-12).sum()),
                        "n_seed_regime_cases": int(len(d)),
                    })
        pd.DataFrame(delta_rows).to_csv(HERE / "toy_paired_summary.csv", index=False)
        design = {
            "namespace": "S4:TOY:MECH", "seed_start": SEED_START, "seed_end": SEED_START + 4,
            "n_seeds": 5, "nuisance_regimes": REGIMES, "events": list(EVENTS),
            "T": T, "period": 64, "window": W, "stride": S,
            "methods": METHODS, "encode_count": n_forward,
            "encode_gpu_seconds": encode_seconds, "score_gpu_seconds": score_seconds,
            "knn_gpu_seconds": knn_gpu_seconds,
            "encode_device": "mps", "encoder_weights_sha256":
                sha_file(lab.WEIGHTS),
            "input_images_sha256": hashlib.sha256("".join(input_hashes).encode()).hexdigest(),
            "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "runtime_utc": datetime.now(timezone.utc).isoformat(),
            "metrics_are_label_aware_toy_diagnostics": True,
        }
        (HERE / "toy_design.json").write_text(json.dumps(design, indent=2) + "\n")
    except BaseException:
        status = "failed"
        raise
    finally:
        torch.mps.synchronize()
        ledger_row = {
            "agent": "S4_MECH", "utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "S4:TOY:MECH controlled quasi-periodic anomaly mechanism; layer12 CLIP",
            "n_forward": int(n_forward), "gpu_seconds": round(encode_seconds + knn_gpu_seconds, 3),
            "device": "mps", "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "inputs_sha256": hashlib.sha256("".join(input_hashes).encode()).hexdigest(),
            "status": status,
        }
        append_ledger(ledger_row)
        print(f"ledger={ledger_row}", flush=True)


if __name__ == "__main__":
    main()
