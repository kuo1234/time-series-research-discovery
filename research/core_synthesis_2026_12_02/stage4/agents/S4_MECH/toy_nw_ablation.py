#!/usr/bin/env python3
"""Targeted actual-CLIP ablation for the single-point-spike NWP failure."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGE4 = HERE.parents[1]
sys.path.insert(0, str(HERE))
from toy_nwp import (  # noqa: E402
    EVENTS, REGIMES, SEED_START, T, W, S, append_ledger, inject, series_for,
    sha_array, sha_file,
)
import lab  # noqa: E402
from e6_view_nuisance import variants  # noqa: E402
from e1_scale_align import sub_refs  # noqa: E402


def main():
    import torch
    import i94_eval
    from sklearn.metrics import average_precision_score

    rows, input_hashes = [], []
    count = 0
    encode_seconds = knn_gpu_seconds = 0.0
    status = "ok"
    encoder = lab.enc()
    try:
        for seed_offset in range(5):
            seed = SEED_START + seed_offset
            for regime, (phase_jitter, amp_depth) in REGIMES.items():
                clean, angle, rng = series_for(seed, phase_jitter, amp_depth)
                x, span = inject(clean, angle, rng, "single_spike")
                y = np.zeros(T, dtype=np.int8)
                y[span[0]:span[1]] = 1
                z = lab.own(x)
                starts = lab.starts_of(T, W, S)
                imgs = np.stack([lab.draw(z[s:s + W]) for s in starts]).astype(np.uint8)
                image_sha = sha_array(imgs)
                input_hashes.append(image_sha)
                count += len(imgs)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    out = encoder.tokens(imgs, layers=(12,))
                torch.mps.synchronize()
                encode_seconds += time.perf_counter() - t0
                tok = out[12].detach().float().cpu().numpy().reshape(len(imgs), 225, -1)
                feat, trace_ratio = variants(tok, starts)
                ref = sub_refs(len(starts), 400)
                excl = lab.overlap_excl(starts, W)[:, ref]
                row = {
                    "seed": seed, "regime": regime, "condition": "single_spike",
                    "phase_jitter_sd": phase_jitter, "amplitude_modulation_depth": amp_depth,
                    "event_start": span[0], "event_end": span[1], "nuis_trace_ratio": trace_ratio,
                    "input_sha256": image_sha,
                }
                for method, arm in (("BASE", "X12"), ("PW", "PW12"), ("NW", "NW12"), ("NWP", "NWP12")):
                    torch.mps.synchronize()
                    t1 = time.perf_counter()
                    grid = lab.knn_grid(feat[arm], feat[arm][ref], excl, k=3, mode="cross")
                    torch.mps.synchronize()
                    knn_gpu_seconds += time.perf_counter() - t1
                    score = lab.readout(grid, starts, T, W)
                    row[f"{method}|AUC_PR"] = float(average_precision_score(y, score))
                    row[f"{method}|VUS_PR"] = float(i94_eval.vus_pr(y, score, window=16))
                rows.append(row)
                print(f"{len(rows)}/20 seed={seed} regime={regime} "
                      f"forwards={count} enc_s={encode_seconds:.1f}", flush=True)
                del out, tok, feat, imgs
        df = pd.DataFrame(rows)
        df.to_csv(HERE / "toy_nw_ablation.csv", index=False)
        summary = []
        for metric in ("AUC_PR", "VUS_PR"):
            for method in ("PW", "NW", "NWP"):
                d = df[f"{method}|{metric}"] - df[f"BASE|{metric}"]
                summary.append({
                    "metric": metric, "method": method, "delta_vs_BASE_mean": float(d.mean()),
                    "positive_cases": int((d > 1e-12).sum()), "negative_cases": int((d < -1e-12).sum()),
                    "n_seed_regime_cases": len(d),
                })
        pd.DataFrame(summary).to_csv(HERE / "toy_nw_ablation_summary.csv", index=False)
        metadata = {
            "namespace": "S4:TOY:MECH", "purpose": "single_spike ablation NW vs NWP",
            "seed_start": SEED_START, "seed_end": SEED_START + 4, "n_cases": len(rows),
            "nuisance_regimes": REGIMES, "encode_count": count,
            "encode_gpu_seconds": encode_seconds, "knn_gpu_seconds": knn_gpu_seconds,
            "device": "mps", "code_sha256": sha_file(Path(__file__)),
            "input_images_sha256": hashlib.sha256("".join(input_hashes).encode()).hexdigest(),
            "encoder_weights_sha256": sha_file(lab.WEIGHTS),
            "runtime_utc": datetime.now(timezone.utc).isoformat(),
        }
        (HERE / "toy_nw_ablation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    except BaseException:
        status = "failed"
        raise
    finally:
        torch.mps.synchronize()
        row = {
            "agent": "S4_MECH", "utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "S4:TOY:MECH targeted single-spike NW/NWP ablation, layer12 CLIP",
            "n_forward": int(count), "gpu_seconds": round(encode_seconds + knn_gpu_seconds, 3),
            "device": "mps", "code_sha256": sha_file(Path(__file__)),
            "inputs_sha256": hashlib.sha256("".join(input_hashes).encode()).hexdigest(),
            "status": status,
        }
        append_ledger(row)
        print(f"ledger={row}", flush=True)


if __name__ == "__main__":
    main()
