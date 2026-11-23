"""E-CAUSE Chronos-Bolt baseline (run with the separate chronos venv). LABEL-FREE. One-step-ahead median forecast from the
previous 256 points of the continuous series (reference + test); score = squared error; cut to the scored interior.
Usage: <venv_chronos>/bin/python cf_chronos.py <OUT> <DEV|CONFIRM|SMOKE>"""
import pathlib, sys
import numpy as np, torch
from chronos import BaseChronosPipeline
OUT = pathlib.Path(sys.argv[1]).resolve(); SET = sys.argv[2]
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import cf_common as cc
CTX = 256; pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda", torch_dtype=torch.float32)
seeds = {"DEV": cc.DEV_SEEDS, "CONFIRM": cc.CONFIRM_SEEDS, "SMOKE": (8001,)}[SET]; sd = OUT / "baselines_chronos" / SET; sd.mkdir(parents=True, exist_ok=True); n = 0
for fam, seed in cc.base_ids(seeds):
    Z = np.load(OUT / "img" / SET / f"{fam}_{seed}_series.npz"); ref = Z["v_ref"]
    for c in cc.CLASSES:
        x = np.concatenate([ref, Z[f"v_{c}"]]).astype(np.float32); t0 = cc.REF_LEN + cc.INT0; t1 = cc.REF_LEN + cc.INT1
        past = np.lib.stride_tricks.sliding_window_view(x, CTX)[t0 - CTX:t1 - CTX]             # row i = x[t0+i-CTX : t0+i] -> predicts x[t0+i]
        pred = []
        for s in range(0, len(past), 1024):
            q, _ = pipe.predict_quantiles(torch.tensor(np.ascontiguousarray(past[s:s + 1024])), prediction_length=1, quantile_levels=[0.5]); pred.append(q[:, 0, 0].cpu().numpy())
        np.savez(sd / f"{fam}_{seed}_{c}.npz", CHRONOS=((x[t0:t1] - np.concatenate(pred)) ** 2).astype(np.float32)); n += 1
print("CF_CHRONOS_DONE", SET, n)
