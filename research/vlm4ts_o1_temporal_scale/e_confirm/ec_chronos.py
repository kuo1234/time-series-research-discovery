"""E-CONFIRM frozen-TSFM baseline (E_CONFIRM_PROTOCOL.md section 3): Chronos-Bolt-base one-step-ahead residual,
following the TSB-AD Chronos wrapper spec (per-series MinMax, context win=50, prediction_length=1, score = squared
error of the point forecast, first 50 positions padded with the first score). Point forecast = median (0.5 quantile).
Declared deviation: TSB-AD calls Chronos-base through AutoGluon; here chronos-forecasting==2.0.0 + amazon/chronos-bolt-base.
Usage (separate venv): python ec_chronos.py <RUN> <OUT> <group>
"""
import json, pathlib, sys, time
import numpy as np, pandas as pd, torch

HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ec_sets
from chronos import BaseChronosPipeline

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); G = sys.argv[3]
WIN, BS, MODEL = 50, 4096, "amazon/chronos-bolt-base"

def main():
    torch.manual_seed(2024)
    pipe = BaseChronosPipeline.from_pretrained(MODEL, device_map="cuda", torch_dtype=torch.float32)
    (OUT / "baselines_chronos" / G).mkdir(parents=True, exist_ok=True); t0 = time.time(); info = []
    for ds, f in ec_sets.members(RUN, G):
        x = pd.read_csv(ec_sets.data_dir(RUN, G) / f"{f}.csv")["value"].to_numpy(float)
        lo, hi = x.min(), x.max(); xs = (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
        T = len(xs); ctx = np.lib.stride_tricks.sliding_window_view(xs[:-1], WIN)  # contexts for targets WIN..T-1
        preds = []
        with torch.no_grad():
            for i in range(0, len(ctx), BS):
                q, _ = pipe.predict_quantiles(torch.tensor(ctx[i:i + BS], dtype=torch.float32), prediction_length=1, quantile_levels=[0.5])
                preds.append(q[:, 0, 0].float().cpu().numpy())
        yhat = np.concatenate(preds); err = (xs[WIN:] - yhat) ** 2
        s = np.empty(T); s[:WIN] = err[0]; s[WIN:] = err
        assert s.shape[0] == T and np.all(np.isfinite(s))
        np.savez(OUT / "baselines_chronos" / G / f"{f}.npz", CHRONOS=s); info.append({"series": f, "T": T})
        print(f, T, flush=True)
    summ = {"group": G, "model": MODEL, "win": WIN, "n": len(info), "wall_s": round(time.time() - t0, 1),
            "torch": torch.__version__, "series": info}
    (OUT / f"chronos_{G}.json").write_text(json.dumps(summ, indent=1)); print("CHRONOS", G, summ["n"], summ["wall_s"])

if __name__ == "__main__":
    main()
