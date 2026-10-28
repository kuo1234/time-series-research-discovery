"""E-EXPAND frozen-TSFM baselines (E_EXPAND_PROTOCOL.md section 3), one-step-ahead residual (TSB-AD wrapper spec:
per-series MinMax, rolling context, prediction_length 1, squared error of the point forecast, first `ctx` positions
padded with the first score).
  CHRONOS = amazon/chronos-bolt-base, context 50, median forecast (chronos-forecasting 2.0.0; venv_chronos)
  TIMESFM = google/timesfm-2.5-200m-pytorch, context 96, point forecast (timesfm 3.0.2; venv_timesfm)
Declared deviations: TSB-AD uses Chronos-base via AutoGluon and TimesFM 1.0-200m. Wall cap per model and group:
EX_TSFM_CAP_S (default 10800 s); series not reached are listed as NOT_RUN and the model is excluded from Q1 for that group.
Usage: python ex_tsfm.py <RUN> <OUT> <group> <CHRONOS|TIMESFM>
"""
import json, os, pathlib, sys, time
import numpy as np, pandas as pd, torch

HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ex_sets

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); G = sys.argv[3]; M = sys.argv[4]
CAP = float(os.environ.get("EX_TSFM_CAP_S", "10800")); BS = 4096

def load():
    if M == "CHRONOS":
        from chronos import BaseChronosPipeline
        pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map="cuda", torch_dtype=torch.float32)
        def pred(ctx):
            q, _ = pipe.predict_quantiles(torch.tensor(ctx, dtype=torch.float32), prediction_length=1, quantile_levels=[0.5])
            return q[:, 0, 0].float().cpu().numpy()
        return 50, pred
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(max_context=96, max_horizon=128, normalize_inputs=True, per_core_batch_size=BS,
                                         use_continuous_quantile_head=False, force_flip_invariance=True,
                                         infer_is_positive=False, fix_quantile_crossing=False))
    def pred(ctx):
        pf, _ = model.forecast(horizon=1, inputs=[c for c in ctx])
        return np.asarray(pf)[:, 0].astype(float)
    return 96, pred

def main():
    torch.manual_seed(2024); ctxlen, pred = load()
    d = OUT / f"baselines_{M.lower()}" / G; d.mkdir(parents=True, exist_ok=True); t0 = time.time(); info, not_run = [], []
    for ds, f in ex_sets.members(RUN, G):
        if time.time() - t0 > CAP:
            not_run.append(f); continue
        x = pd.read_csv(ex_sets.data_dir(RUN, G) / f"{f}.csv")["value"].to_numpy(float)
        lo, hi = x.min(), x.max(); xs = (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
        T = len(xs); ctx = np.lib.stride_tricks.sliding_window_view(xs[:-1], ctxlen); yh = []
        with torch.no_grad():
            for i in range(0, len(ctx), BS):
                yh.append(pred(np.ascontiguousarray(ctx[i:i + BS])))
        err = (xs[ctxlen:] - np.concatenate(yh)) ** 2; s = np.empty(T); s[:ctxlen] = err[0]; s[ctxlen:] = err
        assert s.shape[0] == T and np.all(np.isfinite(s)), f
        np.savez(d / f"{f}.npz", **{M: s}); info.append({"series": f, "T": T}); print(M, f, T, round(time.time() - t0, 1), flush=True)
    summ = {"group": G, "model": M, "context": ctxlen, "n_done": len(info), "not_run": not_run, "wall_s": round(time.time() - t0, 1),
            "cap_s": CAP, "torch": torch.__version__}
    (OUT / f"tsfm_{M}_{G}.json").write_text(json.dumps(summ, indent=1)); print("TSFM", M, G, len(info), len(not_run), summ["wall_s"])

if __name__ == "__main__":
    main()
