"""Issue #38 — what Stage 2 actually receives, for 4 pre-fixed cases (read-only, CPU, 0 encodes, 0 VLM).
(1) Re-renders the Stage 2 image `<file>_timeseries_raw.png` with the UNCHANGED upstream 0be0fc5
    `plot_time_series_with_anomalies` (source extracted from src/evaluation/visualization.py, raw CSV values,
    detection_intervals=None, dpi=100, max 1200x685 -> 1200x342 panel), and records the axes width in pixels,
    i.e. pixels per time step, plus the candidate text line that VLM_inference.py would append to the prompt.
(2) Draws a diagnostic panel: series + GT + ORIG/FIXED causal candidates at alpha=0.01 (diagnosis only).
Cases are fixed in advance (not chosen from scores/labels): A3Benchmark-TS2, A3Benchmark-TS4 (first two G1 pilot IDs),
art_daily_flatmiddle, exchange-2_cpc_results (the existing NAB determinism spot-check IDs).
Usage: python i38_stage2_view.py <RUN> <CANDIDATES_JSON> <OUT>
"""
import ast, json, pathlib, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RUN = pathlib.Path(sys.argv[1]); CJ = json.load(open(sys.argv[2])); OUT = pathlib.Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
CASES = [("A3", "YAHOOA3", "A3Benchmark-TS2"), ("A3", "YAHOOA3", "A3Benchmark-TS4"),
         ("NABDEV", "artificialWithAnomaly", "art_daily_flatmiddle"), ("NABDEV", "realAdExchange", "exchange-2_cpc_results")]
src = (RUN / "VLM4TS" / "src" / "evaluation" / "visualization.py").read_text()
fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "plot_time_series_with_anomalies"][0]
ns = {"np": np, "plt": plt, "pd": pd, "os": __import__("os")}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "visualization.py", "exec"), ns)
captured = {}
_orig_save = plt.savefig
def _cap(path, *a, **k):
    fig = plt.gcf(); ax = fig.axes[0]; bb = ax.get_window_extent()
    captured[str(path)] = {"axes_width_px": float(bb.width), "axes_height_px": float(bb.height), "xlim": list(map(float, ax.get_xlim())),
                           "fig_px": [float(v) for v in fig.get_size_inches() * fig.dpi]}
    return _orig_save(path, *a, **k)
ns["plt"].savefig = _cap
data = RUN / "VLM4TS" / "data" / "raw"
an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
info = {}
for S, ds, f in CASES:
    df = pd.read_csv(data / f"{f}.csv"); y = df["value"].to_numpy(float); tp = df["timestamp"].tolist(); T = len(y)
    base = OUT / f
    ns["plot_time_series_with_anomalies"](tp, y, aligned_anomaly_vector=None, anomaly_intervals=an.get(f), detection_intervals=None,
                                          file_name=f, base_filename=str(base), show_labels=True, plot_indices=True,
                                          save_ts_with_window=False, dpi=100, max_width_px=1200, max_height_px=685)
    key = f"{base}_timeseries_raw.png"; g = captured.get(key, {})
    iv = [(int(np.searchsorted(tp, s, side="left")), int(np.searchsorted(tp, e, side="right") - 1)) for s, e in an[f]]
    c0 = CJ[f"{S}/{f}"]["ORIG|causal|0.01"]; c1 = CJ[f"{S}/{f}"]["FIXED|causal|0.01"]
    ppx = g.get("axes_width_px", np.nan) / max(1.0, g["xlim"][1] - g["xlim"][0]) if g else np.nan
    info[f] = {"T": T, "stage2_image": g, "px_per_step": ppx, "event_lengths": [b - a + 1 for a, b in iv],
               "event_width_px": [(b - a + 1) * ppx for a, b in iv],
               "prompt_line_ORIG": f"Vision-based model detected intervals (alpha=0.01): {[list(x) for x in c0]}",
               "prompt_line_FIXED": f"Vision-based model detected intervals (alpha=0.01): {[list(x) for x in c1]}",
               "prompt_chars_ORIG": len(str([list(x) for x in c0])), "prompt_chars_FIXED": len(str([list(x) for x in c1]))}
    plt.close("all")
    fig, ax = _f = plt.subplots(figsize=(12, 3.4))
    ax.plot(np.arange(T), y, color="0.3", lw=0.7)
    for a, b in iv: ax.axvspan(a - 0.5, b + 0.5, color="red", alpha=0.35, lw=0)
    lo, hi = np.nanmin(y), np.nanmax(y); r = hi - lo or 1.0
    for k, (lab, cc, col) in enumerate([("ORIG+causal", c0, "tab:blue"), ("FIXED+causal", c1, "tab:orange")]):
        yy = hi + r * (0.06 + 0.07 * k)
        for a, b in cc: ax.plot([a, b + 0.01], [yy, yy], color=col, lw=4, solid_capstyle="butt")
        ax.text(T * 1.002, yy, lab, color=col, va="center", fontsize=8)
    ax.set_title(f"{f}: GT (red), Stage 1 candidates at alpha=0.01 (diagnostic only)", fontsize=9)
    ax.set_xlim(0, T * 1.09); fig.tight_layout(); _orig_save(OUT / f"case_{f}.png", dpi=110); plt.close(fig)
(OUT / "stage2_view.json").write_text(json.dumps(info, indent=1)); print(json.dumps({k: {"px_per_step": v["px_per_step"], "img": v["stage2_image"]} for k, v in info.items()}, indent=1))
