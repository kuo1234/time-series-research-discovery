"""#94 real-data track: series registry (paper-11 492 + TSB-AD-U X) and label-free helpers.
Series VALUES only are read by the census (label files anomalies.csv are loaded only by explicit labelled functions)."""
import os, ast, json, glob, numpy as np, pandas as pd
from scipy.signal import detrend
R = os.path.expanduser("~/vlm4ts_phase_r")
RAW = {"expand": f"{R}/e_expand/data/raw", "confirm": f"{R}/e_confirm/data/raw", "vlm": f"{R}/VLM4TS/data/raw"}
WIN, STEP = 240, 60

def registry():
    """[(benchmark, series, rawdir_key)] for paper-11 (492) from p11_per_series_arm.csv NAMES ONLY, + TSB-AD-U X."""
    d = pd.read_csv(f"{R}/p11_20261109/metrics/p11_per_series_arm.csv", usecols=["benchmark", "series", "arm"])
    d = d[d.arm == "FIXED"].drop_duplicates(["benchmark", "series"])
    out = []
    for b, s in zip(d.benchmark, d.series):
        for k in ("expand", "confirm", "vlm"):
            if os.path.exists(f"{RAW[k]}/{s}.csv"):
                out.append((b, s, k)); break
        else:
            raise FileNotFoundError(s)
    for f in sorted(glob.glob(f"{RAW['expand']}/X_*.csv")):
        s = os.path.basename(f)[:-4]
        out.append(("TSBX_" + s.split("_")[2], s, "expand"))
    return out

def load_values(s, k):
    x = pd.read_csv(f"{RAW[k]}/{s}.csv", usecols=["value"])["value"].to_numpy(float)
    return x

def load_events(s, k):
    """LABELLED: events as [start,end] index pairs (offline evaluation only)."""
    df = pd.read_csv(f"{RAW[k]}/{s}.csv", usecols=["timestamp"]); ts = df["timestamp"].to_numpy()
    an = pd.read_csv(f"{RAW[k]}/anomalies.csv"); m = dict(zip(an["signal"], an["events"]))
    ev = m[s]; ev = ast.literal_eval(ev) if isinstance(ev, str) else ev
    out = []
    for a, b in ev:
        i = int(np.searchsorted(ts, a, side="left")); j = int(np.searchsorted(ts, b, side="right") - 1)
        out.append((i, max(i, j)))
    return out

def starts(T):
    return list(range(0, T - WIN + 1, STEP))
