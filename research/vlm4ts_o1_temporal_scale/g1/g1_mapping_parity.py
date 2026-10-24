"""G1 no-forward coordinate-parity preflight (requested by #20 Reviewer, comment 6383609886).

NO CLIP model, NO forward. Uses the upstream 0be0fc5 functions as-is:
  preprocessing/draw_image.py::draw_image (rendering geometry only, CPU matplotlib),
  models/model_utils.py::stitch_anomaly_maps / aggregate_anomaly_map,
  evaluation/evaluation_utils.py::align_anomaly_vector.

Arms: A = 240-pt window, stride 60, full 240 px width (Phase R);  B = 28-pt window, stride 7, stretched to full width;
      C = 28-pt window drawn in the left 28 px with 212 px blank (diagnostic only; upstream has no such renderer, so C is
      simulated numerically at 1 px/pt).
Tests:
  P1 render geometry: for each point k of a window, the pixel column of its rendered vertex (spike test, CLI plot params).
  P2 ramp parity: every column of every window map carries the original time index it depicts (interpolated between the
     measured vertex columns); after stitch -> align the score at index t should equal t. Error e(t) = aligned[t] - t.
  P3 impulse: a unit impulse at time t* (columns whose depicted time rounds to t*); after stitch -> align, argmax offset.
  P4 coverage: n windows, covered span, extrapolated tail (T - covered), per real series length.
  P5 C diagnostic: fraction of aligned indices whose stitched source contains blank (non-time) columns, and ramp error.
PRE-REGISTERED PASS RULE (per arm A, B; fixed before running): over EVERY real series length T of YAHOOA3,
  artificialWithAnomaly and realAdExchange: max |e(t)| over the covered span <= 1.0 point AND every impulse argmax offset
  in {-1, 0, 1} for impulses inside the covered span -> ARM_PARITY_PASS, else ARM_PARITY_FAIL.
  Tail (extrapolated) indices are reported separately and do not enter the rule. C is never PASS (diagnostic only).
Usage (venv python, any cwd): python g1_mapping_parity.py <checkout> <out_dir>
"""
import ast, importlib.util, json, os, pathlib, sys
import numpy as np
import pandas as pd

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m

PLOT = ('-', 1, '*', 0.1, 'black', (0, 1))   # CLI-effective plot params with standardization y-range
IMG, RATIO = 240, 4.0
ARMS = {"A": 240, "B": 28}

def vertex_columns(draw, w):
    """Pixel column of each point's vertex: flat 0.3 line with a single spike to 0.9 at point k."""
    base, _ = draw("x", ".", np.full(w, 0.3), np.arange(w), plot_params=PLOT, image_size=(IMG, IMG), dpi=100)
    base = base.mean(0)
    cols = []
    for k in range(w):
        s = np.full(w, 0.3); s[k] = 0.9
        img, _ = draw("x", ".", s, np.arange(w), plot_params=PLOT, image_size=(IMG, IMG), dpi=100)
        g = img.mean(0)
        top = int(IMG * (1 - 0.9)) + 4          # rows around y = 0.9
        band = g[max(0, top - 10): top + 1]       # dark pixels near the vertex
        diff = (base[max(0, top - 10): top + 1] - band).sum(0)
        cols.append(float((diff * np.arange(IMG)).sum() / diff.sum()) if diff.sum() > 0 else float("nan"))
    return np.array(cols)

def window_maps(T, w, vcols, kind, tstar=None, blank=None):
    s = int(w / RATIO); n = int((T - w) / s) + 1
    xs = np.arange(IMG)
    if blank is None:
        local_t = np.interp(xs, vcols, np.arange(w))      # depicted local time of each column
    else:                                                 # C: 1 px per point in the left w px, rest blank
        local_t = np.where(xs < w, xs.astype(float), np.nan)
    maps = np.zeros((n, 4, IMG))                          # H=4 rows is enough: columns are constant
    for i in range(n):
        t = i * s + local_t
        if kind == "ramp":
            v = t
        else:
            v = (np.abs(t - tstar) < 0.5).astype(float)
        v = np.where(np.isnan(t), blank if blank is not None else 0.0, v)
        maps[i] = v[None, :]
    return maps, s, n

def run(co, out):
    src = co / "src"; sys.path.insert(0, str(src))
    os.chdir(src)                                          # draw_image module imports relative to src
    draw = load(src / "preprocessing" / "draw_image.py", "di").draw_image
    mu = load(src / "models" / "model_utils.py", "mu")
    eu = load(src / "evaluation" / "evaluation_utils.py", "eu")
    data = co / "data" / "raw"
    meta = pd.read_csv(data / "datasets_multivariate.csv", header=None, names=["dataset", "files"])
    lengths = {}
    for _, r in meta.iterrows():
        for f in ast.literal_eval(r["files"]):
            lengths[f] = (r["dataset"].strip(), sum(1 for _ in open(data / f"{f}.csv")) - 1)
    Ts = sorted({T for _, T in lengths.values()})
    R = {"lengths_distinct": Ts, "P1": {}, "arms": {}}
    vcols = {}
    for a, w in ARMS.items():
        vcols[a] = vertex_columns(draw, w)
        ideal = np.arange(w) * (IMG - 1) / (w - 1)
        R["P1"][a] = {"w": w, "first_cols": [round(x, 2) for x in vcols[a][:5]], "last_cols": [round(x, 2) for x in vcols[a][-3:]],
                      "max_abs_dev_from_linear_px": round(float(np.nanmax(np.abs(vcols[a] - ideal))), 3),
                      "px_per_point_within_window": round(float(np.polyfit(np.arange(w), vcols[a], 1)[0]), 4),
                      "px_per_point_between_windows": round(float((IMG / RATIO) / int(w / RATIO)), 4)}
    rows = []
    for a, w in list(ARMS.items()) + [("C", 28)]:
        worst = {"ramp_max_abs_err_covered": 0.0, "impulse_bad": 0, "impulse_total": 0}
        for T in Ts:
            blank = -1.0 if a == "C" else None
            vc = vcols.get(a, None) if a != "C" else None
            maps, s, n = window_maps(T, w, vc, "ramp", blank=blank)
            st = mu.stitch_anomaly_maps(maps, RATIO, 0.25)
            al = eu.align_anomaly_vector(st, T, w, s, n)
            cov = w + (n - 1) * s
            err = al[:cov] - np.arange(cov)
            tail = al[cov:] - np.arange(cov, T) if T > cov else np.array([])
            r = {"arm": a, "T": T, "n_windows": n, "covered": cov, "tail_points": T - cov,
                 "stitched_len": len(st), "ramp_max_abs_err_covered": round(float(np.max(np.abs(err))), 4),
                 "ramp_mean_abs_err_covered": round(float(np.mean(np.abs(err))), 4),
                 "ramp_max_abs_err_first_window": round(float(np.max(np.abs(err[:w]))), 4),
                 "ramp_max_abs_err_last_window": round(float(np.max(np.abs(err[cov - w:]))), 4),
                 "tail_max_abs_err": round(float(np.max(np.abs(tail))), 4) if len(tail) else 0.0}
            if a == "C":
                # share of stitched positions that receive any blank column, mapped to time indices
                bm, _, _ = window_maps(T, w, None, "ramp", blank=np.nan)
                isblank = np.isnan(bm[:, 0, :]).astype(float)
                cnt = np.zeros(len(st)); tot = np.zeros(len(st)); step_px = int(IMG / RATIO)
                for i in range(n):
                    cnt[i * step_px: i * step_px + IMG] += isblank[i]; tot[i * step_px: i * step_px + IMG] += 1
                frac = cnt / np.maximum(tot, 1)
                src_idx = np.rint(np.linspace(0, len(st) - 1, cov)).astype(int)
                r["C_share_aligned_idx_with_any_blank_source"] = round(float((frac[src_idx] > 0).mean()), 4)
                r["C_mean_blank_fraction"] = round(float(frac[src_idx].mean()), 4)
            else:
                bad = 0; probes = sorted(set([0, 1, w // 2, cov // 2, cov - 2, cov - 1] + list(range(0, cov, max(1, cov // 50)))))
                for t0 in probes:
                    m2, _, _ = window_maps(T, w, vcols[a], "imp", tstar=t0)
                    al2 = eu.align_anomaly_vector(mu.stitch_anomaly_maps(m2, RATIO, 0.25), T, w, s, n)
                    off = int(np.argmax(al2[:cov])) - t0
                    bad += abs(off) > 1
                    worst.setdefault("impulse_offsets", []).append(off)
                r["impulse_probes"] = len(probes); r["impulse_bad"] = bad
                worst["impulse_bad"] += bad; worst["impulse_total"] += len(probes)
            worst["ramp_max_abs_err_covered"] = max(worst["ramp_max_abs_err_covered"], r["ramp_max_abs_err_covered"])
            rows.append(r)
        if a == "C":
            worst["verdict"] = "DIAGNOSTIC_ONLY"
        else:
            offs = worst.pop("impulse_offsets", [])
            worst["impulse_offset_hist"] = {str(k): int(v) for k, v in zip(*np.unique(offs, return_counts=True))}
            worst["verdict"] = "ARM_PARITY_PASS" if worst["ramp_max_abs_err_covered"] <= 1.0 and worst["impulse_bad"] == 0 else "ARM_PARITY_FAIL"
        R["arms"][a] = worst
    pd.DataFrame(rows).to_csv(out / "g1_mapping_parity.csv", index=False)
    (out / "g1_mapping_parity.json").write_text(json.dumps(R, indent=2))
    print(json.dumps(R, indent=1))

if __name__ == "__main__":
    co, out = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True); run(co, out)
