#!/usr/bin/env python3
"""Stage 3 frozen CONF3 evaluation: methods, controls, outer-LOBO, preregistered H1-H5 criteria.
Usage:  python3 run_conf3_eval.py semi|ucr  (reads stage3/cache/conf3_semi.npz or conf3_ucr.npz)
Writes stage3/results/conf3_<split>/{conditions.csv.gz, summary.csv, paired.csv, criteria.csv, matched_fp.csv.gz}."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s3_eval as E  # noqa: E402
import s3_method as SM  # noqa: E402

E.ANY_EVENT_METRICS = True
OUT = HERE.parent / "results"


class SharpOnly(E.Method):
    """numeric-only control: same sharp channels and calibration as OAEF, calibrated max, no ViT context."""
    def __init__(self, name="SHARP_ONLY_NL"):
        self.name = name

    def fit(self, normal):
        return {k: SM.TailCal([SM.SHARP[k](x) for x in normal]) for k in ("num", "lvl")}

    def score(self, it, st):
        return np.max([st[k](SM.SHARP[k](it)) for k in ("num", "lvl")], 0)


def zfuse3(it):
    return (E.robust_z(it["lmp"]) + E.robust_z(it["num"]) + E.robust_z(SM.ch_lvl(it))) / 3.0


def methods():
    M = {k: E.BASELINES[k] for k in ("BASE_LMP", "BASE_P", "NUM_knn1_m4", "ZFUSE_NUM")}
    M["PRESERVE_VIEWEX_DET_TRIM_NUM"] = E.Stage2Candidate("PRESERVE_VIEWEX_DET_TRIM_NUM")
    M["SHARP_ONLY_NL"] = SharpOnly()
    M["ZFUSE3"] = E.Fn("ZFUSE3", zfuse3)
    M["OAEF"] = SM.OAEF("OAEF", attribution="stitch", fusion="omni")
    M["OAEF_GT"] = SM.OAEF("OAEF_GT", attribution="gt", fusion="omni")
    M["OAEF_GT_DENSE"] = SM.OAEF("OAEF_GT_DENSE", attribution="gt", fusion="dense")
    M["GT_READOUT"] = SM.OAEF("GT_READOUT", attribution="gt", sharp=(), explain=False, fusion="ctx")
    return M


def crit(pd_, metric, cond, label):
    r = pd_[pd_.metric == metric]
    if r.empty:
        return {"criterion": label, "pass": False, "note": "metric missing"}
    r = r.iloc[0]
    ok = bool(cond(r))
    return {"criterion": label, "pass": ok, "delta": r.delta, "lo": r.lo, "hi": r.hi, "pos": r.pos, "neg": r.neg}


def semi_criteria(df):
    rows = []
    P = lambda a, b, g: E.paired(df, a, b, g)
    ws = P("OAEF", "BASE_LMP", "WS")
    s = P("OAEF", "BASE_LMP", "S")
    rows += [crit(ws, "weak_local_ap", lambda r: r.delta > 0 and r.lo > 0, "H1.1 WS weak AP > BASE"),
             crit(ws, "vus_pr", lambda r: r.delta > 0 and r.lo > 0, "H1.2 WS VUS > BASE"),
             crit(ws, "far_point_1pct", lambda r: r.delta < 0 and r.hi < 0, "H1.3 WS FAR < BASE"),
             crit(ws, "strong_coverage_1pct", lambda r: r.delta >= -0.03 and r.lo >= -0.08, "H1.4a WS coverage NI"),
             crit(s, "strong_coverage_1pct", lambda r: r.delta >= -0.03 and r.lo >= -0.08, "H1.4b S coverage NI"),
             crit(ws, "shift128_inner64_coverage_1pct", lambda r: r.delta >= -0.05 and r.lo >= -0.12, "H1.5a WS inner64 NI"),
             crit(s, "shift128_inner64_coverage_1pct", lambda r: r.delta >= -0.05 and r.lo >= -0.12, "H1.5b S inner64 NI"),
             crit(ws, "fa_ep_per_1k_1pct", lambda r: r.delta <= 0.80, "H1.6 WS episodes delta <= +0.80")]
    pb = E.per_base(df, ("N0", "N1", "BEN_LVL", "BEN_AMP"))
    far = pb.groupby("method").far_point_1pct.mean()
    rows.append({"criterion": "H1.7 normal/benign FAR <= BASE + .01", "pass": bool(far["OAEF"] <= far["BASE_LMP"] + 0.01),
                 "delta": far["OAEF"] - far["BASE_LMP"]})
    v = P("OAEF", "PRESERVE_VIEWEX_DET_TRIM_NUM", "WS")
    rows += [crit(v, "strong_coverage_1pct", lambda r: r.delta > 0 and r.lo > 0, "H2.1 coverage > VIEWEX"),
             crit(v, "shift128_inner64_coverage_1pct", lambda r: r.delta > 0 and r.lo > 0, "H2.2 inner64 > VIEWEX"),
             crit(v, "weak_local_ap", lambda r: r.delta >= -0.05, "H2.3 weak AP NI vs VIEWEX"),
             crit(v, "fa_ep_per_1k_1pct", lambda r: r.delta < 0, "H2.4 episodes < VIEWEX")]
    sh = P("OAEF", "SHARP_ONLY_NL", "WS")
    rows += [crit(sh, "fa_ep_per_1k_1pct", lambda r: r.delta < 0 and r.hi < 0, "H3.1 episodes < SHARP_ONLY"),
             crit(sh, "vus_pr", lambda r: r.delta >= -0.03, "H3.2 VUS NI vs SHARP_ONLY")]
    ctx = df[df.group.isin(["SCOPE|CTXPHASE96", "SCOPE|CTXFLAT64"])].copy()
    if not ctx.empty:
        ctx["group"] = "CTX"
        c = E.paired(ctx, "OAEF", "SHARP_ONLY_NL", "CTX")
        rows.append(crit(c, "weak_local_ap", lambda r: r.delta > 0, "H3.3 contextual weak AP > SHARP_ONLY (descriptive)"))
    g = P("GT_READOUT", "BASE_LMP", "WS")
    rows += [crit(g, "far_point_1pct", lambda r: r.delta < 0 and r.hi < 0, "H4.1 GT FAR < BASE"),
             crit(g, "weak_local_ap", lambda r: r.delta > 0, "H4.2 GT weak AP > BASE"),
             crit(g, "strong_coverage_1pct", lambda r: r.delta >= -0.08, "H4.3 GT coverage NI"),
             crit(g, "fa_ep_per_1k_1pct", lambda r: r.delta <= 0.2, "H4.4 GT episodes delta <= .2")]
    return pd.DataFrame(rows)


def ucr_criteria(df):
    # POST-FREEZE BUG FIX (deviation D1, see stage3/CONF3_DEVIATIONS.md): s3_eval.per_base only aggregates
    # s3_eval.METRICS, which did not include the class-agnostic UCR metrics, so every UCR paired comparison was
    # empty and the run crashed before producing any number.  Adding them to the aggregation list changes no
    # method, threshold, criterion or SEMI result.
    E.METRICS = tuple(E.METRICS) + ("vus_pr_any", "event_recall_any", "local_ap_any", "coverage_any")
    df = df.copy()
    df.loc[df.condition == "UCR", "group"] = "UCR"
    rows = []
    u = E.paired(df, "OAEF", "BASE_LMP", "UCR", metrics=("vus_pr_any", "event_recall_any", "local_ap_any",
                                                          "far_point_1pct", "fa_ep_per_1k_1pct"))
    rows.append(crit(u, "vus_pr_any", lambda r: r.delta > 0 and r.lo > 0, "H5.1 UCR VUS > BASE"))
    rows.append(crit(u, "event_recall_any", lambda r: r.delta > 0, "H5.2 UCR event recall > BASE (secondary)"))
    rows.append(crit(u, "local_ap_any", lambda r: r.delta > 0, "H5.3 UCR local AP > BASE (secondary)"))
    s = E.paired(df, "OAEF", "SHARP_ONLY_NL", "UCR", metrics=("vus_pr_any", "event_recall_any", "local_ap_any"))
    rows.append(crit(s, "vus_pr_any", lambda r: True, "H5.4 UCR VUS vs SHARP_ONLY (descriptive)"))
    return pd.DataFrame(rows), pd.concat([u, s])


def main(split, smoke_cache=None):
    cache = smoke_cache or f"conf3_{split}"
    items, labels = E.load_cache(cache)
    M = methods()
    out = OUT / (f"smoke_{cache}" if smoke_cache else f"conf3_{split}")
    out.mkdir(parents=True, exist_ok=True)
    df, taus, kept = E.outer_lobo(items, labels, M, keep_scores=True)
    df.to_csv(out / "conditions.csv.gz", index=False)
    taus.to_csv(out / "thresholds.csv", index=False)
    if split == "semi":
        s = E.summary(df, methods=list(M))
        s.to_csv(out / "summary.csv", index=False)
        pairs = []
        for a in ("OAEF", "OAEF_GT", "OAEF_GT_DENSE", "GT_READOUT"):
            for b in ("BASE_LMP", "ZFUSE_NUM", "PRESERVE_VIEWEX_DET_TRIM_NUM", "SHARP_ONLY_NL", "ZFUSE3"):
                for g in ("WS", "S", "W"):
                    pairs.append(E.paired(df, a, b, g))
        pd.concat(pairs).to_csv(out / "paired.csv", index=False)
        c = semi_criteria(df)
        mf = [E.matched_fp(kept, labels, list(M), lambda cc: cc.startswith(("S|", "WS|")), t, "point").assign(target=f"point={t}")
              for t in (0.005, 0.01, 0.02)]
        pd.concat(mf).to_csv(out / "matched_fp.csv.gz", index=False)
    else:
        c, pr = ucr_criteria(df)
        pr.to_csv(out / "paired.csv", index=False)
    c.to_csv(out / "criteria.csv", index=False)
    print(c.to_string(index=False))
    man = {"split": split, "methods": {n: (m.config() if hasattr(m, "config") else n) for n, m in M.items()},
           "s3_method_sha256": hashlib.sha256((HERE / "s3_method.py").read_bytes()).hexdigest(),
           "s3_eval_sha256": hashlib.sha256((HERE / "s3_eval.py").read_bytes()).hexdigest(),
           "cache_sha256": hashlib.sha256((E.CACHE / f"{cache}.npz").read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
