"""Coverage follow-up tables. Run with cwd = S12_PROBES (kuo copy) after run_kuo.sh.

Inputs: design.json, lab/gpu/{i}.npz (original S=60 run), coverage/gpu_{SP,S60}/{i}.npz.
Outputs: coverage/{copies.csv, common.csv, coverage.json}.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cov import layout  # noqa: E402

SEED = 202712161500
OUT = Path(__file__).resolve().parent
ARMS = ["V0-PER", "V0-PREF", "V0-OFF"]
KINDS = "SPIKE LEVEL NOISE PER×2 PER×0.5 SHAPE SCALE DRIFT".split()
FPRS = {"f0.1%": .001, "f1%": .01}


def old_ids(n, w, d):
    """Original views.shifted (stride 60, middle stops at a+h)."""
    starts = np.arange(0, n-w+1, 60)
    a, m, h = d["a"], d["length"], d["target"]
    left = np.flatnonzero(starts+w <= a)
    right = np.flatnonzero(starts >= a+m)
    middle = np.arange(60*len(left), min(a+h, n+h-m-w+1), 60)
    return np.r_[starts[left], middle, starts[right]+h-m]


def width(arm, d):
    return d["p"] if arm == "V0-PER" else 240


def config(name, d):
    """(stride, window starts, score file) of one arm-config, or None if not run."""
    if name == "L60":
        return 60, lambda w: old_ids(d["n"], w, d), Path(f"lab/gpu/{d['i']}.npz")
    if d["p"] >= 60:
        return None
    s = min(60, d["p"]) if name == "SP" else 60
    return s, lambda w: layout(d["n"], w, s, d)[1], OUT/f"gpu_{name}/{d['i']}.npz"


def regions(d, length):
    c, a, b = d["c"], d["a"], d["a"]+d["target"]
    normal = np.zeros(length, bool)
    normal[c:] = True
    normal[a:b] = False
    return slice(c//2, c), slice(a, b), normal


def own(s, d):
    """Exactly results.measure: prefix-second-half 99.9% threshold, finite points only."""
    cal, event, normal = regions(d, len(s))
    cal, ev, nor = s[cal], s[event], s[normal]
    cal, ev, nor = cal[np.isfinite(cal)], ev[np.isfinite(ev)], nor[np.isfinite(nor)]
    out = dict(cal_n=len(cal), scored_n=len(ev), normal_n=len(nor), cal_ok=int(len(cal) > 0 and len(nor) > 0))
    if out["cal_ok"]:
        thr = np.quantile(cal, .999)
        out.update(fpr=(nor > thr).mean(), detected=int(len(ev) > 0 and ev.max() > thr))
    return out


def common(scores, d):
    """Same points for every arm: finite in all of them."""
    ok = np.logical_and.reduce([np.isfinite(s) for s in scores])
    cal, event, normal = regions(d, len(ok))
    cm, em, nm = ok[cal], ok[event], ok[normal]
    if not (cm.any() and em.any() and nm.any()):
        return None
    rows = []
    normal_times = np.flatnonzero(ok & normal)
    for s in scores:
        c, e, n = s[cal][cm], s[event][em], s[normal][nm]
        thr = np.quantile(c, .999)
        r = dict(cal_n=len(c), event_n=len(e), normal_n=len(n), det_pre=int(e.max() > thr),
                 fpr_pre=(n > thr).mean(), auc=(n < e.max()).mean()+.5*(n == e.max()).mean())
        # Stable ranking: higher score first, earlier sample first on ties.
        # The best event point is preceded only by normal points.
        t = event.start + np.flatnonzero(em)[np.argmax(e)]
        ahead = int(((n > s[t]) | ((n == s[t]) & (normal_times < t))).sum())
        budget = (len(e)+len(n)+999)//1000
        r.update(ahead=ahead, alerts=budget, top1=int(ahead == 0), topk=int(ahead < budget))
        for k, f in FPRS.items():
            # ROC at exactly f: interpolate adjacent integer false-positive budgets.
            r["det_"+k] = float(np.clip(1 + f*len(n) - ahead, 0, 1))
        rows.append(r)
    return rows


def stat(values, groups):
    d = pd.DataFrame(dict(v=values, g=groups)).dropna()
    g = d.groupby("g").v.mean().to_numpy()
    out = dict(n=len(d), groups=len(g))
    if len(g):
        draws = np.random.default_rng(SEED).choice(g, (10000, len(g))).mean(1)
        out.update(mean=float(g.mean()), ci=np.quantile(draws, [.025, .975]).tolist())
    return out


# Comparisons: name -> per series list of (config, arm); "M" = matched stride (SP if P0<60, else L60).
COMPARE = {
    "same_stride": [("M", a) for a in ARMS],
    "original_60": [("L60", a) for a in ARMS],
    "per_short_vs_w240_at_60": [("SP", "V0-PER"), ("L60", "V0-PREF"), ("L60", "V0-OFF")],
}


def main():
    design = [dict(d, i=i) for i, d in enumerate(json.loads(Path("design.json").read_text()))
              if d["a"] is not None]
    copies, paired, repro, cache = [], [], [], {}

    def scores(name, d):
        if name == "M":
            name = "SP" if d["p"] < 60 else "L60"
        cfg = config(name, d)
        if cfg is None:
            return None
        key = cfg[2]
        if key not in cache:
            with np.load(key) as f:
                cache[key] = {k: f[k] for k in f.files}
        return name, cfg, cache[key]

    for d in design:
        cache.clear()
        base = dict(i=d["i"], id=d["id"], group_id=d["group_id"], p=d["p"], kind=d["kind"],
                    short=int(d["p"] < 60), shift=int(d["target"] != d["length"]))
        for name in ("L60", "SP", "S60"):
            got = scores(name, d)
            if got is None:
                continue
            _, (s, starts, _), f = got
            for arm in ARMS:
                w = width(arm, d)
                ids = starts(w)
                end = d["n"]+d["target"]-d["length"]
                mark = np.zeros(end, bool)
                for t in ids:
                    mark[t:t+w] = True
                ev = mark[d["a"]:d["a"]+d["target"]]
                sc = f[arm]
                assert len(sc) == end and not np.isfinite(sc[~mark]).any()
                copies.append(dict(base, config=name, arm=arm, stride=s, w=w,
                                   windows=len(ids), actual_per_k=1000*len(ids)/end,
                                   monitor_per_k=1000*(ids+w>d["c"]).sum()/(end-d["c"]),
                                   enc_per_k=1000/s, geo=ev.mean(), geo_any=int(ev.any()),
                                   scored=np.isfinite(sc[d["a"]:d["a"]+d["target"]]).mean(),
                                   **own(sc, d)))
        for comp, members in COMPARE.items():
            got = [scores(c, d) for c, _ in members]
            if any(g is None for g in got):
                continue
            res = common([g[2][a] for g, (_, a) in zip(got, members)], d)
            for (c, a), g, r in zip(members, got, res or [None]*len(members)):
                paired.append(dict(base, comparison=comp, config=g[0], arm=a, stride=g[1][0],
                                   eligible=int(res is not None), **(r or {})))
        if d["p"] < 60 and d["target"] == d["length"]:
            a_, b_ = scores("L60", d)[2], scores("S60", d)[2]
            for arm in ARMS:
                x, y = a_[arm], b_[arm]
                both = np.isfinite(x) & np.isfinite(y)
                repro.append(dict(base, arm=arm, same_nan=int(np.array_equal(np.isfinite(x), np.isfinite(y))),
                                  max_abs=float(np.abs(x[both]-y[both]).max()) if both.any() else np.nan,
                                  scale=float(np.abs(x[both]).max()) if both.any() else np.nan))
    copies, paired, repro = map(pd.DataFrame, (copies, paired, repro))
    # The L60 rows must reproduce the published P4.csv exactly.
    pub = pd.read_csv("../P4.csv" if Path("../P4.csv").exists() else "P4.csv")
    pub = pub[pub.expert.isin(ARMS)].rename(columns={"expert": "arm"})
    lab = copies[copies.config == "L60"].merge(pub, on=["id", "kind", "arm"], suffixes=("", "_pub"))
    assert len(lab) == 204*8*3
    for k in ("detected", "fpr", "cal_n", "normal_n"):
        a, b = lab[k].to_numpy(float), lab[k+"_pub"].to_numpy(float)
        assert np.allclose(a, b, equal_nan=True, rtol=0, atol=1e-12), k
    copies.to_csv(OUT/"copies.csv", index=False)
    paired.to_csv(OUT/"common.csv", index=False)
    repro.to_csv(OUT/"repro.csv", index=False)
    print(len(copies), len(paired), len(repro))

    subsets = {"all": lambda f: f, "P0<60": lambda f: f[f.short == 1], "P0>=60": lambda f: f[f.short == 0]}
    res = dict(coverage={}, paired={}, repro={})
    matched = copies[(copies.config=="SP") | ((copies.config=="L60") & (copies.short==0))]
    assert len(matched) == 204*8*3
    copies = pd.concat([copies,matched.assign(config="matched")], ignore_index=True)
    # Geometric coverage, scored coverage, calibration success (each config on its own windows).
    for (name, arm, kind), f in copies.groupby(["config", "arm", "kind"]):
        for sub, pick in subsets.items():
            g = pick(f)
            if len(g):
                res["coverage"].setdefault(sub, {}).setdefault(name, {}).setdefault(arm, {})[kind] = dict(
                    copies=len(g), uncovered=int((g.geo_any == 0).sum()),
                    no_score=int((g.scored == 0).sum()), cal_fail=int((g.cal_ok == 0).sum()),
                    geo=stat(g.geo, g.group_id), scored=stat(g.scored, g.group_id),
                    cal_ok=stat(g.cal_ok, g.group_id), detected=stat(g.detected, g.group_id),
                    fpr=stat(g.fpr, g.group_id), enc_per_k=stat(g.enc_per_k, g.group_id),
                    actual_per_k=stat(g.actual_per_k,g.group_id),
                    monitor_per_k=stat(g.monitor_per_k,g.group_id))
    # Common-coverage paired results.
    metrics = ["det_pre", "fpr_pre", "auc", "top1", "topk"]+["det_"+k for k in FPRS]
    for comp, f in paired.groupby("comparison"):
        for sub, pick in subsets.items():
            g = pick(f)
            e = g[g.eligible == 1]
            if not len(g):
                continue
            out = res["paired"].setdefault(comp, {}).setdefault(sub, {})
            for kind in KINDS:
                k = e[e.kind == kind]
                wide = {a: k[k.arm == a].set_index("i") for a in ARMS}
                cell = dict(copies=int((g.kind == kind).sum()//3), eligible=len(wide["V0-PER"]),
                            stride=stat(k[k.arm == "V0-PER"].stride, k[k.arm == "V0-PER"].group_id))
                for a in ARMS:
                    cell[a] = {m: stat(wide[a][m], wide[a].group_id) for m in metrics}
                for a, b in [("V0-PER", "V0-PREF"), ("V0-PER", "V0-OFF"), ("V0-PREF", "V0-OFF")]:
                    cell[a+" − "+b] = {m: stat(wide[a][m]-wide[b][m], wide[a].group_id) for m in metrics}
                out[kind] = cell
    res["repro"] = dict(series=int(repro.id.nunique()), copies=len(repro),
                        same_nan=float(repro.same_nan.mean()),
                        max_abs=float(repro.max_abs.max()), median_scale=float(repro.scale.median()))
    own_det = copies.merge(copies[copies.config == "L60"][["i", "arm", "detected"]],
                           on=["i", "arm"], suffixes=("", "_lab"))
    s60 = own_det[(own_det.config == "S60") & (own_det["shift"] == 0)].dropna(subset=["detected", "detected_lab"])
    assert len(s60) == len(repro) == 51*5*3
    res["repro"]["detected_agree"] = float((s60.detected == s60.detected_lab).mean())
    res["repro"]["detected_n"] = len(s60)
    (OUT/"coverage.json").write_text(json.dumps(res, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
