"""#94 semi-synthetic evaluator (LABELLED, offline). tie-aware AP = sklearn average_precision_score.
Per series x (renderer, arm) x condition: AP_all, AP_weak, event recall @ normal FAR 1%, strong-event guard AP, full-sequence AP, FAR at baseline-calibrated threshold."""
import json, sys, glob, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import average_precision_score
DIL, FAR, WEAK_PX, STRONG_PX = 16, 0.01, 48.0, 120.0

EVROWS = []

def ap(score, pos, neg):
    if pos.sum() == 0 or neg.sum() == 0: return np.nan
    m = pos | neg
    return float(average_precision_score(pos[m].astype(int), score[m]))

def dil(mask, k):
    out = mask.copy(); idx = np.flatnonzero(mask)
    for i in idx: out[max(0, i - k):i + k + 1] = True
    return out

def masks(meta, a=None, b=None):
    Tc = meta["Tc"]; ev_all = np.zeros(Tc, bool); ev_weak = np.zeros(Tc, bool); ev_strong = np.zeros(Tc, bool)
    for e in meta["events"]:
        ev_all[e["s"]:e["e"] + 1] = True
        if e["h_px"] <= WEAK_PX: ev_weak[e["s"]:e["e"] + 1] = True
        if e["h_px"] >= STRONG_PX: ev_strong[e["s"]:e["e"] + 1] = True
    inj = np.zeros(Tc, bool)
    if a is not None: inj[a:b] = True
    normal = ~(dil(ev_all, DIL) | (dil(inj, DIL) if a is not None else False))
    return ev_all, ev_weak, ev_strong, inj, normal

def ev_detect(score, meta, normal, which):
    thr = np.quantile(score[normal], 1 - FAR); out = []
    for e in meta["events"]:
        w = e["h_px"] <= WEAK_PX; s_ = e["h_px"] >= STRONG_PX
        if which == "weak" and not w: continue
        if which == "all" or which == "weak":
            out.append(float(score[max(0, e["s"] - 8):e["e"] + 9].max() >= thr))
    return (float(np.mean(out)) if out else np.nan), thr

def eval_series(meta, S, with_inj=True):
    rows = []
    cells = [(None, None, None)]  # planned-zone masks for baseline are per (L,pos)
    keys = sorted({k.split("#")[0].rsplit("|", 1)[0] for k in S.files})
    zones = {}
    for k, v in meta["inj"].items():
        if v: zones.setdefault((v["L"], v["pos"]), (v["a"], v["b"]))
    for mode in ("OWN", "D1"):
        for arm in ("M0", "OEWK"):
            get = lambda cn: S[f"{cn}|{mode}#{arm}"][:meta["Tc"]]
            base = get("BASE")
            # baseline evaluated for the no-injection mask (key None) and for each planned zone mask
            for zone in [None] + list(zones):
                a, b = (None, None) if zone is None else zones[zone]
                ev_all, ev_weak, ev_strong, inj, normal = masks(meta, a, b)
                negb = normal
                def row(cn, sc, r, L, pos, kappa_own, kappa_q, gap, line_shift):
                    # weak-event AP: positives = weak events, other events removed from negatives (normal already excludes all event+-16)
                    d = dict(series=meta["series"], bench=meta["bench"], mode=mode, arm=arm, cond=cn, r=r, L=L, pos=pos, kappa_own=kappa_own, kappa_q=kappa_q, gap=gap, line_shift=line_shift,
                             zone=("none" if zone is None else f"L{zone[0]}_{zone[1]}"), n_ev=int(len(meta["events"])), n_weak=int(sum(e["h_px"] <= WEAK_PX for e in meta["events"])),
                             n_strong=int(sum(e["h_px"] >= STRONG_PX for e in meta["events"])))
                    d["AP_all"] = ap(sc, ev_all, normal); d["AP_weak"] = ap(sc, ev_weak, normal)
                    d["REC_all"], thr = ev_detect(sc, meta, normal, "all"); d["REC_weak"], _ = ev_detect(sc, meta, normal, "weak")
                    d["AP_strongreal"] = ap(sc, ev_strong, normal)
                    if a is not None and cn != "BASE":
                        d["AP_inj"] = ap(sc, inj & (np.arange(len(sc)) >= a) & (np.arange(len(sc)) < b), normal)
                        d["AP_full"] = ap(sc, ev_all | inj, normal)
                    d["thr_far1"] = float(thr)
                    for ei, e in enumerate(meta["events"]):
                        EVROWS.append(dict(series=meta["series"], bench=meta["bench"], mode=mode, arm=arm, cond=cn, zone=d["zone"], r=r, ev=ei, h_px=e["h_px"],
                                           amp_over_Rq=e["amp_over_Rq"], kappa_own=kappa_own, gap_inj=gap,
                                           det_far1=float(sc[max(0, e["s"] - 8):e["e"] + 9].max() >= thr),
                                           pct_score=float((sc[normal] < sc[max(0, e["s"] - 8):e["e"] + 9].max()).mean())))
                    return d
                if zone is None:
                    rows.append(row("BASE", base, np.nan, 0, "none", 1.0, 1.0, np.nan, 0.0))
                else:
                    r0 = row("BASE", base, np.nan, zone[0], zone[1], 1.0, 1.0, np.nan, 0.0); r0["is_base_for_zone"] = True; rows.append(r0)
                    thr_base = r0["thr_far1"]
                    for rr_ in (4, 16):
                        k = f"L{zone[0]}_{zone[1]}_r{rr_}"; v = meta["inj"][k]
                        sc = get(f"INJ_{k}"); d = row(f"INJ_{k}", sc, rr_, zone[0], zone[1], v["kappa_own"], v["kappa_q"], v["gap"], v["line_shift"])
                        d["FAR_at_base_thr"] = float((sc[normal] >= thr_base).mean()); rows.append(d)
    return rows


def eval_fix(meta, S):
    """FIX0 oracle (R3 FULLFIX-style): scores of injected series drawn with the uninjected series' line+min-max map. Paired vs BASE|OWN."""
    rows = []
    zones = {}
    for k, v in meta["inj"].items():
        if v: zones.setdefault((v["L"], v["pos"]), (v["a"], v["b"]))
    for arm in ("M0", "OEWK"):
        base = S[f"BASE|OWN#{arm}"][:meta["Tc"]]
        for zone, (a, b) in zones.items():
            ev_all, ev_weak, ev_strong, inj, normal = masks(meta, a, b)
            r0 = dict(AP_all=ap(base, ev_all, normal), AP_weak=ap(base, ev_weak, normal), REC_all=ev_detect(base, meta, normal, "all")[0], REC_weak=ev_detect(base, meta, normal, "weak")[0])
            thr0 = np.quantile(base[normal], 1 - FAR)
            for rr_ in (4, 16):
                k = f"L{zone[0]}_{zone[1]}_r{rr_}"; v = meta["inj"][k]; sc = S[f"INJ_{k}|FIX0#{arm}"][:meta["Tc"]]
                d = dict(series=meta["series"], bench=meta["bench"], mode="FIX0", arm=arm, cond=f"INJ_{k}", r=rr_, L=zone[0], pos=zone[1], kappa_own=v["kappa_own"], gap=v["gap"], zone=f"L{zone[0]}_{zone[1]}",
                         n_weak=int(sum(e["h_px"] <= WEAK_PX for e in meta["events"])))
                d["AP_all"] = ap(sc, ev_all, normal); d["AP_weak"] = ap(sc, ev_weak, normal)
                d["REC_all"] = ev_detect(sc, meta, normal, "all")[0]; d["REC_weak"] = ev_detect(sc, meta, normal, "weak")[0]
                idx = np.arange(len(sc)); d["AP_inj"] = ap(sc, inj, normal); d["FAR_at_base_thr"] = float((sc[normal] >= thr0).mean())
                for m_ in ("AP_all", "AP_weak", "REC_all", "REC_weak"): d[m_ + "_base"] = r0[m_]
                rows.append(d)
    return rows

if __name__ == "__main__":
    if sys.argv[1] == "fix":
        root = Path(sys.argv[2]); out = []
        for f in sorted(glob.glob(str(root / "meta" / "*.json"))):
            m = json.load(open(f)); out += eval_fix(m, np.load(root / "scores" / (m["series"] + ".npz")))
        pd.DataFrame(out).to_csv(sys.argv[3], index=False); sys.exit(0)
    root = Path(sys.argv[1]); out = []
    for f in sorted(glob.glob(str(root / "meta" / "*.json"))):
        m = json.load(open(f)); S = np.load(root / "scores" / (m["series"] + ".npz")); out += eval_series(m, S)
    pd.DataFrame(out).to_csv(sys.argv[2], index=False)
    pd.DataFrame(EVROWS).to_csv(sys.argv[3], index=False)
