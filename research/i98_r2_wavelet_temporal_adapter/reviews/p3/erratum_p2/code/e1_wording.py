"""Erratum item 1: (D1) quantify the difference between diag_p1.local_ap (negatives exclude only +-16 of the SAME class's spans) and the formal
i94_eval._local_ap (negatives exclude +-16 of ANY event) on existing P-readout scores; (D4) recompute the init share from d4_loss_share.csv.gz to show it is
a share of summed per-event gradient NORMS.  Writes results/d1_local_ap_definition.csv, d4_share_recompute.csv."""
import json

import numpy as np
import pandas as pd
import common as C
import i94_eval as ev

T = 1440
lab = json.loads((C.SCORES / "labels.json").read_text())


def pm(spans, pad):
    m = np.zeros(T, bool)
    for a, b in spans:
        m[max(0, a - pad):min(T, b + pad)] = True
    return m


def local_diag(s, L, cls, radius=240, buf=16):
    """diag_p1.local_ap: halo of the class mask only (class mask = union of that class's events)"""
    sp = [(e["start"], e["end"]) for e in L["events"] if e["cls"] == cls]
    pos = pm(sp, 0)
    neg = pm(sp, radius) & ~pm(sp, buf)
    sel = pos | neg
    return ev.ap_tieaware(pos[sel].astype(int), s[sel])


B = np.load(C.SCORES / "baselines.npz")
src = {("BASE_P", "-"): {k.rsplit("::", 1)[0]: B[k] for k in B.files if k.endswith("::BASE_P")}}
for arm in ("P1NONE", "A4"):
    for sd in (0, 1, 2):
        D = np.load(C.SCORES / f"{arm}_s{sd}.npz")
        src[(arm, str(sd))] = {k.rsplit("::", 1)[0]: D[k] for k in D.files if k.endswith("::P")}
rows = []
for (arm, sd), per in src.items():
    for sk, L in lab.items():
        if not sk.startswith(("E1|", "H1|")) or not sk.split("|", 2)[2].startswith("WS"):
            continue
        s = np.asarray(per[sk], float)
        rows.append(dict(set=sk.split("|")[0], base=sk.split("|")[1], cond=sk.split("|", 2)[2], arm=arm, seed=sd,
                         ap_weak_local_diag=local_diag(s, L, "weak"),
                         ap_weak_local_formal=ev._local_ap(s, L, "weak", 16, 240),
                         ap_strong_local_diag=local_diag(s, L, "strong"),
                         ap_strong_local_formal=ev._local_ap(s, L, "strong", 16, 240)))
R = pd.DataFrame(rows)
# validate formal vs stored eval_rows (P readout rows)
E = pd.read_csv(C.EVAL_ROWS, dtype={"seed": str, "readout": str})
Ep = E[(E.readout == "P") | (E.arm == "BASE_P")][["set", "base", "cond", "arm", "seed", "ap_weak_local"]].copy()
Ep["seed"] = Ep.seed.replace("-", "-")
V = R.merge(Ep, on=["set", "base", "cond", "arm", "seed"], how="left")
R["formal_vs_eval_rows_maxabs"] = (V.ap_weak_local_formal - V.ap_weak_local).abs().values
R.to_csv(C.OUT / "d1_local_ap_definition_rows.csv", index=False)
# per-base mean over conds, then seed mean, then mean over bases
pb = R.groupby(["set", "arm", "seed", "base"], as_index=False)[["ap_weak_local_diag", "ap_weak_local_formal"]].mean()
pb = pb.groupby(["set", "arm", "base"], as_index=False)[["ap_weak_local_diag", "ap_weak_local_formal"]].mean()
S = pb.groupby(["set", "arm"], as_index=False)[["ap_weak_local_diag", "ap_weak_local_formal"]].mean()
S["n_bases"] = pb.groupby(["set", "arm"]).base.nunique().values
S["formal_vs_eval_rows_maxabs"] = R.groupby(["set", "arm"]).formal_vs_eval_rows_maxabs.max().values
base = S[S.arm == "BASE_P"].set_index("set")
for a in ("ap_weak_local_diag", "ap_weak_local_formal"):
    S["d_" + a.split("_")[-1] + "_vs_BASE_P"] = [r[a] - base.loc[r.set, a] for _, r in S.iterrows()]
S.to_csv(C.OUT / "d1_local_ap_definition.csv", index=False)
print(S.round(3).to_string())

# ---- D4
d = pd.read_csv(C.P2 / "diag" / "d4_loss_share.csv.gz")
out = []
for (arm, state), g in d.groupby(["arm", "state"]):
    tot_gn, tot_ls = g.grad_norm.sum(), g.loss_share.sum()
    for key in ("family", "cls"):
        for k, h in g.groupby(key):
            out.append(dict(arm=arm, state=state, by=key, group=k, n_events=len(h), sum_grad_norm=float(h.grad_norm.sum()),
                            share_of_sum_grad_norm=float(h.grad_norm.sum() / tot_gn), share_of_loss=float(h.loss_share.sum() / tot_ls)))
D4 = pd.DataFrame(out)
D4.to_csv(C.OUT / "d4_share_recompute.csv", index=False)
print(D4[D4.state == "init"].round(3).to_string())
