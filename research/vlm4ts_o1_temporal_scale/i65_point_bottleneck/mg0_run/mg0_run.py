"""Formal M-G0 (MG0_PROTOCOL_v1 + Amendments 1-2). Label-free metric perturbation gate on cached w240 A0 tokens.
Reuses the sealed MM-1 mm_score.py UNCHANGED (multi_scale_aggregation, pairdist, ostat, fuse, member).
Usage (absolute paths): python mg0_run.py <RUN> <MM2_SCORES_DIR> <OUT> <TOKDIR> <ec_per_series.csv> <token_manifest.json>"""
import hashlib, json, math, os, sys, time, pathlib
A = list(sys.argv); RUN_, MM2_, OUT_, TOK_, ECCSV_, MAN_ = [str(pathlib.Path(x).resolve()) for x in A[1:7]]
RUNNER_SHA = hashlib.sha256(pathlib.Path(A[0]).resolve().read_bytes()).hexdigest()
sys.argv = [A[0], RUN_, OUT_, OUT_]                       # mm_score parses argv[1:4]; chdirs to $RUN/VLM4TS/src
import mm_score as ms
import numpy as np, pandas as pd, torch, sklearn
from sklearn.covariance import LedoitWolf
from scipy.stats import spearmanr
import evaluation.evaluation_utils as eu
RUN, OUT, MM2, TOK = pathlib.Path(RUN_), pathlib.Path(OUT_), pathlib.Path(MM2_), pathlib.Path(TOK_)
GROUPS = {"A3": 100, "NABDEV": 11, "NABU": 34}; W_, S_, OVL, R64 = 240, 60, 3, 64
ARMS = ["cos", "C", "Wcos", "WxS", "Wxms", "WcosR64"]
PAIRS = [("Wcos", "cos"), ("C", "cos"), ("WxS", "cos"), ("Wxms", "cos"), ("WcosR64", "cos"), ("Wcos", "C"), ("Wcos", "WxS")]
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def fit_metric(X):
    info = {}
    if not np.isfinite(X).all(): return None, {"status": "CELL_FAIL", "why": "nonfinite_input"}
    mu = X.mean(0); lw = LedoitWolf(assume_centered=False).fit(X); Sg = lw.covariance_; info["shrinkage"] = float(lw.shrinkage_)
    if not np.isfinite(Sg).all(): return {"mu": mu}, {**info, "status": "FALLBACK", "why": "nonfinite_sigma"}
    lam, V = np.linalg.eigh(Sg); lm = float(lam.mean())
    info.update(lam_min=float(lam.min()), lam_max=float(lam.max()), lam_mean=lm, cond_before=float(lam.max() / max(lam.min(), 1e-300)),
                participation_ratio=float(lam.sum() ** 2 / (lam ** 2).sum()))
    if lm <= 1e-12: return None, {**info, "status": "CELL_FAIL", "why": "lam_mean<=1e-12"}
    lf = np.maximum(lam, 1e-6 * lm); info.update(cond_after=float(lf.max() / lf.min()), n_floored=int((lam < 1e-6 * lm).sum()))
    if (not np.isfinite(lf).all()) or lf.min() <= 0: return {"mu": mu}, {**info, "status": "FALLBACK", "why": "not_pd_after_floor"}
    Wm = (V * lf ** -0.5) @ V.T; Wr = V[:, -R64:] * lf[-R64:] ** -0.5          # eigh ascending -> top-64 are the last columns
    return {"mu": mu, "W": Wm, "Wr": Wr}, {**info, "status": "OK"}

def transform(a, X, me, dn):
    """returns (Y, status). Fail-closed per Amendment 1 §A4: invalid -> fallback C; C invalid -> CELL_FAIL (raw X, flagged)."""
    have = lambda d, *k: d is not None and all(x in d for x in k)
    Y = None
    if a == "C" and have(me, "mu"): Y = X - me["mu"]
    elif a == "Wcos" and have(me, "mu", "W"): Y = (X - me["mu"]) @ me["W"]
    elif a == "WxS" and have(me, "mu") and have(dn, "W"): Y = (X - me["mu"]) @ dn["W"]
    elif a == "Wxms" and have(dn, "mu", "W"): Y = (X - dn["mu"]) @ dn["W"]
    elif a == "WcosR64" and have(me, "mu", "Wr"): Y = (X - me["mu"]) @ me["Wr"]
    if Y is not None and np.isfinite(Y).all() and (np.linalg.norm(Y, axis=1) > 1e-12).all(): return Y, "OK"
    if have(me, "mu"):
        Y = X - me["mu"]
        if np.isfinite(Y).all() and (np.linalg.norm(Y, axis=1) > 1e-12).all(): return Y, "FALLBACK"
    return X, "CELL_FAIL"

def topk(s, q):
    k = int(math.ceil(q * len(s))); order = np.lexsort((np.arange(len(s)), -s)); return order[:k]

def pair_metrics(x, y, h):                                  # x = candidate arm, y = reference
    t1x, t1y, t5x, t5y = topk(x, .01), topk(y, .01), topk(x, .05), topk(y, .05)
    def hit(a, b):                                          # many-to-one: a point of a is hit if any b lies within +-h
        b = np.sort(b); idx = np.searchsorted(b, a); ok = np.zeros(len(a), bool)
        for o in (-1, 0):
            j = np.clip(idx + o, 0, len(b) - 1); ok |= np.abs(b[j] - a) <= h
        return float(ok.mean())
    O1 = 0.5 * (hit(t1x, t1y) + hit(t1y, t1x)); O5 = 0.5 * (hit(t5x, t5y) + hit(t5y, t5x))
    s5x, s5y = set(t5x.tolist()), set(t5y.tolist())
    E_xy = float(np.mean([t not in s5y for t in t1x])); E_yx = float(np.mean([t not in s5x for t in t1y]))
    J1 = len(set(t1x.tolist()) & set(t1y.tolist())) / len(set(t1x.tolist()) | set(t1y.tolist())); J5 = len(s5x & s5y) / len(s5x | s5y)
    rho = float(spearmanr(x, y)[0])
    pert = bool((rho < 0.95) or (O1 < 0.70) or (E_xy >= 0.20) or (E_yx >= 0.20))
    return dict(rho=rho, O1=O1, O5=O5, E_x2ref=E_xy, E_ref2x=E_yx, J1=J1, J5=J5, perturbed=pert)

def scales(P):
    L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); return {"L": L, "M": M, "P": P}, Lm, Mm

def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); claim = RUN / "mg0.claim"
    SMOKE = os.environ.get("MG0_SMOKE") == "1"   # metric-blind smoke: 1 series/group, no claim, prints parity/status only
    if claim.exists() and not SMOKE: print("MG0_ALREADY_RUN"); sys.exit(2)
    man = json.load(open(MAN_)); ec = pd.read_csv(ECCSV_, usecols=["group", "series", "T", "vus_win"])
    vecdir = RUN / "mg0_20261107" / "vectors"; vecdir.mkdir(parents=True, exist_ok=True)
    env = {"sklearn": sklearn.__version__, "numpy": np.__version__, "torch": torch.__version__, "mm_score_sha256": sha(ms.__file__),
           "runner_sha256": RUNNER_SHA, "eigh": "numpy.linalg.eigh float64", "lw": "sklearn LedoitWolf(assume_centered=False)"}
    members = {G: sorted(p.stem for p in (TOK / G).glob("*.pt")) for G in GROUPS}
    bad = {G: [len(v), GROUPS[G]] for G, v in members.items() if len(v) != GROUPS[G]}
    if SMOKE: members = {G: v[:1] for G, v in members.items()}; vecdir = OUT / "smoke_vectors"; vecdir.mkdir(exist_ok=True)
    shabad = [f"{G}/{f}" for G in GROUPS for f in members[G] if sha(TOK / G / f"{f}.pt") != man.get(f"{G}/{f}")]
    if bad or shabad:
        json.dump({"label_NAB_primary": "TECH_STOP", "why": "token_count_or_sha", "bad": bad, "shabad": shabad}, open(OUT / "mg0_gate.json", "w"), indent=1)
        print("TECH_STOP token sha/count", bad, shabad[:5]); sys.exit(3)
    if not SMOKE: claim.write_text(time.strftime("%FT%TZ", time.gmtime()))
    print("TOKENS_OK", {G: len(v) for G, v in members.items()}, flush=True)
    fits, diag = {}, []
    for G in GROUPS:                                         # pass 1: one metric fit per (series, scale)
        for f in members[G]:
            Z, _, _ = scales(torch.load(TOK / G / f"{f}.pt").to(ms.DEV))
            for s, z in Z.items():
                ts = time.time(); X = z.reshape(-1, z.shape[-1]).double().cpu().numpy(); fit, info = fit_metric(X)
                fits[(G, f, s)] = fit; diag.append(dict(group=G, series=f, scale=s, rows=X.shape[0], fit_s=round(time.time() - ts, 3), **info))
    pd.DataFrame(diag).to_csv(OUT / "mg0_fit_diag.csv", index=False); print("FIT_DONE", round(time.time() - t0, 1), flush=True)
    donor = {(G, f): members[G][(i + 1) % len(members[G])] for G in GROUPS for i, f in enumerate(members[G])}
    rows, prow, cells, parity, vman, tech = [], [], [], {}, {}, []
    for G in GROUPS:                                         # pass 2: arms, scores, label-free metrics
        ecg = ec[ec.group == G].set_index("series")
        for f in members[G]:
            ts = time.time(); P = torch.load(TOK / G / f"{f}.pt").to(ms.DEV); n = P.shape[0]; Z, Lm, Mm = scales(P)
            ovl = [[j for j in range(n) if abs(i - j) > OVL] for i in range(n)]; assert min(len(v) for v in ovl) >= 3
            Am = {"L": ms.member(Lm), "M": ms.member(Mm)}; sc = {a: {} for a in ARMS}; pmat = {}
            for s, z in Z.items():
                X = z.reshape(-1, z.shape[-1]).double().cpu().numpy(); N = z.shape[1]
                me, dn = fits[(G, f, s)], fits[(G, donor[(G, f)], s)]
                for a in ARMS:
                    if a == "cos": zt, st = z, "OK"
                    else:
                        Y, st = transform(a, X, me, dn); zt = torch.from_numpy(Y.astype(np.float32)).view(n, N, -1).to(ms.DEV)
                    cells.append(dict(group=G, series=f, scale=s, arm=a, status=st))
                    Dt = ms.pairdist(zt); sc[a][s] = ms.ostat(Dt, ovl, "k3"); del Dt
                    if s == "P" and a in ("cos", "Wcos", "C", "WcosR64"): pmat[a] = sc[a][s].double().cpu().numpy().ravel()
            vec = {a: np.asarray(ms.fuse(sc[a], Am), dtype=np.float64) for a in ARMS}
            if not all(np.isfinite(v).all() for v in vec.values()): tech.append(f"{G}/{f}:nonfinite")
            T = int(ecg.loc[f, "T"]); win = int(ecg.loc[f, "vus_win"]); h = win // 2
            al = {a: eu.align_anomaly_vector(vec[a], T, W_, S_, n) for a in ARMS}
            old = np.load(MM2 / G / f"{f}.npz")["AP_k3_ovl"]; par = float(np.max(np.abs(al["cos"] - eu.align_anomaly_vector(old, T, W_, S_, n))))
            parity[f"{G}/{f}"] = par
            vp = vecdir / G; vp.mkdir(exist_ok=True); np.savez(vp / f"{f}.npz", **vec); vman[f"{G}/{f}"] = sha(vp / f"{f}.npz")
            for x, y in PAIRS: rows.append(dict(group=G, series=f, pair=f"{x}|{y}", T=T, win=win, n=n, **pair_metrics(al[x], al[y], h)))
            for a in ("Wcos", "C", "WcosR64"): prow.append(dict(group=G, series=f, pair=f"{a}|cos", rho_patchP=float(spearmanr(pmat[a], pmat["cos"])[0])))
            print(G, f, n, round(time.time() - ts, 2), "parity", f"{par:.2e}", flush=True)
    if SMOKE:
        Cc = pd.DataFrame(cells)
        print("SMOKE_DONE parity", parity, "cells", Cc.groupby(["arm", "status"]).size().to_dict(), "fit_status", pd.DataFrame(diag).status.value_counts().to_dict(),
              "tech", tech, "finite_metrics", all(np.isfinite([r["rho"], r["O1"], r["E_x2ref"], r["E_ref2x"]]).all() for r in rows), "wall", round(time.time() - t0, 1))
        return
    R = pd.DataFrame(rows); R.to_csv(OUT / "mg0_per_series.csv", index=False); pd.DataFrame(prow).to_csv(OUT / "mg0_patch_rho.csv", index=False)
    Cc = pd.DataFrame(cells); Cc.to_csv(OUT / "mg0_cells.csv", index=False); json.dump(vman, open(OUT / "mg0_vectors_manifest.json", "w"), indent=0)
    fb = float((Cc[Cc.arm == "Wcos"].status != "OK").mean())
    if max(parity.values()) > 1e-6: tech.append("parity")
    if fb > 0.05: tech.append(f"Wcos_fallback_frac={fb:.3f}")
    nab = R[R.group.isin(["NABDEV", "NABU"])]
    dW = nab[nab.pair == "Wcos|cos"]; nW = int(dW.perturbed.sum()); nC = int(nab[nab.pair == "C|cos"].perturbed.sum()); nX = int(nab[nab.pair == "WxS|cos"].perturbed.sum())
    if tech: label = "TECH_STOP"
    elif nW >= 5: label = "MG0_DISTANCE_PERTURBATION_OBSERVED"
    elif nW == 0 and (nC >= 5 or nX >= 5): label = "MG0_W_NOT_PERTURBED_CONTROLS_DIFFER"
    elif nW == 0 and bool((dW.rho >= 0.99).all()) and bool((dW.O1 >= 0.90).all()): label = "MG0_NO_LARGE_TAIL_PERTURBATION_UNDER_TESTED_PROXIES"
    else: label = "MG0_INCONCLUSIVE"
    strata = {G: {"n": int(((R.group == G) & (R.pair == "Wcos|cos")).sum()), **{p: int(R[(R.group == G) & (R.pair == p)].perturbed.sum()) for p in R.pair.unique()}}
              for G in ["NABDEV", "NABU", "A3"]}
    gate = {"label_NAB_primary": label, "NAB_n": int(len(dW)), "NAB_perturbed_Wcos": nW, "NAB_perturbed_C": nC, "NAB_perturbed_WxS": nX,
            "A3_perturbed_Wcos_secondary": strata["A3"]["Wcos|cos"], "strata_perturbed_counts": strata, "tech": tech,
            "parity_max": max(parity.values()), "Wcos_fallback_frac": fb,
            "cell_status_counts": {f"{a}|{s}": int(v) for (a, s), v in Cc.groupby(["arm", "status"]).size().items()}, "env": env, "wall_s": round(time.time() - t0, 1)}
    json.dump(gate, open(OUT / "mg0_gate.json", "w"), indent=1); json.dump(parity, open(OUT / "mg0_parity.json", "w"), indent=0)
    print("MG0_DONE", json.dumps({k: gate[k] for k in ("label_NAB_primary", "NAB_perturbed_Wcos", "NAB_perturbed_C", "NAB_perturbed_WxS", "A3_perturbed_Wcos_secondary", "tech", "parity_max", "wall_s")}))

if __name__ == "__main__":
    main()
