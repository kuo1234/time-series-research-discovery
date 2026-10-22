"""S0b: closed-form ridge residual diagnostics (Issue #3). CPU only, no neural training.
All structure is estimated on train-segment out-of-fold residuals; validation only checks
retention / held-out predictability of the FIXED train structure; the test segment is never read
beyond the row count needed for the split.
Writes results/s0b_summary.json, results/s0b_pairs_<ds>.csv, results/residuals_<ds>.npz,
results/decision.json, results/run_resources.json
"""
import json
import math
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / "data", ROOT / "results"
CFG = json.load(open(ROOT / "config.json"))
C = CFG["S0b"]
L, H = C["L"], C["H"]
LAGS = np.arange(C["lag_range_steps"][0], C["lag_range_steps"][1] + 1)
LM = int(np.abs(LAGS).max())
STRIDE = C["analysis_origin_stride"]
SEED = C["surrogate"]["seed"]
NSUR = C["surrogate"]["n"]


# ----------------------------------------------------------------- data
def load(name):
    if name == "Bavaria-Donau":
        d = pd.read_csv(DATA / "coupled/bavaria_Donau.csv")
        X = d.drop(columns="date").to_numpy(float); cols = list(d.columns[1:])
        n = len(X); ntr = int(0.7 * n); nte = int(0.2 * n); nva = n - ntr - nte
    elif name == "CzeLan":
        lg = pd.read_csv(DATA / "coupled/CzeLan.csv")
        w = lg.pivot_table(index="date", columns="cols", values="data", aggfunc="mean").reset_index().ffill()
        X = w.drop(columns="date").to_numpy(float); cols = list(w.columns[1:])
        n = len(X); ntr = int(0.7 * n); nte = int(0.2 * n); nva = n - ntr - nte
    elif name == "ETTh1":
        d = pd.read_csv(DATA / "ETTh1.csv")
        X = d.drop(columns="date").to_numpy(float); cols = list(d.columns[1:])
        ntr, nva = 12 * 30 * 24, 4 * 30 * 24
    X = X[: ntr + nva]  # test segment is never used
    return X, cols, ntr, nva


# ----------------------------------------------------------------- ridge
def windows(z, origins):
    A = np.stack([z[t - L:t] for t in origins]); Y = np.stack([z[t:t + H] for t in origins])
    return A, Y


def ridge_fit(A, Y, lam):
    A1 = np.hstack([A, np.ones((len(A), 1))])
    R = lam * np.eye(A1.shape[1]); R[-1, -1] = 0.0
    return np.linalg.solve(A1.T @ A1 + R, A1.T @ Y)


def ridge_pred(W, A):
    return np.hstack([A, np.ones((len(A), 1))]) @ W


def residuals(Z, ntr, nva, lam):
    D = Z.shape[1]
    tr_orig = np.arange(L, ntr - H + 1)
    blocks = np.array_split(tr_orig, 5)
    oof_orig = np.concatenate(blocks[1:])
    keep = (oof_orig - oof_orig[0]) % STRIDE == 0
    oof_sel = oof_orig[keep]
    val_orig = np.arange(ntr, ntr + nva - H + 1)[::STRIDE]
    Etr = np.zeros((len(oof_sel), H, D)); Eva = np.zeros((len(val_orig), H, D))
    for v in range(D):
        z = Z[:, v]
        for k in range(1, 5):
            fit = tr_orig[tr_orig + H <= blocks[k][0]]
            W = ridge_fit(*windows(z, fit), lam)
            tgt = oof_sel[(oof_sel >= blocks[k][0]) & (oof_sel <= blocks[k][-1])]
            A, Y = windows(z, tgt)
            idx = np.searchsorted(oof_sel, tgt)
            Etr[idx, :, v] = ridge_pred(W, A) - Y
        W = ridge_fit(*windows(z, tr_orig), lam)
        A, Y = windows(z, val_orig)
        Eva[:, :, v] = ridge_pred(W, A) - Y
    return Etr, Eva, oof_sel, val_orig


# ----------------------------------------------------------------- lag statistics
def lag_R(z, zsrc=None):
    """R[l_index, i, j] = sum z_i[s,h] z_j[s,h-l] / sqrt(sum z_i^2 sum z_j^2) (valid h)."""
    if zsrc is None:
        zsrc = z
    n, Hh, D = z.shape
    out = np.empty((len(LAGS), D, D))
    for k, l in enumerate(LAGS):
        if l >= 0:
            A = z[:, l:, :]; B = zsrc[:, :Hh - l, :]
        else:
            A = z[:, :Hh + l, :]; B = zsrc[:, -l:, :]
        A2 = A.reshape(-1, D); B2 = B.reshape(-1, D)
        num = A2.T @ B2
        out[k] = num / np.sqrt(np.outer((A2 ** 2).sum(0), (B2 ** 2).sum(0)))
    return out


def surrogate_maxabs(z, rng, fixed_lag_idx=None):
    """circular sample-shift surrogates of the source channel. Returns array (NSUR, D, D) of
    max_l |R_ij| (or |R_ij(l_fixed)| when fixed_lag_idx (D,D) is given)."""
    n = z.shape[0]
    lo = max(1, int(math.ceil(C["surrogate"]["min_offset_frac"] * n)))
    offs = rng.integers(lo, n - lo + 1, NSUR) if n - lo + 1 > lo else np.full(NSUR, n // 2)
    res = np.empty((NSUR, z.shape[2], z.shape[2]))
    for q, o in enumerate(offs):
        Rq = lag_R(z, np.roll(z, -int(o), axis=0))
        if fixed_lag_idx is None:
            res[q] = np.abs(Rq).max(0)
        else:
            res[q] = np.abs(np.take_along_axis(Rq, fixed_lag_idx[None], 0)[0])
    return res


def pc1(z):
    R0 = lag_R(z)[list(LAGS).index(0)]
    w, V = np.linalg.eigh(R0)
    u = V[:, -1]
    return u * np.sign(u.sum()), float(w[-1] / w.sum())


def remove_cm(z, u):
    c = np.einsum("shd,d->sh", z, u)
    return z - c[..., None] * u[None, None, :], c


# ----------------------------------------------------------------- analysis per dataset
def analyse(name, lam, rng, full=True):
    X, cols, ntr, nva = load(name)
    mu, sd = X[:ntr].mean(0), X[:ntr].std(0)
    Z = (X - mu) / sd
    Etr, Eva, otr, ova = residuals(Z, ntr, nva, lam)
    sdh = Etr.std(0)  # (H, D)
    ztr, zva = Etr / sdh, Eva / sdh
    D = ztr.shape[2]
    pairs = [(i, j) for i in range(D) for j in range(i + 1, D)]
    i0 = list(LAGS).index(0)
    Rtr = lag_R(ztr)
    u, ev1 = pc1(ztr)
    ztr_c, _ = remove_cm(ztr, u); zva_c, _ = remove_cm(zva, u)
    Rtr_c = lag_R(ztr_c)
    Rva = lag_R(zva)
    sur_raw = surrogate_maxabs(ztr, rng)
    sur_cm = surrogate_maxabs(ztr_c, rng)
    q99_raw = np.quantile(sur_raw, 0.99, axis=0); q99_cm = np.quantile(sur_cm, 0.99, axis=0)
    lstar_idx = np.abs(Rtr).argmax(0)  # (D,D)
    lstar_c_idx = np.abs(Rtr_c).argmax(0)
    sur_va = surrogate_maxabs(zva, rng, fixed_lag_idx=lstar_idx)
    q95_va = np.quantile(sur_va, 0.95, axis=0)
    rows = []
    for i, j in pairs:
        k, kc = lstar_idx[i, j], lstar_c_idx[i, j]
        Rs, R0, Rsc = Rtr[k, i, j], Rtr[i0, i, j], Rtr_c[kc, i, j]
        ls, lsc = int(LAGS[k]), int(LAGS[kc])
        strong_raw = (abs(Rs) > q99_raw[i, j]) and abs(Rs) >= 0.10
        strong_cm = (np.abs(Rtr_c[:, i, j]).max() > q99_cm[i, j]) and abs(Rsc) >= 0.10
        lag_type = abs(ls) >= 2 and (abs(Rs) - abs(R0)) >= 0.05 and abs(lsc - ls) <= 2
        sign_type = Rs <= -0.10 and Rsc <= -0.10
        distinct = lag_type or sign_type
        Rv, Rv0 = Rva[k, i, j], Rva[i0, i, j]
        retained = (np.sign(Rv) == np.sign(Rs)) and abs(Rv) > q95_va[i, j] and ((not lag_type) or abs(Rv) > abs(Rv0))
        rows.append(dict(dataset=name, i=cols[i], j=cols[j], ii=i, jj=j, lag_star=ls, R_star=Rs, R0=R0,
                         q99_sur_raw=q99_raw[i, j], strong_raw=strong_raw, lag_star_cm=lsc, R_star_cm=Rsc,
                         q99_sur_cm=q99_cm[i, j], strong_cm=strong_cm, lag_type=lag_type, sign_type=sign_type,
                         R_val_at_lstar=Rv, R_val_0=Rv0, q95_sur_val=q95_va[i, j], retained=retained,
                         actionable=bool(strong_raw and strong_cm and distinct and retained)))
    P = pd.DataFrame(rows)
    out = {"lambda": lam, "n_train_rows": ntr, "n_val_rows": nva, "D": D, "channels": cols,
           "n_oof_samples": int(len(otr)), "n_val_samples": int(len(ova)),
           "pc1_loading": u.round(3).tolist(), "pc1_var_frac_lag0": ev1,
           "n_pairs": len(pairs), "n_strong_raw": int(P.strong_raw.sum()), "n_strong_both": int((P.strong_raw & P.strong_cm).sum()),
           "n_distinct_among_strong": int((P.strong_raw & P.strong_cm & (P.lag_type | P.sign_type)).sum()),
           "n_lag_type_strong": int((P.strong_raw & P.strong_cm & P.lag_type).sum()),
           "n_sign_type_strong": int((P.strong_raw & P.strong_cm & P.sign_type).sum()),
           "n_actionable": int(P.actionable.sum()),
           "retention_rate_among_strong_distinct": float(P[P.strong_raw & P.strong_cm & (P.lag_type | P.sign_type)].retained.mean())
           if (P.strong_raw & P.strong_cm & (P.lag_type | P.sign_type)).any() else None,
           "lag_star_hist_all_pairs": P.lag_star.value_counts().sort_index().to_dict(),
           "sign_star_neg_frac_all_pairs": float((P.R_star < 0).mean()),
           "median_abs_R0": float(P.R0.abs().median()), "median_abs_Rstar": float(P.R_star.abs().median()),
           "frac_pairs_peak_at_lag0": float((P.lag_star == 0).mean()),
           "residual_mse_val_scaled": float((Eva ** 2).mean()), "residual_mse_oof_scaled": float((Etr ** 2).mean())}
    if not full:
        return out, P, None
    # ------------------- held-out predictability (h in [LM, H-LM))
    hs = np.arange(LM, H - LM)
    act = P[P.actionable]
    partners = {i: [] for i in range(D)}
    for _, r in act.iterrows():
        partners[r.ii].append((r.jj, r.lag_star))  # z_i[h] ~ z_j[h - l]
        partners[r.jj].append((r.ii, -r.lag_star))  # z_j[h] ~ z_i[h + l]

    def design(z, i, plist):
        others = [j for j in range(D) if j != i]
        c = z[:, hs][:, :, others].mean(2)
        uu = np.repeat(z[:, :, others].mean((1, 2))[:, None], len(hs), 1)
        cols_ = [np.ones_like(c), c, uu]
        for j, l in plist:
            cols_.append(z[:, hs - l, j])
        return np.stack([a.ravel() for a in cols_], 1), z[:, hs, i].ravel()

    def delta_r2(i, plist):
        Xb, yb = design(ztr, i, []); Xd, _ = design(ztr, i, plist)
        Vb, yv = design(zva, i, []); Vd, _ = design(zva, i, plist)
        bb = np.linalg.lstsq(Xb, yb, rcond=None)[0]; bd = np.linalg.lstsq(Xd, yb, rcond=None)[0]
        sst = ((yv - yv.mean()) ** 2).sum()
        r2b = 1 - ((yv - Vb @ bb) ** 2).sum() / sst; r2d = 1 - ((yv - Vd @ bd) ** 2).sum() / sst
        return r2b, r2d

    pred = []
    for i in range(D):
        if partners[i]:
            r2b, r2d = delta_r2(i, partners[i])
            pred.append(dict(channel=cols[i], n_partners=len(partners[i]), r2_base=r2b, r2_dep=r2d, delta=r2d - r2b))
    PR = pd.DataFrame(pred)
    rc = []
    rrng = np.random.default_rng(CFG["S0b"]["heldout_predictability"]["seed"])
    if len(PR):
        for _ in range(200):
            ds = []
            for i in range(D):
                k = len(partners[i])
                if k:
                    js = rrng.choice([j for j in range(D) if j != i], size=min(k, D - 1), replace=False)
                    pl = [(int(j), int(rrng.integers(LAGS[0], LAGS[-1] + 1))) for j in js]
                    b, d_ = delta_r2(i, pl); ds.append(d_ - b)
            rc.append(np.median(ds))
    # ------------------- loss-structure check on fixed val residuals (scaled space)
    pl_ = H // 16; Pn = H // pl_
    nodes = Eva.reshape(len(Eva), Pn, pl_, D).transpose(0, 1, 3, 2).reshape(len(Eva), Pn * D, pl_)
    sh = np.roll(np.arange(len(Eva)), -(len(Eva) // 2))
    N = Pn * D
    tot_w = tot_x = 0.0; cnt = 0
    for a in range(N):
        b = np.arange(a + 1, N); b = b[(b % D) != (a % D)]
        if len(b) == 0:
            continue
        tot_w += np.abs(nodes[:, a, None, :] - nodes[:, b, :]).mean(axis=(0, 2)).sum()
        tot_x += np.abs(nodes[:, a, None, :] - nodes[sh][:, b, :]).mean(axis=(0, 2)).sum()
        cnt += len(b)
    U_w, U_x = tot_w / cnt, tot_x / cnt
    if len(act):
        dw = dx = 0.0
        for _, r in act.iterrows():
            i, j, l = r.ii, r.jj, r.lag_star
            ei_tr, ej_tr = Etr[:, hs, i].ravel(), Etr[:, hs - l, j].ravel()
            beta = float(ei_tr @ ej_tr / (ej_tr @ ej_tr))
            dw += np.abs(Eva[:, hs, i] - beta * Eva[:, hs - l, j]).mean()
            dx += np.abs(Eva[:, hs, i] - beta * Eva[sh][:, hs - l, j]).mean()
        D_w, D_x = dw / len(act), dx / len(act)
    else:
        D_w = D_x = float("nan")
    out.update({
        "heldout_predictability": PR.to_dict("records"),
        "median_delta_r2": float(PR.delta.median()) if len(PR) else None,
        "frac_channels_delta_pos": float((PR.delta > 0).mean()) if len(PR) else None,
        "random_control_median_delta_q95": float(np.quantile(rc, 0.95)) if rc else None,
        "random_control_median_delta_median": float(np.median(rc)) if rc else None,
        "loss_uniform_within": U_w, "loss_uniform_cross_sample": U_x, "ratio_uniform": U_w / U_x,
        "loss_dep_within": D_w, "loss_dep_cross_sample": D_x, "ratio_dep": D_w / D_x if len(act) else None,
    })
    np.savez_compressed(RES / f"residuals_{name}.npz", e_train_oof=Etr.astype(np.float32), e_val=Eva.astype(np.float32),
                        origins_train_oof=otr, origins_val=ova, channels=np.array(cols))
    return out, P, PR


def decide(S, data_checks, audit):
    if audit.get("status") != "PASS":
        return "S0_IMPLEMENTATION_BLOCKED", ["S0a audit failed"], {}
    st = data_checks["status"]
    per, reasons = {}, []
    for ds in ["Bavaria-Donau", "CzeLan"]:
        if st[ds].startswith("S0_DATA_BLOCKED"):
            per[ds] = "S0_DATA_BLOCKED"; continue
        s = S[ds]
        need = max(3, math.ceil(0.10 * s["n_pairs"]))
        c1 = s["n_actionable"] >= need
        c2 = (s["median_delta_r2"] is not None and s["median_delta_r2"] >= 0.01 and s["frac_channels_delta_pos"] >= 0.5
              and s["median_delta_r2"] > s["random_control_median_delta_q95"])
        c3 = s["ratio_dep"] is not None and s["ratio_dep"] <= s["ratio_uniform"] - 0.05
        per[ds] = "CANDIDATE" if (c1 and c2 and c3) else "NO_ACTIONABLE"
        reasons.append(f"{ds}: (1) actionable {s['n_actionable']} >= {need}: {c1}; (2) heldout dR2 median="
                       f"{s['median_delta_r2']}, frac>0={s['frac_channels_delta_pos']}, random q95={s['random_control_median_delta_q95']}: {c2}; "
                       f"(3) ratio_dep={s['ratio_dep']} vs ratio_uniform={s['ratio_uniform']:.3f}: {c3}")
    if all(v == "S0_DATA_BLOCKED" for v in per.values()):
        return "S0_DATA_BLOCKED", reasons, per
    status = "S0_CANDIDATE_ONLY" if any(v == "CANDIDATE" for v in per.values()) else "S0_NO_ACTIONABLE_DEPENDENCE"
    return status, reasons, per


def main():
    t0, c0 = time.time(), time.process_time()
    rng = np.random.default_rng(SEED)
    S, sens = {}, {}
    allP = []
    for ds in ["Bavaria-Donau", "CzeLan", "ETTh1"]:
        out, P, PR = analyse(ds, C["ridge_lambda"], rng, full=True)
        S[ds] = out; allP.append(P)
        P.to_csv(RES / f"s0b_pairs_{ds}.csv", index=False)
        for lam in C["ridge_lambda_sensitivity_report_only"]:
            o2, P2, _ = analyse(ds, lam, np.random.default_rng(SEED), full=False)
            sens[f"{ds}|lambda={lam}"] = {k: o2[k] for k in ["n_strong_raw", "n_strong_both", "n_distinct_among_strong",
                                                             "n_actionable", "frac_pairs_peak_at_lag0", "residual_mse_val_scaled"]}
    data_checks = json.load(open(RES / "data_checks.json"))
    audit = json.load(open(RES / "s0a_audit.json"))
    status, reasons, per = decide(S, data_checks, audit)
    json.dump({"summary": S, "lambda_sensitivity_report_only": sens}, open(RES / "s0b_summary.json", "w"), indent=2, default=float)
    json.dump({"status": status, "per_dataset": per, "reasons": reasons}, open(RES / "decision.json", "w"), indent=2)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    json.dump({"wall_s": round(time.time() - t0, 1), "cpu_s": round(time.process_time() - c0, 1),
               "peak_rss_MB": round(ru.ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024), 1),
               "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
               "pandas": pd.__version__, "gpu": False}, open(RES / "run_resources_s0b.json", "w"), indent=2)
    print("DECISION:", status, per)
    print("\n".join(reasons))


if __name__ == "__main__":
    main()
