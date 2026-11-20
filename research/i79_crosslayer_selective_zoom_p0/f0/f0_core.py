"""Issue #79 F0 core (pure functions; numpy/scipy only). Sealed together with F0_PROTOCOL.md.
Label-free part: rz, signals, tile grids, miss-pool, router tile scores, ROI selection.
Label part (Phase B only): rescuable events, positive tiles, per-series AUROC, recall@K.
Statistics: benchmark-stratified series bootstrap, one-sided bootstrap p, Holm, Bonferroni simultaneous bound, decision."""
import hashlib, math
import numpy as np
from scipy.stats import rankdata
TILE, Q, TOL, NRAND, SEED = 60, 0.99, 8, 20, 79
RHOS = (0.05, 0.10, 0.20); RHO_MAIN = 0.10; GRIDS = {"G0": 0, "G30": 30}
STRATA = {"L1_4": (1, 4), "L5_16": (5, 16), "L17p": (17, 10 ** 9)}
CONT = ["R_D6", "R_INC", "R_SC", "R_FINP", "R_DIFF", "R_SCALE", "R_B6", "R_D6rank", "R_D3", "R_D9", "R_D6plus"]
PRIMARY_FAMILY = ["R_INC", "R_SC", "R_FINP", "R_DIFF", "R_SCALE"]  # Holm family (m=5), H1 condition 1
B6_CONTRAST = "R_B6"                                                  # separate single test, H1 condition 2
COND34 = PRIMARY_FAMILY + [B6_CONTRAST]
ALPHA1 = 0.025  # one-sided (== lower bound of a two-sided 95% interval)
YAHOO = ("A1", "A2", "A3", "A4")

def rz(v):
    v = np.asarray(v, float); med = np.median(v); mad = np.median(np.abs(v - med)); return (v - med) / (1.4826 * mad + 1e-12)
def rank01(v):
    v = np.asarray(v, float); return rankdata(v, method="average") / len(v)

def signals(INC, FINP, B6P, B3P, B9P, T60, DIFF):
    """All inputs are aligned full-length (T) vectors. Returns (S_c, S_f, pointwise router dict)."""
    zI, zF, z6, z3, z9, zT = rz(INC), rz(FINP), rz(B6P), rz(B3P), rz(B9P), rz(T60)
    Sc = (zI + z6) / 2.0; Sf = (zI + zT + z6) / 3.0
    R = {"R_D6": z6 - zF, "R_INC": zI, "R_SC": Sc, "R_FINP": zF, "R_DIFF": np.asarray(DIFF, float), "R_SCALE": zF - zI,
         "R_B6": z6, "R_D6rank": rank01(B6P) - rank01(FINP), "R_D3": z3 - zF, "R_D9": z9 - zF,
         "R_D6plus": z6 * (zF < np.quantile(zF, 0.9))}
    return Sc, Sf, R

def grid(T, off):
    nt = (T - off) // TILE; return np.arange(nt) * TILE + off  # starts; tile i = [s, s+60)
def tile_max(v, off, nt):
    return np.asarray(v, float)[off: off + nt * TILE].reshape(nt, TILE).max(1) if nt > 0 else np.zeros(0)
def budget(T, rho):
    return int(math.ceil(rho * (T // TILE)))  # K always from the G0 tile count (both grids)
def series_seed(b, f):
    return int(hashlib.sha256(f"{b}/{f}".encode()).hexdigest()[:8], 16)

def phaseA_series(b, f, T, Sc, Sf, R):
    """Label-free. Returns per-grid dict: starts, miss mask, tile scores, ROI selections, thresholds."""
    Qc, Qf = float(np.quantile(Sc, Q)), float(np.quantile(Sf, Q)); out = {"Qc": Qc, "Qf": Qf, "grids": {}}
    for g, off in GRIDS.items():
        st = grid(T, off); nt = len(st); scmax = tile_max(Sc, off, nt); sfmax = tile_max(Sf, off, nt)
        miss = scmax < Qc; mi = np.flatnonzero(miss); m = len(mi)
        ts = {r: tile_max(R[r], off, nt) for r in CONT}
        roi = {}
        for rho in RHOS:
            K = min(budget(T, rho), m)
            for r in CONT:
                order = mi[np.lexsort((mi, -ts[r][mi]))]  # descending score, ties -> lower tile index
                roi[(r, rho)] = np.sort(order[:K])
            roi[("R_PER", rho)] = np.sort(mi[np.floor((np.arange(K) + 0.5) * m / K).astype(int)]) if K > 0 else np.zeros(0, int)
            for s in range(NRAND):
                rng = np.random.default_rng([SEED, s, series_seed(b, f)])
                roi[(f"R_RAND{s:02d}", rho)] = np.sort(rng.choice(mi, size=K, replace=False)) if K > 0 else np.zeros(0, int)
        rnd = {f"R_RAND{s:02d}": np.random.default_rng([SEED, 100 + s, series_seed(b, f)]).random(nt) for s in range(NRAND)}
        out["grids"][g] = dict(starts=st, nt=nt, miss=miss, m=m, scmax=scmax, sfmax=sfmax, ts=ts, rnd=rnd, roi=roi)
    return out

def events_outcome(T, iv, Sc, Sf, Qc, Qf, A, lab):
    """Phase B. iv: inclusive (a,b) label intervals. Returns per-event rows (no boundaries) and positives per grid/def."""
    rows = []; pos = {(g, d): {} for g in GRIDS for d in ("exact", "pm8")}
    for e, (a, bb) in enumerate(iv):
        L = bb - a + 1; stratum = next(k for k, (lo, hi) in STRATA.items() if lo <= L <= hi)
        r = dict(event=e, length=int(L), stratum=stratum)
        for d, dl in (("exact", 0), ("pm8", TOL)):
            lo, hi = max(0, a - dl), min(T - 1, bb + dl)
            cmiss = bool(Sc[lo:hi + 1].max() < Qc); fhit = bool(Sf[lo:hi + 1].max() >= Qf); res = cmiss and fhit
            ts = lo + int(np.argmax(Sf[lo:hi + 1]))
            r[f"{d}_cmiss"] = cmiss; r[f"{d}_fhit"] = fhit; r[f"{d}_rescuable"] = res
            for g, off in GRIDS.items():
                G = A["grids"][g]; i = (ts - off) // TILE if (off <= ts < off + G["nt"] * TILE) else None
                if not res: st = "not_rescuable"
                elif i is None: st = "tail_lost"
                elif not G["miss"][i]: st = "tile_not_in_miss"
                else:
                    st = "mapped"; pos[(g, d)].setdefault(int(i), []).append(stratum)
                r[f"{d}_{g}_status"] = st; r[f"{d}_{g}_tile"] = -1 if i is None else int(i)
        rows.append(r)
    harm = {}
    for g, off in GRIDS.items():
        G = A["grids"][g]; labt = np.asarray(lab, bool)[off: off + G["nt"] * TILE].reshape(G["nt"], TILE).any(1) if G["nt"] else np.zeros(0, bool)
        harm[g] = int((G["miss"] & ~labt & (G["sfmax"] >= Qf)).sum())
    return rows, pos, harm

def auroc(y, s):
    y = np.asarray(y, bool); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    rk = rankdata(np.asarray(s, float), method="average"); return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def series_metrics(A, pos, nev_resc):
    """Per series: M1 AUROC per router (+ R_RAND mean) for every grid/def/stratum; recall@rho per router."""
    out = []
    for (g, d), P in pos.items():
        G = A["grids"][g]; mi = np.flatnonzero(G["miss"]); anypos = set(P)
        for strat in ["ALL"] + list(STRATA):
            if strat == "ALL": pset = anypos; neg_ok = np.ones(len(mi), bool)
            else:
                pset = {i for i, ss in P.items() if strat in ss}; neg_ok = np.array([(i in pset) or (i not in anypos) for i in mi], bool)
            mm = mi[neg_ok]; y = np.array([i in pset for i in mm], bool)
            row = dict(grid=g, defn=d, stratum=strat, n_miss=int(len(mm)), n_pos=int(y.sum()))
            for r in CONT: row[f"M1_{r}"] = auroc(y, G["ts"][r][mm])
            rv = [auroc(y, G["rnd"][k][mm]) for k in sorted(G["rnd"])]; row["M1_R_RAND"] = float(np.mean(rv)) if np.all(np.isfinite(rv)) else np.nan
            if strat == "ALL":
                ne = nev_resc[d]  # all rescuable events (denominator, incl. tail_lost / tile_not_in_miss)
                for rho in RHOS:
                    for r in CONT + ["R_PER"]:
                        sel = set(G["roi"][(r, rho)].tolist()); hit = sum(len(v) for i, v in P.items() if i in sel)
                        row[f"M2_{r}_{int(rho*100)}"] = hit / ne if ne else np.nan
                    hits = [sum(len(v) for i, v in P.items() if i in set(G["roi"][(f"R_RAND{s:02d}", rho)].tolist())) for s in range(NRAND)]
                    row[f"M2_R_RAND_{int(rho*100)}"] = float(np.mean(hits)) / ne if ne else np.nan
            out.append(row)
    return out

# ---------------- statistics ----------------
def agg(df, col, benches):
    """Equal-weight mean over benchmarks of within-benchmark mean (series with finite value)."""
    per = {}
    for b in benches:
        v = df.loc[df.benchmark == b, col].to_numpy(float); v = v[np.isfinite(v)]
        if len(v): per[b] = (float(v.mean()), int(len(v)))
    return (float(np.mean([m for m, _ in per.values()])) if per else np.nan), per

def boot_contrasts(df, x, ys, benches, tag, B=10000):
    """Paired contrasts d = M1_x - M1_y over series where M1 is defined; shared bootstrap indices per benchmark
    (seed [79, bench_idx, tag_hash]) across all contrasts of one analysis. Returns dict per y."""
    th = int(hashlib.sha256(tag.encode()).hexdigest()[:6], 16); res = {}
    elig = df[np.isfinite(df[f"M1_{x}"])]
    bs = [b for b in benches if (elig.benchmark == b).any()]
    if not bs: return {y: dict(point=np.nan, n_series=0, n_bench=0) for y in ys}, []
    idx = {b: np.random.default_rng([SEED, benches.index(b), th]).integers(0, int((elig.benchmark == b).sum()), size=(B, int((elig.benchmark == b).sum()))) for b in bs}
    for y in ys:
        pts, boots = [], []
        for b in bs:
            d = (elig.loc[elig.benchmark == b, f"M1_{x}"] - elig.loc[elig.benchmark == b, f"M1_{y}"]).to_numpy(float)
            pts.append(d.mean()); boots.append(d[idx[b]].mean(1))
        th_hat = float(np.mean(pts)); bt = np.mean(boots, axis=0)
        res[y] = dict(point=th_hat, n_series=int(len(elig)), n_bench=len(bs), p_one_sided=float((1 + (bt <= 0).sum()) / (B + 1)),
                      ci95_unadj=[float(np.quantile(bt, .025)), float(np.quantile(bt, .975))], lb_bonf5=float(np.quantile(bt, ALPHA1 / 5)), _bt=bt)
    return res, bs

def holm(p):
    ks = list(p); ps = np.array([p[k] for k in ks]); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for j, i in enumerate(o):
        run = max(run, min(1.0, (m - j) * ps[i])); adj[i] = run
    return {k: float(adj[i]) for i, k in enumerate(ks)}
