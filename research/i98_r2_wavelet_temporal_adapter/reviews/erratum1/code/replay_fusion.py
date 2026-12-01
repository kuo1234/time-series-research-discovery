"""P0-5 replay (0 encode, 0 training): fixed fusion controls on EXISTING scores.

For the representative branches (HAAR, DIFF1, RICKER from the independent bank in reviews/rejudge1/code/indep.py, and the
sealed #95/#96 numeric score NUM_knn1_m4) and the sealed BASE_LMP we score three FIXED fusions (no parameter is swept):
    Z    (robust_z(LMP)+robust_z(branch))/2                       -> the original contract (reproduces PR #99 / rejudge1)
    ZC5  (clip(robust_z(LMP),-5,5)+clip(robust_z(branch),-5,5))/2 -> fixed truncation +-5
    RK   (pct_rank(LMP)+pct_rank(branch))/2, tie-aware (scipy rankdata 'average' / n)
Evaluation contract = rejudge1: i94_eval.evaluate with LOBO nominal-1% thresholds per arm (DEV), REAL prefix/label contract of run_real.py.
usage: python replay_fusion.py <vendor_dir> <indep_dir> <stageA> <numeric> <stageC> <stageC_num> <out_dir> [dev|real|both]
"""
import ast, json, multiprocessing as mp, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata

FAR = 0.01
BR = ("HAAR", "DIFF1", "RICKER")
FUS = ("Z", "ZC5", "RK")


def rz(v):
    v = np.asarray(v, float); med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826
    return (v - med) / (mad if mad > 1e-12 else (np.std(v) + 1e-12))


def pr(v):
    return rankdata(np.asarray(v, float), method="average") / len(v)


def fuse(kind, a, b):
    if kind == "Z":
        return (rz(a) + rz(b)) / 2
    if kind == "ZC5":
        return (np.clip(rz(a), -5, 5) + np.clip(rz(b), -5, 5)) / 2
    if kind == "RK":
        return (pr(a) + pr(b)) / 2
    raise KeyError(kind)


def arms_for(lmp, branches):
    """branches: dict name -> score. returns dict arm -> score"""
    S = {"BASE_LMP": lmp}
    for k, s in branches.items():
        S[k] = s
        for f in FUS:
            S[f"{f}_{k}"] = fuse(f, lmp, s)
    return S


# ----------------------------------------------------------------------------- DEV
def dev_score(args):
    vendor, indep, sa, num, out, name = args
    sys.path.insert(0, vendor); sys.path.insert(0, indep)
    import i94_fixture as fx, indep as ip
    gen, seed = name.split("_")
    base = [b for b in fx.bases("DEV") if b.gen == gen and b.seed == int(seed)][0]
    C = fx.conditions(base)
    z = np.load(Path(sa) / "scores" / f"{name}.npz"); n = np.load(Path(num) / "scores" / f"{name}.npz")
    meta = json.loads((Path(sa) / "meta" / f"{name}.json").read_text())
    S, diag = {}, []
    for cond in meta:
        x = np.asarray(C[cond]["x"], float)
        assert C[cond]["labels"] == meta[cond]["labels"]
        lmp = z[f"BASE_LMP|{cond}"]
        b = ip.branch_scores(x)
        br = {k: b[k] for k in BR}
        br["NUM_knn1_m4"] = n[f"NUM_knn1_m4|{cond}"]
        assert len(br["NUM_knn1_m4"]) == len(lmp) and np.isfinite(br["NUM_knn1_m4"]).all()
        for arm, s in arms_for(lmp, br).items():
            S[f"{arm}|{cond}"] = s
        if cond.startswith("WS|"):
            zl = rz(lmp)
            for k in ("HAAR", "DIFF1", "RICKER", "NUM_knn1_m4"):
                zb = rz(br[k]); f = (zl + zb) / 2
                top = f >= np.quantile(f, 0.98)
                diag.append(dict(base=name, cond=cond, branch=k, sd_lmp=float(zl.std()), sd_branch=float(zb.std()),
                                 absmax_lmp=float(np.abs(zl).max()), absmax_branch=float(np.abs(zb).max()),
                                 frac_top2_branch_dominates=float((np.abs(zb[top]) > np.abs(zl[top])).mean()),
                                 frac_clipped_branch=float((np.abs(zb) > 5).mean()), frac_clipped_lmp=float((np.abs(zl) > 5).mean())))
    np.savez_compressed(Path(out) / "scores" / f"{name}.npz", **S)
    return diag


def dev_eval(args):
    vendor, sa, out, name, thr = args
    sys.path.insert(0, vendor)
    import i94_eval as ev
    z = np.load(Path(out) / "scores" / f"{name}.npz")
    meta = json.loads((Path(sa) / "meta" / f"{name}.json").read_text())
    rows = []
    for key in z.files:
        arm, cond = key.split("|", 1)
        r = ev.evaluate(z[key], meta[cond]["labels"], thresholds={FAR: thr[arm]}, far=(FAR,))
        r = {k: v for k, v in r.items() if isinstance(v, (int, float))}
        p = cond.split("|")
        rows.append(dict(base=name, arm=arm, cond=cond, kind=("N" if cond in ("N0", "N1") else "BEN" if cond.startswith("BEN") else p[0]),
                         weak=meta[cond]["meta"].get("weak"), strong=meta[cond]["meta"].get("strong"), pos=meta[cond]["meta"].get("pos"), **r))
    return rows


def run_dev(vendor, indep, sa, num, out):
    (Path(out) / "scores").mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in (Path(sa) / "scores").glob("*.npz"))
    ctx = mp.get_context("spawn")
    with ctx.Pool(18) as pool:
        diag = [d for ds in pool.imap_unordered(dev_score, [(vendor, indep, sa, num, out, n) for n in names]) for d in ds]
    pd.DataFrame(diag).to_csv(Path(out) / "zdiag_dev_ws.csv", index=False)
    sys.path.insert(0, vendor)
    import i94_eval as ev
    normals = {}
    for n in names:
        z = np.load(Path(out) / "scores" / f"{n}.npz")
        for k in z.files:
            arm, cond = k.split("|", 1)
            if cond in ("N0", "N1"):
                normals.setdefault(arm, {}).setdefault(n, []).append(z[k])
    jobs = []
    for n in names:
        thr = {arm: ev.calibrate_threshold([v for b, vs in per.items() if b != n for v in vs], FAR)["tau"] for arm, per in normals.items()}
        jobs.append((vendor, sa, out, n, thr))
    with ctx.Pool(18) as pool:
        rows = [r for rs in pool.imap_unordered(dev_eval, jobs) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "eval_dev.csv.gz", index=False, compression="gzip")
    print("DEV", df.shape, flush=True)


# ----------------------------------------------------------------------------- REAL
def real_one(args):
    vendor, indep, scC, scN, name, info, events = args
    sys.path.insert(0, vendor); sys.path.insert(0, indep)
    import i94_eval as ev, indep as ip
    fr = pd.read_csv(Path(info["dir"]) / f"{name}.csv")
    assert len(fr) == info["T"]
    Tc = info["Tc"]
    x = fr.value.to_numpy(float); ts = fr.timestamp.to_numpy()[:Tc]
    masks = []
    for a, b in events:
        m = (ts >= a) & (ts <= b)
        if m.any():
            masks.append(m)
    if not masks:
        return []
    y = np.any(masks, 0)
    buf = np.zeros(Tc, bool)
    for m in masks:
        idx = np.flatnonzero(m)
        buf[max(0, idx.min() - 16):idx.max() + 17] = True
    lmp = np.load(Path(scC) / "scores" / f"{name}.npz")["BASE_LMP"][:Tc]
    nm = np.load(Path(scN) / "scores" / f"{name}.npz")["NUM_knn1_m4"][:Tc]
    assert len(lmp) == Tc and len(nm) == Tc
    full = ip.branch_scores(x)
    br = {k: full[k][:Tc] for k in BR}
    br["NUM_knn1_m4"] = nm
    rows = []
    for arm, s in arms_for(lmp, br).items():
        r = dict(series=name, bench=info["bench"], arm=arm, n_pos=int(y.sum()), n_ev=len(masks),
                 ap=ev.ap_tieaware(y, s), vus=ev.vus_pr(y.astype(int), s, 16))
        for nm_, (lo, hi) in {"short": (1, 4), "long": (65, 10 ** 9)}.items():
            bk = [m for m in masks if lo <= m.sum() <= hi]
            if bk:
                pos = np.any(bk, 0); take = pos | ~buf
                r[f"ap_{nm_}"] = ev.ap_tieaware(pos[take], s[take])
        rows.append(r)
    return rows


def run_real(vendor, indep, scC, scN, out):
    rs = json.loads((Path(scC) / "run_summary.json").read_text())["series"]
    labs = {}
    for name, info in rs.items():
        d = info["dir"]
        if d not in labs:
            f = pd.read_csv(Path(d) / "anomalies.csv")
            assert not f.signal.duplicated().any()
            labs[d] = dict(zip(f.signal, f.events.map(ast.literal_eval)))
    jobs = [(vendor, indep, scC, scN, n, info, labs[info["dir"]][n]) for n, info in sorted(rs.items())]
    with mp.get_context("spawn").Pool(18) as pool:
        rows = [r for rr in pool.imap_unordered(real_one, jobs) for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "eval_real.csv.gz", index=False, compression="gzip")
    print("REAL", df.shape, df.series.nunique(), flush=True)


if __name__ == "__main__":
    vendor, indep, sa, num, scC, scN, out = sys.argv[1:8]
    mode = sys.argv[8] if len(sys.argv) > 8 else "both"
    Path(out).mkdir(parents=True, exist_ok=True)
    if mode in ("dev", "both"):
        run_dev(vendor, indep, sa, num, out)
    if mode in ("real", "both"):
        run_real(vendor, indep, scC, scN, out)
