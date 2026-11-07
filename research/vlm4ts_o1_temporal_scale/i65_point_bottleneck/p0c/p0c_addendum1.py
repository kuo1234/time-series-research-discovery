"""P0-C Addendum 1 (post-hoc, declared in P0C_ADDENDUM_1.md before running). CPU, synthetic, no model.
PH-A1: readout PSF (points) at w in {240,60,28}; PH-A2: zero-tolerance point-AP ceiling of an ideal patch detector.
Usage: python p0c_addendum1.py <VLM4TS_checkout> <manifest.json> <addendum.md> <out_dir> [workers]"""
import hashlib, json, sys, time, importlib.util, pathlib
from multiprocessing import Pool
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
UPA, MANA, ADD, OUTA = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])
NW = int(sys.argv[5]) if len(sys.argv) > 5 else 8
OUTA.mkdir(parents=True, exist_ok=True); (OUTA / "_tmp").mkdir(exist_ok=True)
sys.argv = [sys.argv[0], UPA, MANA, str(HERE / "P0C_DECLARATION.md"), str(OUTA)]
spec = importlib.util.spec_from_file_location("p0c", HERE / "p0c_run.py"); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
SEED = 20261107; T = 1680; K = 10; H = 3.0; B0, A0 = 0.1, 0.1; WS = (240, 60, 28); SS = (0.0, 0.01, 0.03); NSER = 24

def events(rng, gap=130):                       # constructive: K events, spacing >= gap, inside [150, T-150)
    # engineering fix (run-1 hung): rejection sampling of K=10 points with gap 130 in a 1380-pt span never terminated
    slack = (T - 300) - 1 - gap * (K - 1); cuts = np.sort(rng.integers(0, slack + 1, K + 1)); w = np.diff(cuts)
    return 150 + np.cumsum(np.r_[cuts[0], w[:K - 1] + gap]).astype(int)

def strokes(args):                                  # -> {w: {window i: set(patch idx)}} for one series
    k = args; rng = np.random.default_rng([SEED, 11, k]); ev = events(rng); tt = np.arange(T)
    x = np.sin(2 * np.pi * tt / 24) + 0.3 * np.sin(2 * np.pi * tt / 168 + rng.uniform(0, 6.28)) + rng.normal(0, 0.1, T); x[ev] += H
    if R.PREP is None: R.PREP, R.DRAW = R.upstream()
    xn = R.PREP(x); out = {}
    for w in WS:
        st = w // 4; n = (T - w) // st + 1; d = {}
        for t in ev:
            for i in range(n):
                s = i * st
                if not (s <= t < s + w): continue
                ink = R.render(xn, s, w); ink[:2] = 0; ink[-2:] = 0; ink[:, :2] = 0; ink[:, -2:] = 0
                px = lambda q: (min(max(q, s), s + w - 1) - s) / (w - 1) * 239
                c0, c1 = int(np.floor(px(t - 1))), int(np.ceil(px(t + 1)))
                cols = range(max(0, c0), min(239, c1) + 1)
                pcs = {c // 16 for c in cols}; prs = {r // 16 for c in cols for r in np.where(ink[:, c] > 0.2)[0]}
                d.setdefault(i, set()).update(pr * 15 + pc for pc in pcs for pr in prs)
        out[w] = {int(i): sorted(v) for i, v in d.items()}
    return k, [int(e) for e in ev], out

def main():
    t0 = time.time(); sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
    with Pool(NW) as pool: S = pool.map(strokes, range(NSER))
    torch, mu, ev, Lm, Mm = R.c2_setup(); AL, AM = R.member(torch, Lm), R.member(torch, Mm)
    def member_orig(mask):                          # upstream unmodified: idx belongs to r iff (idx+1) in mask[:, r]
        m = mask.T.long(); A = torch.zeros(225, m.shape[0], dtype=torch.bool)
        for r in range(m.shape[0]):
            for v in m[r].tolist():
                if v - 1 >= 0: A[v - 1, r] = True
        return A
    OL, OM = member_orig(Lm), member_orig(Mm)
    rg = np.random.default_rng(5); gate = []
    for mask, A, Ao, nr in ((Lm, AL, OL, 169), (Mm, AM, OM, 196)):
        sim = torch.from_numpy(rg.uniform(0.05, 0.3, (2, nr)))
        gate.append(float((R.harmonic_fast(torch, sim, A) - mu.harmonic_fixed((2, 15, 15), sim, mask)).abs().max()))
        o1 = torch.nan_to_num(R.harmonic_fast(torch, sim, Ao)); o2 = torch.nan_to_num(mu.harmonic_aggregation((2, 15, 15), sim, mask))
        gate.append(float((o1 - o2).abs().max()))
    assert max(gate) <= 1e-9, gate
    import torch.nn.functional as F
    from sklearn.metrics import average_precision_score
    recs, psf = [], []
    for k, evs, st_map in S:
        lab = np.zeros(T); lab[evs] = 1
        for w in WS:
            st = w // 4; n = (T - w) // st + 1
            for s_ in SS:
                rng = np.random.default_rng([SEED, 13, k, w, int(s_ * 1000)])
                P = np.full((n, 225), B0) + (rng.normal(0, s_, (n, 225)) if s_ > 0 else 0)
                for i, idx in st_map[w].items(): P[i, idx] += A0
                P = np.clip(P, 1e-3, None); Pt = torch.from_numpy(P); p2 = Pt.view(-1, 15, 15)
                arms = {"P_ONLY": p2}
                for mode in ("OR", "MEAN"):
                    pl, pm = R.pooled(torch, Pt, Lm, mode), R.pooled(torch, Pt, Mm, mode)
                    arms[f"FUSED_{mode}"] = torch.nan_to_num((R.harmonic_fast(torch, pl, AL) + R.harmonic_fast(torch, pm, AM) + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
                    arms[f"FUSED_ORIG_{mode}"] = torch.nan_to_num((R.harmonic_fast(torch, pl, OL) + R.harmonic_fast(torch, pm, OM) + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
                for a, fz in arms.items():
                    up = F.interpolate(fz.unsqueeze(1).float(), size=(240, 240), mode="bilinear").squeeze(1).numpy()
                    al = ev.align_anomaly_vector(mu.stitch_anomaly_maps(up, 4, 0.25), T, w, st, n)
                    recs.append(dict(series=k, w=w, s=s_, arm=a, AP=float(average_precision_score(lab, al))))
                    if s_ == 0.0:
                        r = al - al[np.argsort(al)[T // 2]]            # subtract the (constant) background level
                        for t in evs:
                            seg = r[t - 64:t + 65]; pk = int(np.argmax(seg)); half = 0.5 * seg[pk]; lo = hi = pk
                            while lo > 0 and seg[lo - 1] > half: lo -= 1
                            while hi < len(seg) - 1 and seg[hi + 1] > half: hi += 1
                            psf.append(dict(series=k, w=w, arm=a, t=t, fwhm_pts=hi - lo + 1, offset=pk - 64))
    import pandas as pd
    A = pd.DataFrame(recs); Pf = pd.DataFrame(psf); A.to_csv(OUTA / "a2_ap.csv", index=False); Pf.to_csv(OUTA / "a1_psf.csv", index=False)
    sa = A.groupby(["arm", "w", "s"]).AP.agg(["mean", "median", "min", "max"]).reset_index(); sa.to_csv(OUTA / "a2_summary.csv", index=False)
    sp = Pf.groupby(["arm", "w"]).agg(fwhm_med=("fwhm_pts", "median"), fwhm_p10=("fwhm_pts", lambda x: x.quantile(.1)), fwhm_p90=("fwhm_pts", lambda x: x.quantile(.9)),
                                      offset_med=("offset", "median"), offset_p10=("offset", lambda x: x.quantile(.1)), offset_p90=("offset", lambda x: x.quantile(.9))).reset_index()
    sp.to_csv(OUTA / "a1_summary.csv", index=False)
    g = sa.set_index(["arm", "w", "s"])["mean"]
    res = {"addendum_sha256": sha(ADD), "script_sha256": sha(__file__), "harmonic_gates_maxabs": max(gate), "n_series": NSER, "K": K,
           "G1_committed_M1": {"A_w240": 0.0650, "B_w28": 0.3101},
           "ceiling_ORIG_s0.01": {w: float(np.mean([g[("FUSED_ORIG_OR", w, 0.01)], g[("FUSED_ORIG_MEAN", w, 0.01)]])) for w in WS},
           "wall_s": round(time.time() - t0, 1)}
    json.dump(res, open(OUTA / "addendum1_result.json", "w"), indent=1, default=str); print(json.dumps(res, default=str))

if __name__ == "__main__":
    main()
