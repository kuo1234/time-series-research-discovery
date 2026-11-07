"""RO-1 v2 Gate 0 (CPU, synthetic oracle only; see GATE0_SEAL.md). Reuses P0-C Addendum 1/2 oracle unchanged.
Usage: python gate0_run.py <VLM4TS@0be0fc5> <SOURCE_MANIFEST.json> <GATE0_SEAL.md> <p0c_dir> <out_dir> [workers]"""
import hashlib, json, sys, time, importlib.util, pathlib
from multiprocessing import Pool
import numpy as np
UPG, MANG, SEAL, P0C, OUTG = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4]).resolve(), pathlib.Path(sys.argv[5])
NWG = int(sys.argv[6]) if len(sys.argv) > 6 else 8
OUTG.mkdir(parents=True, exist_ok=True)
_ARGV = list(sys.argv)  # engineering fix (run-1 hung): restore argv after loading A1, else spawned Pool workers re-parse a clobbered argv
sys.argv = [sys.argv[0], UPG, MANG, str(P0C / "P0C_ADDENDUM_1.md"), str(OUTG)]
spec = importlib.util.spec_from_file_location("a1", P0C / "p0c_addendum1.py"); A1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(A1)
sys.argv = _ARGV
R = A1.R; WIN = 24; T = A1.T; W = 240; ST = 60; N = (T - W) // ST + 1
def _strokes(k): return A1.strokes(k)

def fwhm(al, evs):
    r = al - al[np.argsort(al)[T // 2]]; out = []
    for t in evs:
        seg = r[t - 64:t + 65]; pk = int(np.argmax(seg)); half = 0.5 * seg[pk]; lo = hi = pk
        while lo > 0 and seg[lo - 1] > half: lo -= 1
        while hi < len(seg) - 1 and seg[hi + 1] > half: hi += 1
        out.append((hi - lo + 1, pk - 64))
    return out

def main():
    t0 = time.time(); sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
    import torch, torch.nn.functional as F, pandas as pd
    from TSB_AD.evaluation.basic_metrics import generate_curve
    from sklearn.metrics import average_precision_score
    with Pool(NWG) as pool: S = pool.map(_strokes, range(A1.NSER))
    torch_, mu, ev, Lm, Mm = R.c2_setup(); AL, AM = R.member(torch, Lm), R.member(torch, Mm)
    def colvecs(up): return np.array([mu.aggregate_anomaly_map(up[i], 0.25) for i in range(up.shape[0])])
    def stitch(cv, how):
        acc = np.full((N, T), np.nan)
        for i in range(N): acc[i, i * ST:i * ST + W] = cv[i]
        cov = ~np.isnan(acc).all(0); out = np.zeros(T)
        out[cov] = (np.nanmean if how == "mean" else np.nanmin)(acc[:, cov], axis=0)
        return out
    def upsample(fz, mode): return F.interpolate(fz.unsqueeze(1).float(), size=(240, 240), mode=mode).squeeze(1).numpy()
    def readouts(fz):
        ub, un = upsample(fz, "bilinear"), upsample(fz, "nearest"); cb, cn = colvecs(ub), colvecs(un)
        return {"FIXED": (ub, stitch(cb, "mean")), "GIR": (un, stitch(cn, "min")), "NN_MEAN": (un, stitch(cn, "mean")), "BIL_MIN": (ub, stitch(cb, "min"))}
    ref = pd.read_csv(P0C / "out_add2" / "a3_vus.csv"); ref = ref[ref.w == W].set_index(["series", "s", "arm"]).VUS
    checks = {"stitch_mean_vs_upstream_max": 0.0, "nearest_vs_kron_exact": True}
    recs, psf = [], []
    for k, evs, st_map in S:
        lab = np.zeros(T); lab[evs] = 1
        for s_ in A1.SS:
            rng = np.random.default_rng([A1.SEED, 13, k, W, int(s_ * 1000)])
            P = np.full((N, 225), A1.B0) + (rng.normal(0, s_, (N, 225)) if s_ > 0 else 0)
            for i, idx in st_map[W].items(): P[i, idx] += A1.A0
            P = np.clip(P, 1e-3, None); Pt = torch.from_numpy(P); p2 = Pt.view(-1, 15, 15)
            maps = {"P_ONLY": p2}
            for mode in ("OR", "MEAN"):
                pl, pm = R.pooled(torch, Pt, Lm, mode), R.pooled(torch, Pt, Mm, mode)
                maps[f"FUSED_{mode}"] = torch.nan_to_num((R.harmonic_fast(torch, pl, AL) + R.harmonic_fast(torch, pm, AM) + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
            for mname, fz in maps.items():
                ro = readouts(fz)
                ub = ro["FIXED"][0]
                checks["stitch_mean_vs_upstream_max"] = max(checks["stitch_mean_vs_upstream_max"], float(np.abs(ro["FIXED"][1] - mu.stitch_anomaly_maps(ub, 4, 0.25)).max()))
                kr = np.stack([np.kron(fz[i].float().numpy(), np.ones((16, 16), dtype=np.float32)) for i in range(N)])
                checks["nearest_vs_kron_exact"] &= bool(np.array_equal(ro["GIR"][0], kr))
                for rname, (_, vec) in ro.items():
                    al = ev.align_anomaly_vector(vec, T, W, ST, N)
                    recs.append(dict(series=k, s=s_, map=mname, readout=rname, VUS=float(generate_curve(lab, al, WIN, "opt", 250)[7]),
                                     AP=float(average_precision_score(lab, al))))
                    if s_ == 0.0:
                        for f_, o_ in fwhm(al, evs): psf.append(dict(series=k, map=mname, readout=rname, fwhm=f_, offset=o_))
    V = pd.DataFrame(recs); Pf = pd.DataFrame(psf); V.to_csv(OUTG / "gate0_per_series.csv", index=False); Pf.to_csv(OUTG / "gate0_psf.csv", index=False)
    fx = V[V.readout == "FIXED"].set_index(["series", "s", "map"]).VUS
    par = float(max(abs(fx[(k, s, m)] - ref[(k, s, m)]) for (k, s, m) in fx.index))
    # constant-map property
    cst = torch.full((N, 15, 15), A1.B0, dtype=torch.float64); roc = readouts(cst)
    const_eq = float(np.abs(roc["GIR"][1] - roc["FIXED"][1]).max())
    tech_ok = par <= 1e-9 and checks["stitch_mean_vs_upstream_max"] <= 1e-12 and checks["nearest_vs_kron_exact"]
    sv = V.groupby(["map", "readout", "s"])[["VUS", "AP"]].mean().reset_index(); sv.to_csv(OUTG / "gate0_summary.csv", index=False)
    sp = Pf.groupby(["map", "readout"]).agg(fwhm_med=("fwhm", "median"), offset_med=("offset", "median")).reset_index(); sp.to_csv(OUTG / "gate0_psf_summary.csv", index=False)
    g = {}  # engineering fix (run-2 crash): DataFrame.map is a method, so column access must be df["map"]
    for m in ("FUSED_OR", "FUSED_MEAN"):
        fF = float(sp[(sp["map"] == m) & (sp.readout == "FIXED")].fwhm_med.iloc[0]); fG = float(sp[(sp["map"] == m) & (sp.readout == "GIR")].fwhm_med.iloc[0])
        vF = float(sv[(sv["map"] == m) & (sv.readout == "FIXED") & (sv.s == 0.01)].VUS.iloc[0]); vG = float(sv[(sv["map"] == m) & (sv.readout == "GIR") & (sv.s == 0.01)].VUS.iloc[0])
        g[m] = {"fwhm_FIXED": fF, "fwhm_GIR": fG, "ratio": fG / fF, "G0b": fG <= 0.70 * fF, "VUS_FIXED": vF, "VUS_GIR": vG, "dVUS": vG - vF, "G0c": vG - vF >= 0.03}
    label = ("GATE0_TECH_FAIL" if not tech_ok else "GATE0_PASS" if all(v["G0b"] and v["G0c"] for v in g.values()) else "RO_PURE_NOT_IDENTIFIABLE")
    res = {"label": label, "seal_sha256": sha(SEAL), "script_sha256": sha(__file__), "G0a": {"fixed_vs_addendum2_maxabs": par, **checks}, "bounds": g,
           "constant_map_GIR_vs_FIXED_maxabs": const_eq, "wall_s": round(time.time() - t0, 1)}
    json.dump(res, open(OUTG / "gate0_result.json", "w"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
