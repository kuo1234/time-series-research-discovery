"""E-HYB Stage B0 v4 audit (E_HYB_PREREG.md section 3). CPU only; no model. Imports the sealed
elayer_b0_audit_v3.py (grams / get / tsb_values / constants) unchanged.
Candidates: SMD channels with status NOT_SELECTED_QUOTA in the B0 v3 audit (OmniAnomaly@7fb0e0a, same channel
labels, same non-constant + labelled pre-filter, same sha256 order).
Read universe = the v3 universe (READ_DIRS CSVs + every TSB-AD-U zip member) + all 46 v3 ELIGIBLE series.
Content test unchanged (exact/affine 8-gram fraction > 0.3, candidate-candidate dedup). Quotas: <= 2 eligible per
machine, <= 50 in total. Output layout as in v3, so the sealed elayer_b_score.py can read it.
Usage: python ehyb_b0v4_audit.py <RUN> <V3_AUDIT_JSON> <V3_RENDER_RAW_DIR> <OUT>"""
import sys, io, json, re, zipfile, pathlib, hashlib
RUN_, V3_, V3RAW_, OUT_ = sys.argv[1:5]
sys.argv = [sys.argv[0], RUN_, OUT_]
import numpy as np, pandas as pd
import elayer_b0_audit_v3 as A
RUN = pathlib.Path(RUN_); OUT = pathlib.Path(OUT_); PER, TOT = 2, 50

def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "labels").mkdir(exist_ok=True); rd = OUT / "render" / "data" / "raw"; rd.mkdir(parents=True, exist_ok=True)
    v3 = json.loads(pathlib.Path(V3_).read_text()); pool = {c["orig"] for c in v3["candidates"] if c["source"] == "SMD" and c["status"] == "NOT_SELECTED_QUOTA"}
    RE, RA, nread = [], [], 0
    for d in A.READ_DIRS:
        p0 = RUN / d / "data" / "raw"
        for p in (sorted(p0.glob("*.csv")) if p0.exists() else []):
            if p.name in ("anomalies.csv", "datasets_multivariate.csv"): continue
            try: v = pd.read_csv(p)["value"].to_numpy(float)
            except Exception: continue
            e, a = A.grams(v); RE.append(e); RA.append(a); nread += 1
    z = zipfile.ZipFile(RUN / "e_expand" / "dl" / "TSB-AD-U.zip")
    for n in (n for n in z.namelist() if n.endswith(".csv")):
        v, _ = A.tsb_values(z.read(n)); e, a = A.grams(v); RE.append(e); RA.append(a); nread += 1
    for p in sorted(pathlib.Path(V3RAW_).glob("ELB_*.csv")):
        e, a = A.grams(pd.read_csv(p)["value"].to_numpy(float)); RE.append(e); RA.append(a); nread += 1
    RE = np.unique(np.concatenate(RE)); RA = np.unique(np.concatenate(RA))
    cands = []
    for m in A.SMD_MACH:
        base = f"https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/{A.SMD_SHA}/ServerMachineDataset"
        X = np.loadtxt(io.BytesIO(A.get(f"{base}/test/{m}.txt")), delimiter=","); lab = np.zeros(X.shape, bool)
        for line in A.get(f"{base}/interpretation_label/{m}.txt").decode().strip().splitlines():
            rng_, chs = line.split(":"); a0, b0 = (int(t) for t in rng_.split("-"))
            for ch in [int(t) for t in chs.split(",") if t.strip()]: lab[a0:b0 + 1, ch - 1] = True
        for j in range(X.shape[1]):
            nm = f"{m}_ch{j + 1}"
            if nm in pool and X[:, j].std() > 0 and lab[:, j].any():
                cands.append((hashlib.sha256(nm.encode()).hexdigest(), m, nm, X[:, j].copy(), lab[:, j].copy()))
    cands.sort(); rows, kept, ok = [], [], {}
    for _, m, n, v, lab in cands:
        name = re.sub(r"[^A-Za-z0-9_]", "_", f"ELB_SMD_{n}"); T = len(v); nw = (T - A.W) // A.S + 1
        if ok.get(m, 0) >= PER or sum(ok.values()) >= TOT:
            rows.append({"source": "SMD", "orig": n, "name": name, "T": T, "windows": nw, "status": "NOT_SELECTED_QUOTA", "has_labelled_anomaly": True}); continue
        e, a = A.grams(v); fe = float(np.isin(e, RE).mean()) if len(e) else 1.0; fa = float(np.isin(a, RA).mean()) if len(a) else 1.0
        dupc = next((k["name"] for k in kept if (len(e) and np.isin(e, k["_g"][0]).mean() > A.THR) or (len(a) and np.isin(a, k["_g"][1]).mean() > A.THR)), None)
        st = ("TOO_SHORT" if nw < 10 else "NO_VARIATION" if not len(e) else "DUP_READ" if max(fe, fa) > A.THR
              else f"DUP_CANDIDATE:{dupc}" if dupc else "ELIGIBLE")
        r = {"source": "SMD", "orig": n, "name": name, "T": T, "windows": nw, "exact_frac": fe, "affine_frac": fa, "status": st, "has_labelled_anomaly": True}
        rows.append(r)
        if st == "ELIGIBLE":
            ok[m] = ok.get(m, 0) + 1; kept.append(dict(r, _g=(e, a)))
            pd.DataFrame({"timestamp": np.arange(T), "value": v}).to_csv(rd / f"{name}.csv", index=False); np.save(OUT / "labels" / f"{name}.npy", lab)
    el = [r for r in rows if r["status"] == "ELIGIBLE"]
    with open(rd / "datasets_multivariate.csv", "w") as fh: fh.write(f'ELB_SMD,"{tuple(r["name"] for r in el)}"\n')
    summ = {"version": "EHYB_B0v4", "n_pool_v3": len(pool), "n_prefiltered": len(cands), "n_read_series_hashed": nread, "n_eligible": len(el),
            "n_machines": len({r["orig"].split("_ch")[0] for r in el}), "eligible_windows": sum(r["windows"] for r in el),
            "by_status": pd.Series([r["status"].split(":")[0] for r in rows]).value_counts().to_dict(), "candidates": rows}
    (OUT / "audit.json").write_text(json.dumps(summ, indent=1, default=str))
    print("AUDIT", json.dumps({k: summ[k] for k in ("n_pool_v3", "n_prefiltered", "n_read_series_hashed", "n_eligible", "n_machines", "eligible_windows", "by_status")}))

if __name__ == "__main__":
    main()
