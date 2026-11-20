"""Issue #79 F0 router replay (F0_PROTOCOL.md v2). CPU, zero encode, read-data only.
  phaseA  <RUN> <EREAD_ROOT> <OUT>                      LABEL-FREE: signals, miss-pool, router tile scores, ROI sets, hashes.
  phaseB  <RUN> <EREAD_ROOT> <OUT> <addB_DEV.csv> <addB_HOLD.csv>   ONE SHOT (claim file): verify phaseA hashes, open labels,
          Addendum-B parity gate (|dVUS| <= 1e-6), then outcomes. Never alters phaseA files.
Phase A never imports/opens anomalies.csv or g1_pilot_metrics.labels."""
import hashlib, json, os, pathlib, sys, time
from multiprocessing import get_context
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import f0_core as fc
MODE = sys.argv[1]; RUN, ER, OUT = (pathlib.Path(a).resolve() for a in sys.argv[2:5])
sys.path.insert(0, str(ER / "code")); import p11_common as pc
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
W, S = 240, 60
KEYS = {"INC": "FINAL|OEWK|LMP|TOP25|MEAN", "FINP": "FINAL|OEWK|P|TOP25|MEAN", "B6P": "B6|OEWK|P|TOP25|MEAN",
        "B3P": "B3|OEWK|P|TOP25|MEAN", "B9P": "B9|OEWK|P|TOP25|MEAN"}
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def inputs(b, f):
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x); n = pc.nwin(T)
    s = np.load(ER / "run1" / "scores" / b / f"{f}.npz")
    v = {k: eu.align_anomaly_vector(np.asarray(s[key], float), T, W, S, n) for k, key in KEYS.items()}
    v["T60"] = np.asarray(np.load(ER / "pxd1_scores" / b / f"{f}.npz")["T60_PONLY"], float)
    kind, G, ds = pc.BENCH[b]
    q = (RUN / "e_confirm" / "out" / "baselines" / G / f"{f}.npz") if kind == "ec" else (RUN / "e_expand" / "out" / "baselines" / "P" / f"{f}.npz")
    v["DIFF"] = np.asarray(np.load(q)["DIFF"], float)
    for k, a in v.items(): assert a.shape[0] == T and np.isfinite(a).all(), (b, f, k)
    return p, x, T, v
def build(b, f):
    p, x, T, v = inputs(b, f); Sc, Sf, R = fc.signals(v["INC"], v["FINP"], v["B6P"], v["B3P"], v["B9P"], v["T60"], v["DIFF"])
    A = fc.phaseA_series(b, f, T, Sc, Sf, R); return p, x, T, Sc, Sf, A
def a_hash(A, Sc, Sf):
    h = hashlib.sha256(); h.update(np.asarray([A["Qc"], A["Qf"]]).tobytes()); h.update(Sc.tobytes()); h.update(Sf.tobytes())
    for g in sorted(A["grids"]):
        G = A["grids"][g]; h.update(G["miss"].tobytes())
        for r in sorted(G["ts"]): h.update(r.encode()); h.update(G["ts"][r].tobytes())
        for k in sorted(G["roi"], key=str): h.update(str(k).encode()); h.update(np.asarray(G["roi"][k], np.int64).tobytes())
    return h.hexdigest()
def worker_A(a):
    b, f, split = a; p, x, T, Sc, Sf, A = build(b, f); tiles, roi = [], []
    for g, G in A["grids"].items():
        for i in range(G["nt"]):
            r = dict(benchmark=b, series=f, grid=g, tile=i, start=int(G["starts"][i]), in_miss=bool(G["miss"][i]), scmax=G["scmax"][i], sfmax=G["sfmax"][i])
            r.update({k: G["ts"][k][i] for k in fc.CONT}); tiles.append(r)
        for (r, rho), sel in G["roi"].items():
            roi.append(dict(benchmark=b, series=f, grid=g, rho=rho, router=r, tiles=";".join(map(str, sel.tolist()))))
    d = OUT / "phaseA" / "scsf" / b; d.mkdir(parents=True, exist_ok=True); np.savez(d / f"{f}.npz", Sc=Sc, Sf=Sf)
    srow = dict(benchmark=b, series=f, split=split, T=T, nt_G0=A["grids"]["G0"]["nt"], nt_G30=A["grids"]["G30"]["nt"],
                m_G0=A["grids"]["G0"]["m"], m_G30=A["grids"]["G30"]["m"], Qc=A["Qc"], Qf=A["Qf"],
                **{f"K{int(r*100)}": fc.budget(T, r) for r in fc.RHOS}, a_hash=a_hash(A, Sc, Sf))
    return srow, tiles, roi
def phaseA():
    pa = OUT / "phaseA"; assert not (pa / "phaseA_hashes.json").exists(), "phaseA already sealed"; pa.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(ER / "code" / "p11_series_manifest.csv"); sp = pd.read_csv(ER / "code" / "eread_split.csv").set_index(["benchmark", "series"]).split
    jobs = [(r.benchmark, r.series, sp[(r.benchmark, r.series)]) for r in M.itertuples()]
    if os.environ.get("F0_SMOKE"): jobs = jobs[:2]
    t0 = time.time()
    with get_context("spawn").Pool(16) as P: res = P.map(worker_A, jobs, chunksize=2)
    pd.DataFrame([r[0] for r in res]).to_csv(pa / "series.csv", index=False)
    pd.DataFrame([t for r in res for t in r[1]]).to_csv(pa / "tiles.csv.gz", index=False)
    pd.DataFrame([t for r in res for t in r[2]]).to_csv(pa / "roi.csv.gz", index=False)
    sc = {str(q.relative_to(pa)): sha(q) for q in sorted((pa / "scsf").rglob("*.npz"))}
    json.dump(sc, open(pa / "scsf_manifest.json", "w"), indent=0, sort_keys=True)
    H = {k: sha(pa / k) for k in ("series.csv", "tiles.csv.gz", "roi.csv.gz", "scsf_manifest.json")}
    H.update(code={k: sha(HERE / k) for k in ("f0_core.py", "f0_router_replay.py", "f0_stats.py")}, n_series=len(jobs),
             smoke=bool(os.environ.get("F0_SMOKE")), wall_s=round(time.time() - t0, 1),
             inputs=dict(run1_manifest=sha(ER / "run1" / "scores_manifest.json"), split=sha(ER / "code" / "eread_split.csv")))
    json.dump(H, open(pa / "phaseA_hashes.json", "w"), indent=1); print("PHASEA_DONE", len(jobs), H["wall_s"])
def load_labels(p, f):  # Phase B only (the single place labels are opened)
    an = pd.read_csv(p["data"] / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    return gp.labels(p["data"], f, an)
def worker_B(a):
    b, f, ah, vus_ref = a
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    p, x, T, Sc, Sf, A = build(b, f)
    if a_hash(A, Sc, Sf) != ah: return dict(benchmark=b, series=f, status="PHASEA_HASH_MISMATCH")
    T2, iv, lab = load_labels(p, f); assert T2 == T
    out = dict(benchmark=b, series=f, status="OK", labeled=bool(lab.any()), n_events=len(iv))
    if lab.any():
        win = int(find_length_rank(x.reshape(-1, 1), rank=1))
        out["dVUS_Sc"] = abs(float(generate_curve(lab.astype(int), Sc, win, "opt", 250)[7]) - vus_ref["Z2_DEPTH_MEAN"])
        out["dVUS_Sf"] = abs(float(generate_curve(lab.astype(int), Sf, win, "opt", 250)[7]) - vus_ref["Z3_MEAN"])
    rows, pos, harm = fc.events_outcome(T, iv, Sc, Sf, A["Qc"], A["Qf"], A, lab)
    nres = {d: sum(r[f"{d}_rescuable"] for r in rows) for d in ("exact", "pm8")}
    met = fc.series_metrics(A, pos, nres)
    for r in rows: r.update(benchmark=b, series=f)
    for r in met: r.update(benchmark=b, series=f)
    out.update({f"harm_{g}": v for g, v in harm.items()})
    return dict(out=out, ev=rows, met=met)
def phaseB(addB_dev, addB_hold):
    pa, pb = OUT / "phaseA", OUT / "phaseB"; H = json.load(open(pa / "phaseA_hashes.json"))
    assert not H["smoke"], "phaseA is a smoke run"
    for k in ("series.csv", "tiles.csv.gz", "roi.csv.gz", "scsf_manifest.json"): assert sha(pa / k) == H[k], ("phaseA file changed", k)
    for k, v in H["code"].items(): assert sha(HERE / k) == v, ("code changed since phaseA", k)
    pb.mkdir(parents=True, exist_ok=True)
    fd = os.open(OUT / "f0_phaseB.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, time.strftime("%F %T").encode()); os.close(fd)
    SR = pd.read_csv(pa / "series.csv"); ref = pd.concat([pd.read_csv(addB_dev), pd.read_csv(addB_hold)])
    ref = ref[ref.labeled].pivot_table(index=["benchmark", "series"], columns="arm", values="VUS")
    jobs = []
    for r in SR.itertuples():
        k = (r.benchmark, r.series); vr = {a: float(ref.loc[k, a]) for a in ("Z2_DEPTH_MEAN", "Z3_MEAN")} if k in ref.index else {}
        jobs.append((r.benchmark, r.series, r.a_hash, vr))
    t0 = time.time()
    with get_context("spawn").Pool(16) as P: res = P.map(worker_B, jobs, chunksize=2)
    bad = [r for r in res if "out" not in r]
    O = pd.DataFrame([r["out"] for r in res if "out" in r]); O.to_csv(pb / "series_status.csv", index=False)
    par = dict(n=int(O.labeled.sum()), max_dVUS_Sc=float(O.dVUS_Sc.max()), max_dVUS_Sf=float(O.dVUS_Sf.max()), hash_mismatch=len(bad))
    par["ok"] = bool(par["hash_mismatch"] == 0 and par["max_dVUS_Sc"] <= 1e-6 and par["max_dVUS_Sf"] <= 1e-6)
    json.dump(par, open(pb / "parity_gate.json", "w"), indent=1)
    if not par["ok"]:
        print("F0_DATA_BLOCKED parity/hash gate failed", par); sys.exit(4)
    pd.DataFrame([e for r in res for e in r["ev"]]).to_csv(pb / "per_event.csv", index=False)
    pd.DataFrame([m for r in res for m in r["met"]]).to_csv(pb / "per_series_metrics.csv", index=False)
    json.dump(dict(wall_s=round(time.time() - t0, 1)), open(pb / "phaseB_info.json", "w")); print("PHASEB_DONE", par)
if __name__ == "__main__":
    if MODE == "phaseA": phaseA()
    elif MODE == "phaseB": phaseB(*sys.argv[5:7])
    else: raise SystemExit("mode")
