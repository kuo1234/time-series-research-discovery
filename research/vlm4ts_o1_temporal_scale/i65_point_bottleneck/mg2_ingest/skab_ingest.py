"""M-G2 SKAB label-quarantined ingest (MG2_INGEST_v1.md). Owner-authorized 2026-11-09.
Downloads waico/SKAB @ b2c0d46 data/*.csv, verifies git blob sha1, moves raw CSV and the anomaly/changepoint
columns into a quarantine dir (sha256 only; never parsed, counted or printed), and writes LABEL-BLIND statistics only.
Usage: python3 skab_ingest.py <RUN> <OUT> <skab_tree_b2c0d46.json>
"""
import csv, hashlib, io, json, os, pathlib, sys, time, urllib.request
from collections import Counter
from datetime import datetime
from multiprocessing import Pool
import numpy as np, pandas as pd
RUN, OUT, MAN = (pathlib.Path(a).resolve() for a in sys.argv[1:4])
COMMIT = "b2c0d46c2971dcbfe71e26087b6d231998bb91c2"
URL = f"https://raw.githubusercontent.com/waico/SKAB/{COMMIT}/"
W, S, OVL, SEED = 240, 60, 3, 20261109
LABEL_COLS = ("anomaly", "changepoint")
EXCLUDED = {"valve1/1.csv": "EXPOSED_PLAN_B_2026-10-18", "anomaly-free/anomaly-free.csv": "NO_EVENTS_BY_DESIGN"}
SMOKE = os.environ.get("MG2_SMOKE") == "1"   # synthetic CSVs only: no download, no claim, separate dir
BASE = RUN / ("mg2_skab_smoke" if SMOKE else "mg2_skab_20261109"); RAWQ = BASE / "quarantine"; SIG = BASE / "signals"; CLAIM = RUN / "mg2_ingest.claim"
log = []
def say(*a):
    s = " ".join(str(x) for x in a); log.append(s); print(s, flush=True)
def stop(why, **kw):
    OUT.mkdir(parents=True, exist_ok=True); json.dump({"status": "TECH_STOP", "why": why, **kw}, open(OUT / "ingest_status.json", "w"), indent=1)
    open(OUT / "run.log", "w").write("\n".join(log)); say("TECH_STOP", why); sys.exit(2)
def blob_sha1(b): return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
def sha256(b): return hashlib.sha256(b).hexdigest()
def nV(n): return [sum(1 for j in range(n) if abs(i - j) > OVL) for i in range(n)]

def stats(item):
    rel, sigpath = item
    from TSB_AD.utils.slidingWindows import find_length_rank
    z = np.load(sigpath, allow_pickle=False); X = z["X"]; names = list(z["names"]); dts = list(z["dt"])
    T = X.shape[0]; t = []
    bad_ts = 0
    for s in dts:
        try: t.append(datetime.strptime(s, "%Y-%m-%d %H:%M:%S"))
        except Exception: t.append(None); bad_ts += 1
    tt = [x for x in t if x is not None]
    d = [int((b - a).total_seconds()) for a, b in zip(tt[:-1], tt[1:])]
    dc = Counter(d)
    ch = []
    for k, nm in enumerate(names):
        x = X[:, k]; fin = np.isfinite(x); nonf = int((~fin).sum()); xf = x[fin]
        sd = float(xf.std()) if xf.size else 0.0; nu = int(np.unique(xf).size)
        elig = (nonf == 0) and (sd > 0) and (nu >= 10)
        win = int(find_length_rank(x.reshape(-1, 1), rank=1)) if elig else None
        ch.append(dict(file=rel, channel=nm, nonfinite=nonf, std=sd, n_unique=nu, min=float(xf.min()) if xf.size else None,
                       max=float(xf.max()) if xf.size else None, eligible=bool(elig), win_find_length_rank=win))
    n = int((T - W) / S) + 1; V = nV(n); L = (n - 1) * S + W
    row = dict(file=rel, folder=rel.split("/")[0], T=T, n_win=n, L_stitched=L, T_minus_L=T - L, min_V=min(V), q_V_lt3=sum(v < 3 for v in V),
               bad_timestamps=bad_ts, start=str(tt[0]) if tt else None, end=str(tt[-1]) if tt else None,
               start_date=str(tt[0].date()) if tt else None, dates=sorted({str(x.date()) for x in tt}),
               dt_counts={str(k): v for k, v in sorted(dc.items())}, dup_ts=int(dc.get(0, 0)), nonmonotonic=int(sum(v for k, v in dc.items() if k < 0)),
               n_channels=len(names), n_eligible_channels=sum(c["eligible"] for c in ch))
    row["session_degenerate"] = row["n_eligible_channels"] < 4
    return row, ch

def parity(item):
    """Synthetic-label evaluator check; uses NO SKAB labels. Score/label vectors are synthetic; only T and win come from label-blind stats."""
    i, rel, T, n, wins = item
    from TSB_AD.evaluation.metrics import generate_curve
    from sklearn.metrics import average_precision_score
    sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    rng = np.random.default_rng(SEED + i); blen = max(5, int(0.1 * T)); a = int(rng.integers(0, T - blen)); b = a + blen - 1
    lab_direct = np.zeros(T, bool); lab_direct[a:b + 1] = True
    tmp = BASE / "parity_tmp"; tmp.mkdir(exist_ok=True); f = f"syn{i}"
    pd.DataFrame({"timestamp": np.arange(T), "value": np.zeros(T)}).to_csv(tmp / f"{f}.csv", index=False)
    _, iv, lab_route = gp.labels(tmp, f, {f: [(a, b)]})
    L = (n - 1) * S + W; raw = rng.random(L); s = np.asarray(eu.align_anomaly_vector(raw, T, W, S, n), float)
    s = s + 0.5 * lab_direct
    out = dict(file=rel, T=T, len_aligned=int(s.size), finite=bool(np.isfinite(s).all()), label_route_equal=bool((lab_direct == lab_route).all()))
    for w in sorted(set(wins)):
        v = float(generate_curve(lab_direct.astype(int), s, w, "opt", 250)[7])
        out[f"VUS_win{w}"] = v; out.setdefault("vus_ok", True); out["vus_ok"] &= bool(np.isfinite(v) and 0 <= v <= 1)
    out["M1"] = float(average_precision_score(lab_direct, s)); out["ok"] = out["finite"] and out["label_route_equal"] and out["len_aligned"] == T and out.get("vus_ok", False)
    return out

def synth(rel, T, seed):
    rng = np.random.default_rng(seed); t0 = datetime(2020, 1, 1, 0, 0, 0).timestamp()
    hdr = ["datetime", "Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS", "anomaly", "changepoint"]
    lines = [";".join(hdr)]
    for i in range(T):
        v = rng.normal(size=8); v[6] = 230.0 if rel.endswith("c.csv") else v[6]
        lines.append(";".join([datetime.fromtimestamp(t0 + i + (i // 50)).strftime("%Y-%m-%d %H:%M:%S")] + [f"{x:.5f}" for x in v] + ["0", "0"]))
    return ("\n".join(lines) + "\n").encode()

def main():
    t0 = time.time()
    man = json.load(open(MAN)); exp = {f["path"][5:]: f for f in man["files"] if f["path"].endswith(".csv")}
    if man["commit"] != COMMIT or len(exp) != 35: stop("manifest_mismatch", n=len(exp))
    if SMOKE:
        import shutil; shutil.rmtree(BASE, ignore_errors=True)
        fake = {"smoke/a.csv": synth("smoke/a.csv", 1145, 1), "smoke/b.csv": synth("smoke/b.csv", 730, 2), "smoke/c.csv": synth("smoke/c.csv", 900, 3)}
        exp = {k: {"bytes": len(v), "git_blob_sha1": blob_sha1(v)} for k, v in fake.items()}
    else:
        if CLAIM.exists(): stop("claim_exists")
        CLAIM.write_text(json.dumps({"t": time.time(), "runner_sha256": sha256(open(__file__, "rb").read())}))
    for d in (RAWQ, SIG): d.mkdir(parents=True, exist_ok=False)
    qsums, items, headers = {}, [], {}
    for rel in sorted(exp):
        b = fake[rel] if SMOKE else urllib.request.urlopen(URL + "data/" + rel, timeout=60).read()
        if len(b) != exp[rel]["bytes"] or blob_sha1(b) != exp[rel]["git_blob_sha1"]: stop("blob_mismatch", file=rel)
        qp = RAWQ / rel.replace("/", "__"); qp.write_bytes(b); os.chmod(qp, 0o400); qsums[qp.name] = sha256(b)
        txt = b.decode("utf-8"); first = txt.splitlines()[0]; delim = ";" if first.count(";") > first.count(",") else ","
        rows = list(csv.reader(io.StringIO(txt), delimiter=delim)); hdr = [h.strip() for h in rows[0]]; body = rows[1:]
        headers[rel] = {"delimiter": delim, "header": hdr}
        if "datetime" not in hdr: stop("no_datetime", file=rel)
        li = [hdr.index(c) for c in LABEL_COLS if c in hdr]
        lab_txt = "\n".join(",".join(r[j] for j in li) for r in body).encode()
        lp = RAWQ / (rel.replace("/", "__") + ".labels.txt"); lp.write_bytes(lab_txt); os.chmod(lp, 0o400); qsums[lp.name] = sha256(lab_txt)
        si = [k for k, h in enumerate(hdr) if h != "datetime" and h not in LABEL_COLS]
        def fl(v):
            try: return float(v)
            except Exception: return np.nan
        X = np.array([[fl(r[k]) for k in si] for r in body], float); dts = np.array([r[hdr.index("datetime")] for r in body])
        sp = SIG / (rel.replace("/", "__") + ".npz"); np.savez(sp, X=X, names=np.array([hdr[k] for k in si]), dt=dts)
        headers[rel]["label_cols_present"] = [c for c in LABEL_COLS if c in hdr]; items.append((rel, str(sp)))
        del txt, rows, body, lab_txt
    say("downloaded+verified+quarantined", len(items))
    with Pool(8) as p: res = p.map(stats, items)
    F = pd.DataFrame([r for r, _ in res]); C = pd.DataFrame([c for _, cc in res for c in cc])
    F["excluded"] = F.file.map(EXCLUDED).fillna(""); OUT.mkdir(parents=True, exist_ok=True)
    F.to_json(OUT / "per_file.json", orient="records", indent=1); C.to_csv(OUT / "per_channel.csv", index=False)
    E = F[F.excluded == ""]
    pitems = [(i, r.file, int(r.T), int(r.n_win), [int(w) for w in C[(C.file == r.file) & C.eligible].win_find_length_rank]) for i, r in enumerate(E.itertuples())]
    with Pool(8) as p: par = p.map(parity, pitems)
    json.dump(par, open(OUT / "evaluator_parity.json", "w"), indent=1)
    open(OUT / "SHA256SUMS_QUARANTINE", "w").write("".join(f"{v}  {k}\n" for k, v in sorted(qsums.items())))
    json.dump(headers, open(OUT / "headers.json", "w"), indent=1)
    dates = sorted(set(E.start_date)); multi = int((E.dates.map(len) > 1).sum())
    summ = dict(status="DONE", commit=COMMIT, n_files=len(F), n_eligible_sessions=len(E), T_min=int(E["T"].min()), T_max=int(E["T"].max()),
                n_win_min=int(E.n_win.min()), n_win_max=int(E.n_win.max()), total_q_V_lt3=int(E.q_V_lt3.sum()),
                sessions_degenerate=int(E.session_degenerate.sum()), channel_session_ineligible=int((~C[C.file.isin(E.file)].eligible).sum()),
                nonfinite_total=int(C[C.file.isin(E.file)].nonfinite.sum()), dup_ts_total=int(E.dup_ts.sum()), nonmonotonic_total=int(E.nonmonotonic.sum()),
                bad_timestamps_total=int(E.bad_timestamps.sum()), distinct_start_dates=len(dates), start_dates=dates, sessions_spanning_dates=multi,
                sessions_per_date={d: int((E.start_date == d).sum()) for d in dates},
                parity_all_ok=bool(all(p["ok"] for p in par)), header_variants=sorted({"|".join(h["header"]) for h in headers.values()}),
                wall_s=round(time.time() - t0, 1), runner_sha256=sha256(open(__file__, "rb").read()))
    json.dump(summ, open(OUT / "ingest_status.json", "w"), indent=1); open(OUT / "run.log", "w").write("\n".join(log))
    say(json.dumps({k: summ[k] for k in ("status", "n_eligible_sessions", "distinct_start_dates", "parity_all_ok", "sessions_degenerate", "wall_s")}))
if __name__ == "__main__": main()
