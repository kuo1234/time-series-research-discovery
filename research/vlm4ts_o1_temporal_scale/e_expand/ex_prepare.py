"""E-EXPAND data preparation (E_EXPAND_PROTOCOL.md section 2). Private host only; raw data never committed.
P: Yahoo A1/A2 from the official HF release (pinned commit, same as Phase R), events = maximal runs of the anomaly
   flag ('is_anomaly' or 'anomaly'); NASA MSL/SMAP per-signal CSVs from the Orion bucket with labels from the Orion
   anomalies.csv already stored by Phase R (RUN/inputs/orion).
X: TSB-AD-U.zip (thedatum.org, SHA-256 recorded); ONLY members listed in TSB-AD-U-Eva.csv for the 12 X families are
   extracted (Z families are never opened). Columns Data, Label; timestamp = row index; events = runs of Label == 1.
Length-only cap (decided before any label statistic is computed): series with T < 480 are excluded; if the total
number of w240/step-60 windows in X exceeds 150,000, the longest X series are dropped one by one until it fits.
Counts vs paper Table 4 (P) are recorded as flags, not stop conditions; signal-count mismatch is EX_DATA_MISMATCH (exit 3).
Usage: python ex_prepare.py <RUN> <TSB_AD_U_EVA_LIST_CSV>
"""
import csv, hashlib, io, json, pathlib, sys, urllib.request, zipfile, ast
import numpy as np, pandas as pd

HF_REPO = "YahooResearch/ydata-labeled-time-series-anomalies-v1_0"; HF_REV = "02e73028fe7a5fe9253585115bcbace6acbc2db5"
BUCKET = "https://sintel-orion.s3.us-east-2.amazonaws.com"; ZIP_URL = "https://www.thedatum.org/datasets/TSB-AD-U.zip"
PAPER = {"YAHOOA1": dict(signals=67, events=178, points=94866), "YAHOOA2": dict(signals=100, events=200, points=142100),
         "MSL": dict(events=36, points=132046), "SMAP": dict(events=67, points=562800)}
X_FAMILIES = ["CATSv2", "IOPS", "MGAB", "OPPORTUNITY", "Power", "SED", "SMD", "SWaT", "Stock", "TAO", "UCR", "WSD"]
CAP, MIN_T = 150000, 480

def sha(b):
    return hashlib.sha256(b).hexdigest()

def runs(flag):
    out, i, n = [], 0, len(flag)
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            out.append((i, j)); i = j + 1
        else:
            i += 1
    return out

def nwin(T):
    return int((T - 240) / 60) + 1

def fail(msg):
    print("EX_DATA_MISMATCH:", msg); sys.exit(3)

def prep_x(zp, eva_list, out, lists, events, man):
    """X members only (Z never opened). Length-only exclusion/cap before labels are read. Amendment 2: this block was
    moved into a function (the attempt-2 inline version lost the `name = ...` statement inside a trailing comment)."""
    eva = pd.read_csv(eva_list).iloc[:, 0].tolist()
    want = {f: f.split("_")[1] for f in eva if f.split("_")[1] in X_FAMILIES}
    zf = zipfile.ZipFile(zp); members = {pathlib.PurePosixPath(m).name: m for m in zf.namelist() if m.endswith(".csv")}
    miss = [f for f in want if f not in members]
    if miss:
        fail(f"X files missing in zip: {miss[:5]} ({len(miss)})")
    tmp = {}
    for f, fam in sorted(want.items()):
        b = zf.read(members[f]); man["inputs"][f"tsbadu/{f}"] = sha(b)
        x = pd.read_csv(io.BytesIO(b), usecols=["Data"])["Data"].dropna().to_numpy(float)   # lengths only
        tmp[f] = (fam, len(x), b)
    keep = {f: v for f, v in tmp.items() if v[1] >= MIN_T}
    man["excluded"]["T<480"] = sorted(f for f in tmp if f not in keep)
    dropped = []
    while sum(nwin(v[1]) for v in keep.values()) > CAP:
        f = max(keep, key=lambda k: keep[k][1]); dropped.append([f, keep[f][1]]); keep.pop(f)
    man["excluded"]["window_cap"] = dropped
    for f, (fam, T, b) in sorted(keep.items()):
        xname = "X_" + pathlib.Path(f).stem
        xd = "TSBX_" + fam
        df = pd.read_csv(io.BytesIO(b)).dropna().reset_index(drop=True)   # dropna as in TSB-AD main.py
        if xname in events or (out / f"{xname}.csv").exists():
            fail(f"duplicate X name {xname}")
        lab = df["Label"].astype(int).to_numpy() == 1
        pd.DataFrame({"timestamp": np.arange(len(df)), "value": df["Data"].astype(float)}).to_csv(out / f"{xname}.csv", index=False)
        events[xname] = [[int(a), int(c)] for a, c in runs(lab)]
        lists.setdefault(xd, []).append(xname)
    for xd in sorted(k for k in lists if k.startswith("TSBX_")):
        man["counts"][xd] = dict(signals=len(lists[xd]), events=sum(len(events[s]) for s in lists[xd]),
                                 windows=sum(nwin(len(pd.read_csv(out / f"{s}.csv"))) for s in lists[xd]))

def main(run, eva_list):
    run = pathlib.Path(run).resolve(); base = run / "e_expand"; out = base / "data" / "raw"; dl = base / "dl"
    out.mkdir(parents=True, exist_ok=True); dl.mkdir(parents=True, exist_ok=True)
    man = {"inputs": {}, "counts": {}, "flags": [], "excluded": {}}; lists, events = {}, {}
    # --- P: Yahoo A1/A2 ---
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=HF_REPO, repo_type="dataset", revision=HF_REV, local_dir=str(dl / "hf"),
                      allow_patterns=["A1Benchmark/real_*.csv", "A2Benchmark/synthetic_*.csv"])
    for d, sub, pre, n in (("YAHOOA1", "A1Benchmark", "real_", 67), ("YAHOOA2", "A2Benchmark", "synthetic_", 100)):
        names, ne, npts = [], 0, 0
        for k in range(1, n + 1):
            f = dl / "hf" / sub / f"{pre}{k}.csv"
            if not f.exists():
                fail(f"missing {f.name}")
            b = f.read_bytes(); man["inputs"][f"hf/{sub}/{f.name}"] = sha(b); df = pd.read_csv(io.BytesIO(b))
            tcol = "timestamp" if "timestamp" in df.columns else "timestamps"; acol = "is_anomaly" if "is_anomaly" in df.columns else "anomaly"
            ts = df[tcol].to_numpy()
            if not np.all(np.diff(ts) > 0):
                fail(f"{f.name} timestamps not increasing")
            name = f"{d}_{pre}{k}"; ev = [[int(ts[a]), int(ts[b_])] for a, b_ in runs(df[acol].astype(int).to_numpy() == 1)]
            pd.DataFrame({"timestamp": ts, "value": df["value"].astype(float)}).to_csv(out / f"{name}.csv", index=False)
            events[name] = ev; names.append(name); ne += len(ev); npts += len(df)
        lists[d] = names; man["counts"][d] = dict(signals=len(names), events=ne, points=npts)
    # --- P: NASA via Orion ---
    orion = run / "inputs" / "orion"
    meta = pd.read_csv(orion / "datasets.csv", header=None, names=["dataset", "files"])
    oan = pd.read_csv(orion / "anomalies.csv"); oan = dict(zip(oan["signal"], oan["events"].apply(ast.literal_eval)))
    for d in ("MSL", "SMAP"):
        sigs = list(ast.literal_eval(meta[meta["dataset"].str.strip() == d].iloc[0]["files"])); names, ne, npts = [], 0, 0
        for s in sigs:
            f = dl / "orion" / f"{s}.csv"; f.parent.mkdir(exist_ok=True)
            if not f.exists():
                urllib.request.urlretrieve(f"{BUCKET}/{s}.csv", f)
            b = f.read_bytes(); man["inputs"][f"orion/{s}.csv"] = sha(b); df = pd.read_csv(io.BytesIO(b))
            if list(df.columns) != ["timestamp", "value"] or s not in oan:
                fail(f"{s}: columns {list(df.columns)} label {s in oan}")
            name = f"{d}_{s}"; df.to_csv(out / f"{name}.csv", index=False)
            events[name] = [[int(e[0]), int(e[1])] for e in oan[s]]; names.append(name); ne += len(oan[s]); npts += len(df)
        lists[d] = names; man["counts"][d] = dict(signals=len(names), events=ne, points=npts)
    for d, exp in PAPER.items():
        for k, v in exp.items():
            if man["counts"][d][k] != v:
                man["flags"].append(f"{d} {k}: ours {man['counts'][d][k]} vs paper Table 4 {v}")
    if man["counts"]["YAHOOA1"]["signals"] != 67 or man["counts"]["YAHOOA2"]["signals"] != 100:
        fail("Yahoo signal counts")
    # --- X: TSB-AD-U (X members only) ---
    zp = dl / "TSB-AD-U.zip"
    if not zp.exists():  # Amendment 1: urllib received HTTP 403 from the host; use curl with its default client
        import subprocess
        subprocess.run(["curl", "-fsSL", "-o", str(zp), ZIP_URL], check=True)
    man["inputs"]["TSB-AD-U.zip"] = sha(zp.read_bytes())
    man["inputs"]["TSB-AD-U-Eva.csv"] = sha(pathlib.Path(eva_list).read_bytes())
    p_written = {s: sha((out / f"{s}.csv").read_bytes()) for d in lists for s in lists[d]}   # Amendment 2 guard
    prep_x(zp, eva_list, out, lists, events, man)
    for s, h in p_written.items():
        if sha((out / f"{s}.csv").read_bytes()) != h:
            fail(f"P file overwritten during X preparation: {s}")
    allnames = [s for d in lists for s in lists[d]]
    if len(allnames) != len(set(allnames)) or len(allnames) != len(events):
        fail(f"signal names not unique: {len(allnames)} listed, {len(set(allnames))} unique, {len(events)} labelled")

    with open(out / "datasets_multivariate.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        for d, sigs in lists.items():
            w.writerow([d, str(tuple(sigs))])
    with open(out / "anomalies.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["signal", "events"])
        for d, sigs in lists.items():
            for s in sigs:
                w.writerow([s, json.dumps(events[s])])
    man["windows_total"] = {g: sum(man["counts"][d].get("windows", 0) for d in man["counts"] if (d.startswith("TSBX_") == (g == "X"))) for g in ("X",)}
    (base / "data_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({"counts": man["counts"], "flags": man["flags"], "excluded": man["excluded"]}, indent=1)); print("EX_DATA_OK")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
