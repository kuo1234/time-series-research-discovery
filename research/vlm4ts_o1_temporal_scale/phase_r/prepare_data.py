"""Phase R (Amendment 1) data preparation -> <checkout>/data/raw (the upstream default data_dir).

Yahoo A3: official Yahoo Research release on Hugging Face (YahooResearch/ydata-labeled-time-series-anomalies-v1_0),
files A3Benchmark/A3Benchmark-TS{1..100}.csv. Each file must have a time column ('timestamps' or 'timestamp'),
'value' and 'anomaly'. Output signal CSV = (timestamp, value); events = maximal runs of consecutive rows with
anomaly == 1, written as [first_timestamp, last_timestamp] (Orion anomalies.csv convention).
NAB artificialWithAnomaly / realAdExchange: Orion public bucket signal CSVs + their anomalies.csv rows.
Writes datasets_multivariate.csv (B4) and data_manifest.json (SHA-256 of every input and output, counts).
Exit code 3 = R_DATA_OR_LICENSE_BLOCKED (count or schema mismatch). Raw data never leaves the private run dir.
Usage: python prepare_data.py <yahoo_dir> <orion_dir> <out_data_raw> <manifest.json> <hf_commit_sha>
"""
import ast, csv, hashlib, json, pathlib, sys
import numpy as np
import pandas as pd

EXPECT = {"YAHOOA3": dict(signals=100, events=939, anomaly_points=943, points=168000),
          "artificialWithAnomaly": dict(signals=6, events=6),
          "realAdExchange": dict(signals=5, events=11)}

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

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

def block(msg):
    print("R_DATA_OR_LICENSE_BLOCKED:", msg); sys.exit(3)

def main(ydir, odir, out, manifest_path, hf_sha):
    ydir, odir, out = pathlib.Path(ydir), pathlib.Path(odir), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    man = {"hf_dataset": "YahooResearch/ydata-labeled-time-series-anomalies-v1_0", "hf_commit": hf_sha,
           "orion_bucket": "https://sintel-orion.s3.us-east-2.amazonaws.com", "inputs": {}, "outputs": {}, "counts": {}}
    events_all, lists = {}, {}
    # --- Yahoo A3 (official HF) ---
    names, n_ev, n_pts, n_tot = [], 0, 0, 0
    for k in range(1, 101):
        name = f"A3Benchmark-TS{k}"; f = ydir / f"{name}.csv"
        if not f.exists():
            block(f"missing {f.name}")
        man["inputs"][f"yahoo/{f.name}"] = sha(f)
        df = pd.read_csv(f)
        tcol = "timestamps" if "timestamps" in df.columns else ("timestamp" if "timestamp" in df.columns else None)
        if tcol is None or "value" not in df.columns or "anomaly" not in df.columns:
            block(f"{f.name}: unexpected columns {list(df.columns)}")
        ts = df[tcol].to_numpy()
        if not np.all(np.diff(ts) > 0):
            block(f"{f.name}: timestamps not strictly increasing")
        flag = df["anomaly"].astype(int).to_numpy() == 1
        ev = [[int(ts[a]), int(ts[b])] for a, b in runs(flag)]
        pd.DataFrame({"timestamp": ts, "value": df["value"].astype(float)}).to_csv(out / f"{name}.csv", index=False)
        events_all[name] = ev; names.append(name)
        n_ev += len(ev); n_pts += int(flag.sum()); n_tot += len(df)
    lists["YAHOOA3"] = names
    man["counts"]["YAHOOA3"] = dict(signals=len(names), events=n_ev, anomaly_points=n_pts, points=n_tot,
                                    signals_without_events=sum(1 for s in names if not events_all[s]))
    # --- NAB via Orion bucket ---
    man["inputs"]["orion/datasets.csv"] = sha(odir / "datasets.csv")
    man["inputs"]["orion/anomalies.csv"] = sha(odir / "anomalies.csv")
    meta = pd.read_csv(odir / "datasets.csv", header=None, names=["dataset", "files"])
    oan = pd.read_csv(odir / "anomalies.csv")
    oan = dict(zip(oan["signal"], oan["events"].apply(ast.literal_eval)))
    for d in ["artificialWithAnomaly", "realAdExchange"]:
        row = meta[meta["dataset"].str.strip() == d]
        if row.empty:
            block(f"{d} not in Orion datasets.csv")
        sigs = list(ast.literal_eval(row.iloc[0]["files"])); ne = 0
        for s in sigs:
            f = odir / f"{s}.csv"
            if not f.exists() or s not in oan:
                block(f"{d}/{s}: signal or label missing")
            man["inputs"][f"orion/{f.name}"] = sha(f)
            df = pd.read_csv(f)
            if list(df.columns[:2]) != ["timestamp", "value"]:
                block(f"{s}: unexpected columns {list(df.columns)}")
            df[["timestamp", "value"]].to_csv(out / f"{s}.csv", index=False)
            events_all[s] = [[int(e[0]), int(e[1])] for e in oan[s]]; ne += len(oan[s])
        lists[d] = sigs
        man["counts"][d] = dict(signals=len(sigs), events=ne)
    # --- metadata files read by the upstream CLIs ---
    with open(out / "datasets_multivariate.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        for d, sigs in lists.items():
            w.writerow([d, str(tuple(sigs))])
    with open(out / "anomalies.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["signal", "events"])
        for s, ev in events_all.items():
            w.writerow([s, json.dumps(ev)])
    for f in sorted(out.glob("*.csv")):
        man["outputs"][f.name] = sha(f)
    bad = {d: {k: (man["counts"][d][k], v) for k, v in e.items() if man["counts"][d][k] != v} for d, e in EXPECT.items()}
    bad = {d: v for d, v in bad.items() if v}
    if man["counts"]["YAHOOA3"]["signals_without_events"]:
        bad["YAHOOA3_signals_without_events"] = man["counts"]["YAHOOA3"]["signals_without_events"]
    man["count_check"] = "PASS" if not bad else {"FAIL": bad}
    pathlib.Path(manifest_path).write_text(json.dumps(man, indent=2))
    print(json.dumps(man["counts"]), man["count_check"])
    if bad:
        block(f"counts differ from paper Table 4: {bad}")
    print("DATA_OK")

if __name__ == "__main__":
    main(*sys.argv[1:6])
