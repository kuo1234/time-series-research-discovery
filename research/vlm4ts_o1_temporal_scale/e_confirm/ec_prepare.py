"""E-CONFIRM data preparation (E_CONFIRM_PROTOCOL.md section 2). Runs on the private host only.
A4: reuses e_align_prepare_a4.main unchanged (official HF release, pinned commit, 100 signals / 835 events).
NABU: realAWSCloudwatch / realTraffic / realTweets signal CSVs from the Orion public bucket (one file per signal),
labels from the Orion anomalies.csv already stored by Phase R (RUN/inputs/orion). Writes RUN/e_confirm/data/raw with
the upstream metadata files (datasets_multivariate.csv, anomalies.csv) and a SHA-256 manifest. Exit 3 = EC_DATA_MISMATCH.
Usage: python ec_prepare.py <RUN> <SCRIPTS_DIR>
"""
import ast, csv, hashlib, json, pathlib, shutil, sys, urllib.request
import pandas as pd

BUCKET = "https://sintel-orion.s3.us-east-2.amazonaws.com"
NABU = {"realAWSCloudwatch": 17, "realTraffic": 7, "realTweets": 10}

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def fail(msg):
    print("EC_DATA_MISMATCH:", msg); sys.exit(3)

def main(run, scripts):
    run = pathlib.Path(run).resolve(); sys.path.insert(0, str(pathlib.Path(scripts).resolve()))
    import e_align_prepare_a4 as a4
    try:
        a4.main(str(run))
    except SystemExit as e:
        if e.code not in (0, None):
            fail(f"A4 prepare exit {e.code}")
    base = run / "e_confirm"; dl = base / "orion_dl"; out = base / "data" / "raw"
    dl.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    man = {"orion_bucket": BUCKET, "inputs": {}, "outputs": {}, "counts": {}}
    a4raw = run / "e_align_a4" / "data" / "raw"
    a4an = pd.read_csv(a4raw / "anomalies.csv"); events = dict(zip(a4an["signal"], a4an["events"].apply(ast.literal_eval)))
    lists = {"YAHOOA4": [f"A4Benchmark-TS{k}" for k in range(1, 101)]}
    for s in lists["YAHOOA4"]:
        shutil.copyfile(a4raw / f"{s}.csv", out / f"{s}.csv")
    man["counts"]["YAHOOA4"] = {"signals": 100, "events": sum(len(events[s]) for s in lists["YAHOOA4"])}
    orion = run / "inputs" / "orion"
    meta = pd.read_csv(orion / "datasets.csv", header=None, names=["dataset", "files"])
    oan = pd.read_csv(orion / "anomalies.csv"); oan = dict(zip(oan["signal"], oan["events"].apply(ast.literal_eval)))
    man["inputs"]["orion/datasets.csv"] = sha(orion / "datasets.csv"); man["inputs"]["orion/anomalies.csv"] = sha(orion / "anomalies.csv")
    for d, nexp in NABU.items():
        row = meta[meta["dataset"].str.strip() == d]
        if row.empty:
            fail(f"{d} missing from Orion datasets.csv")
        sigs = list(ast.literal_eval(row.iloc[0]["files"]))
        if len(sigs) != nexp:
            fail(f"{d}: {len(sigs)} signals, expected {nexp}")
        ne = 0
        for s in sigs:
            f = dl / f"{s}.csv"
            if not f.exists():
                urllib.request.urlretrieve(f"{BUCKET}/{s}.csv", f)
            df = pd.read_csv(f)
            if list(df.columns[:2]) != ["timestamp", "value"] or s not in oan:
                fail(f"{s}: columns {list(df.columns)} / label present {s in oan}")
            man["inputs"][f"orion/{s}.csv"] = sha(f)
            df[["timestamp", "value"]].to_csv(out / f"{s}.csv", index=False)
            events[s] = [[int(e[0]), int(e[1])] for e in oan[s]]; ne += len(oan[s])
        lists[d] = sigs; man["counts"][d] = {"signals": len(sigs), "events": ne}
    if man["counts"]["YAHOOA4"]["events"] != 835:
        fail(f"A4 events {man['counts']['YAHOOA4']}")
    with open(out / "datasets_multivariate.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        for d, sigs in lists.items():
            w.writerow([d, str(tuple(sigs))])
    with open(out / "anomalies.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["signal", "events"])
        for d, sigs in lists.items():
            for s in sigs:
                w.writerow([s, json.dumps(events[s])])
    for f in sorted(out.glob("*.csv")):
        man["outputs"][f.name] = sha(f)
    (base / "data_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["counts"])); print("EC_DATA_OK")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
