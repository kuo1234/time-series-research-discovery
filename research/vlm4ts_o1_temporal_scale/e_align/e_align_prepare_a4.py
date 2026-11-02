"""E-ALIGN A4 replication data prep (runs ONLY if the A3 verdict is MATERIAL or MINOR; E_ALIGN_PROTOCOL.md section 5).
Source: official Yahoo Research release on Hugging Face, YahooResearch/ydata-labeled-time-series-anomalies-v1_0 at the
same pinned commit as Phase R (02e73028fe7a5fe9253585115bcbace6acbc2db5), files A4Benchmark/A4Benchmark-TS{1..100}.csv,
fetched on the private host with the owner's existing HF login. Conversion rule = Phase R B5: events are maximal runs of
rows with anomaly == 1 (the `changepoint` column is NOT an anomaly label), written as [first_ts, last_ts].
Expected 100 signals / 835 events (VLM4TS paper Table 4); a mismatch is A4_DATA_MISMATCH (exit 3) and A4 is not used.
Raw data and labels stay in RUN/e_align_a4 (never committed). Writes a private manifest with SHA-256 of every file.
Usage: python e_align_prepare_a4.py <RUN>
"""
import hashlib, json, pathlib, sys
import numpy as np, pandas as pd
from huggingface_hub import snapshot_download

REPO = "YahooResearch/ydata-labeled-time-series-anomalies-v1_0"; REV = "02e73028fe7a5fe9253585115bcbace6acbc2db5"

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

def main(run):
    base = pathlib.Path(run).resolve() / "e_align_a4"; raw = base / "hf"; out = base / "data" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=REPO, repo_type="dataset", revision=REV, local_dir=str(raw),
                      allow_patterns=[f"A4Benchmark/A4Benchmark-TS{k}.csv" for k in range(1, 101)])
    man, rows, names, n_ev = {"hf_dataset": REPO, "hf_commit": REV, "inputs": {}, "outputs": {}}, [], [], 0
    for k in range(1, 101):
        name = f"A4Benchmark-TS{k}"; f = raw / "A4Benchmark" / f"{name}.csv"
        if not f.exists():
            print("A4_DATA_MISMATCH missing", f.name); sys.exit(3)
        man["inputs"][f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        df = pd.read_csv(f); tcol = "timestamps" if "timestamps" in df.columns else "timestamp"
        if tcol not in df.columns or "value" not in df.columns or "anomaly" not in df.columns:
            print("A4_DATA_MISMATCH columns", f.name, list(df.columns)); sys.exit(3)
        ts = df[tcol].to_numpy()
        if not np.all(np.diff(ts) > 0):
            print("A4_DATA_MISMATCH non-increasing timestamps", f.name); sys.exit(3)
        ev = [[int(ts[a]), int(ts[b])] for a, b in runs(df["anomaly"].astype(int).to_numpy() == 1)]
        n_ev += len(ev); names.append(name); rows.append({"signal": name, "events": str(ev)})
        o = out / f"{name}.csv"; pd.DataFrame({"timestamp": ts, "value": df["value"].astype(float)}).to_csv(o, index=False)
        man["outputs"][o.name] = hashlib.sha256(o.read_bytes()).hexdigest()
    pd.DataFrame(rows).to_csv(out / "anomalies.csv", index=False)
    (out / "datasets_multivariate.csv").write_text(f'YAHOOA4,"{names}"\n')
    man["counts"] = {"signals": len(names), "events": n_ev}
    (base / "a4_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["counts"]))
    if len(names) != 100 or n_ev != 835:
        print("A4_DATA_MISMATCH counts", man["counts"]); sys.exit(3)
    print("A4_DATA_OK")

if __name__ == "__main__":
    main(sys.argv[1])
