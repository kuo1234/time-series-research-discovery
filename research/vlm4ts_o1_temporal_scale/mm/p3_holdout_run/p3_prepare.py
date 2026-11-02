"""P3 data preparation (label-free). Reads ONLY the Data column of the P0-frozen UCR/WSD series from TSB-AD-U.zip via the
private oid map, verifies sha256(Data float64) == P0 sha_raw, applies the sealed cost policy (n_windows <= 4000), and writes
upstream-layout CSVs named <family>_<oid> (no label token anywhere). NO anomalies.csv is written.
Usage: python p3_prepare.py <ZIP> <FROZEN_LIST_CSV> <PRIVATE_MAP_CSV> <E>"""
import sys, csv, json, hashlib, zipfile, pathlib, numpy as np, pandas as pd
ZP, FL, PM, E = sys.argv[1:5]; E = pathlib.Path(E).resolve(); raw = E / "data" / "raw"; raw.mkdir(parents=True, exist_ok=True)
WCAP = 4000; NCH = {"UCR": 8, "WSD": 4}
fl = pd.read_csv(FL); pm = dict(pd.read_csv(PM).values)
z = zipfile.ZipFile(ZP); names = {pathlib.PurePosixPath(n).name: n for n in z.namelist()}
keep = fl[fl.n_windows <= WCAP].sort_values(["family", "oid"]).reset_index(drop=True)
dropped = fl[fl.n_windows > WCAP][["oid", "family", "n_windows"]].to_dict(orient="records")
lists, jobs, bad = {}, [], []
for fam, g in keep.groupby("family"):
    for k, r in enumerate(g.itertuples()):
        with z.open(names[pm[r.oid]]) as f:
            d = pd.read_csv(f, usecols=["Data"])["Data"].to_numpy(dtype=np.float64)
        if hashlib.sha256(d.tobytes()).hexdigest() != r.sha_raw:
            bad.append(r.oid); continue
        name = f"{fam}_{r.oid}"; ds = f"HOLD_{fam}_c{k % NCH[fam]}"
        pd.DataFrame({"timestamp": np.arange(len(d)), "value": d}).to_csv(raw / f"{name}.csv", index=False)
        lists.setdefault(ds, []).append(name); jobs.append([ds, name])
if bad:
    print("P3_INTEGRITY_STOP", bad); sys.exit(3)
with open(raw / "datasets_multivariate.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    for d, v in sorted(lists.items()):
        w.writerow([d, str(tuple(v))])
(E / "jobs.json").write_text(json.dumps(jobs))
meta = dict(n=len(jobs), by_family=keep.family.value_counts().to_dict(), windows=int(keep.n_windows.sum()),
            dropped_cost_policy=dropped, datasets=sorted(lists))
(E / "prepare.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta))
