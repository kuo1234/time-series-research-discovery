"""E-ENC Z preparation (E_ENC_PROTOCOL.md section 2). Same logic as the tested e_expand ex_prepare.prep_x (Amendment 2
version), applied to the 7 reserved Z families of TSB-AD-U-Eva; names Z_<file stem>, datasets TSBZ_<family>.
Reads the TSB-AD-U.zip already downloaded by E-EXPAND (SHA-256 recorded and compared). Length-only exclusion: T < 480;
if the total w240/step-60 windows exceed 150,000 the longest Z series are dropped one by one (before labels are read).
Usage: python ee_prepare.py <RUN> <TSB_AD_U_EVA_LIST_CSV>
"""
import csv, hashlib, io, json, pathlib, sys, zipfile
import numpy as np, pandas as pd

Z_FAMILIES = ["Daphnet", "Exathlon", "LTDB", "MITDB", "NEK", "SVDB", "TODS"]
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
    print("EE_DATA_MISMATCH:", msg); sys.exit(3)

def main(run, eva_list):
    run = pathlib.Path(run).resolve(); base = run / "e_enc"; out = base / "data" / "raw"; out.mkdir(parents=True, exist_ok=True)
    zp = run / "e_expand" / "dl" / "TSB-AD-U.zip"
    man = {"inputs": {"TSB-AD-U.zip": sha(zp.read_bytes()), "TSB-AD-U-Eva.csv": sha(pathlib.Path(eva_list).read_bytes())},
           "counts": {}, "excluded": {}}
    prev = json.loads((run / "e_expand" / "data_manifest.json").read_text())["inputs"]["TSB-AD-U.zip"]
    if prev != man["inputs"]["TSB-AD-U.zip"]:
        fail("zip SHA differs from E-EXPAND")
    eva = pd.read_csv(eva_list).iloc[:, 0].tolist()
    want = {f: f.split("_")[1] for f in eva if f.split("_")[1] in Z_FAMILIES}
    zf = zipfile.ZipFile(zp); members = {pathlib.PurePosixPath(m).name: m for m in zf.namelist() if m.endswith(".csv")}
    miss = [f for f in want if f not in members]
    if miss:
        fail(f"Z files missing: {miss[:5]}")
    tmp = {}
    for f, fam in sorted(want.items()):
        b = zf.read(members[f]); man["inputs"][f"tsbadu/{f}"] = sha(b)
        tmp[f] = (fam, len(pd.read_csv(io.BytesIO(b), usecols=["Data"])["Data"].dropna()), b)
    keep = {f: v for f, v in tmp.items() if v[1] >= MIN_T}
    man["excluded"]["T<480"] = sorted(f for f in tmp if f not in keep); dropped = []
    while sum(nwin(v[1]) for v in keep.values()) > CAP:
        f = max(keep, key=lambda k: keep[k][1]); dropped.append([f, keep[f][1]]); keep.pop(f)
    man["excluded"]["window_cap"] = dropped
    lists, events = {}, {}
    for f, (fam, T, b) in sorted(keep.items()):
        zname = "Z_" + pathlib.Path(f).stem
        zd = "TSBZ_" + fam
        df = pd.read_csv(io.BytesIO(b)).dropna().reset_index(drop=True)
        if zname in events or (out / f"{zname}.csv").exists():
            fail(f"duplicate Z name {zname}")
        lab = df["Label"].astype(int).to_numpy() == 1
        pd.DataFrame({"timestamp": np.arange(len(df)), "value": df["Data"].astype(float)}).to_csv(out / f"{zname}.csv", index=False)
        events[zname] = [[int(a), int(c)] for a, c in runs(lab)]
        lists.setdefault(zd, []).append(zname)
    names = [s for d in lists for s in lists[d]]
    if len(names) != len(set(names)) or len(names) != len(events):
        fail("names not unique")
    for zd in sorted(lists):
        man["counts"][zd] = dict(signals=len(lists[zd]), events=sum(len(events[s]) for s in lists[zd]),
                                 windows=sum(nwin(len(pd.read_csv(out / f"{s}.csv"))) for s in lists[zd]))
    with open(out / "datasets_multivariate.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        for d, sigs in lists.items():
            w.writerow([d, str(tuple(sigs))])
    with open(out / "anomalies.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["signal", "events"])
        for d, sigs in lists.items():
            for s in sigs:
                w.writerow([s, json.dumps(events[s])])
    man["windows_total"] = sum(v["windows"] for v in man["counts"].values())
    (base / "data_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({"counts": man["counts"], "excluded": man["excluded"], "windows_total": man["windows_total"]}, indent=1))
    print("EE_DATA_OK")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
