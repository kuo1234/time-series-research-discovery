"""S0 data acquisition + source/split checks (Issue #3). Writes results/data_checks.json.
Reuses the G0 MixBench archive when present (experiments/r2_duet_g0/data/coupled.tar.gz on the
G0 branch working tree), otherwise downloads it. ETTh1 comes from the ETDataset GitHub repo.
Data files stay in data/ (git-ignored)."""
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / "data", ROOT / "results"
MB_URL = "https://anonymous.4open.science/api/repo/mixbench-ts-B027/file/data/coupled.tar.gz"
MB_SHA = "eff8201992aebb8aa8090b285e16fcf00645845184dc88dd51106cca07492cfa"  # recorded in G0
DONAU_SHA = "d22b250b366dece5f9e974db4dcb98869ec0d601e90e585052dcc89ab890ab20"  # G0-verified
ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
G0_ARCHIVE = ROOT.parent / "r2_duet_g0" / "data" / "coupled.tar.gz"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    DATA.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    tgz = DATA / "coupled.tar.gz"
    src = "existing"
    if not tgz.exists():
        if G0_ARCHIVE.exists():
            shutil.copy(G0_ARCHIVE, tgz); src = "copied from G0 working tree"
        else:
            r = requests.get(MB_URL, timeout=600); r.raise_for_status(); tgz.write_bytes(r.content); src = MB_URL
    checks = {"mixbench_archive": {"source": src, "sha256": sha(tgz), "matches_G0_record": sha(tgz) == MB_SHA}}
    with tarfile.open(tgz) as t:
        for m in ["coupled/bavaria_Donau.csv", "coupled/CzeLan.csv"]:
            if not (DATA / m).exists():
                t.extract(m, DATA, filter="data")
    ett = DATA / "ETTh1.csv"
    if not ett.exists():
        r = requests.get(ETT_URL, timeout=120); r.raise_for_status(); ett.write_bytes(r.content)

    # Bavaria-Donau
    p = DATA / "coupled/bavaria_Donau.csv"
    d = pd.read_csv(p, parse_dates=["date"])
    dt = d.date.diff().dropna().unique()
    checks["Bavaria-Donau"] = {"sha256": sha(p), "matches_G0_verified_file": sha(p) == DONAU_SHA,
                               "shape": [len(d), d.shape[1] - 1], "intervals": [str(x) for x in dt],
                               "n_nan": int(d.isna().sum().sum()),
                               "split_rows": {"train": int(0.7 * len(d)), "test": int(0.2 * len(d)),
                                              "val": len(d) - int(0.7 * len(d)) - int(0.2 * len(d))}}
    # CzeLan (long format -> MixBench Dataset_LongCSV semantics)
    p = DATA / "coupled/CzeLan.csv"
    L = pd.read_csv(p)
    w = L.pivot_table(index="date", columns="cols", values="data", aggfunc="mean")
    idx = pd.to_datetime(w.index)
    dt = pd.Series(idx).diff().dropna().unique()
    n = len(w)
    checks["CzeLan"] = {"sha256": sha(p), "long_rows": len(L), "n_channels": int(L.cols.nunique()),
                        "channels": sorted(L.cols.unique().tolist()), "wide_shape": list(w.shape),
                        "intervals": [str(x) for x in dt], "duplicate_date_col": int(L.duplicated(["date", "cols"]).sum()),
                        "nan_before_ffill": int(w.isna().sum().sum()), "start": str(idx.min()), "end": str(idx.max()),
                        "index_sorted_chronologically": bool(idx.is_monotonic_increasing),
                        "tfb_paper_metadata_match": {"rows": n == 19934, "channels": w.shape[1] == 11,
                                                     "interval_30min": [str(x) for x in dt] == ["0 days 00:30:00"]},
                        "split_rows": {"train": int(0.7 * n), "test": int(0.2 * n), "val": n - int(0.7 * n) - int(0.2 * n)},
                        "value_level_check_vs_TFB_bundle": "not performed (bulk Google-Drive download outside S0 scope)"}
    e = pd.read_csv(ett, parse_dates=["date"])
    checks["ETTh1"] = {"sha256": sha(ett), "shape": [len(e), e.shape[1] - 1], "n_nan": int(e.isna().sum().sum()),
                       "intervals": [str(x) for x in e.date.diff().dropna().unique()],
                       "split_rows": {"train": [0, 8640], "val": [8640, 11520], "test": [11520, 14400]},
                       "rows_ge_14400": len(e) >= 14400}
    ok = (checks["mixbench_archive"]["matches_G0_record"] and checks["Bavaria-Donau"]["matches_G0_verified_file"]
          and checks["Bavaria-Donau"]["n_nan"] == 0 and checks["Bavaria-Donau"]["intervals"] == ["0 days 00:15:00"])
    okc = all(checks["CzeLan"]["tfb_paper_metadata_match"].values()) and checks["CzeLan"]["duplicate_date_col"] == 0 \
        and checks["CzeLan"]["index_sorted_chronologically"]
    checks["status"] = {"Bavaria-Donau": "VERIFIED" if ok else "S0_DATA_BLOCKED",
                        "CzeLan": "VERIFIED_METADATA_LEVEL" if okc else "S0_DATA_BLOCKED",
                        "ETTh1": "OK" if checks["ETTh1"]["rows_ge_14400"] else "S0_DATA_BLOCKED"}
    json.dump(checks, open(RES / "data_checks.json", "w"), indent=2)
    print(json.dumps(checks["status"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
