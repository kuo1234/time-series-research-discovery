"""G0.0 data acquisition + provenance checks for Issue #1 (R2-1 / G0).

Downloads ONLY what G0 needs into experiments/r2_duet_g0/data/ (git-ignored):
  1. MixBench-TS official archive data/coupled.tar.gz (31.5 MB) -> extract only
     coupled/bavaria_Donau.csv and coupled/bavaria_Iller.csv.
  2. From CausalRivers First_release product.zip (133 MB, NOT downloaded in full):
     HTTP byte-range reads of the zip central directory, then of three members:
       product/rivers_bavaria.p          (graph, 28 KB compressed)
       product/rivers_meta_bavaria.csv   (metadata, 17 KB compressed)
       product/rivers_ts_bavaria.csv     (60.3 MB compressed; streamed, CRC-checked,
                                           only the 15 needed station columns kept)
Existing files in data/ are reused when present (re-run is idempotent).
Writes results/data_manifest.json and results/g00_checks.json.
"""
import hashlib
import json
import pickle
import struct
import sys
import tarfile
import zlib
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
MB_URL = "https://anonymous.4open.science/api/repo/mixbench-ts-B027/file/data/coupled.tar.gz"
CR_URL = "https://github.com/CausalRivers/causalrivers/releases/download/First_release/product.zip"
CR_SIZE = 133228548
DONAU = [str(i) for i in range(138, 127, -1)]  # column order in MixBench file
ILLER = ["336", "335", "334", "333"]
WANT = [str(i) for i in range(128, 139)] + ["333", "334", "335", "336"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def zip_central_directory():
    r = requests.get(CR_URL, headers={"Range": f"bytes={CR_SIZE-65536}-{CR_SIZE-1}"}, timeout=60)
    assert r.status_code == 206, r.status_code
    b = r.content
    i = b.rfind(b"PK\x05\x06")
    cdsize, cdoff = struct.unpack("<II", b[i + 12:i + 20])
    cd = b[cdoff - (CR_SIZE - 65536):][:cdsize]
    ents, p = {}, 0
    while p < len(cd):
        f = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        name = cd[p + 46:p + 46 + f[10]].decode()
        ents[name] = dict(crc=f[7], csize=f[8], usize=f[9], lho=f[16], method=f[4])
        p += 46 + f[10] + f[11] + f[12]
    return ents


def member_data_start(e):
    h = requests.get(CR_URL, headers={"Range": f"bytes={e['lho']}-{e['lho']+429}"}, timeout=60).content
    fnl, el = struct.unpack("<HH", h[26:30])
    return e["lho"] + 30 + fnl + el


def fetch_small_member(e, out):
    s = member_data_start(e)
    d = requests.get(CR_URL, headers={"Range": f"bytes={s}-{s+e['csize']-1}"}, timeout=120).content
    raw = zlib.decompress(d, -15)
    assert len(raw) == e["usize"] and (zlib.crc32(raw) & 0xFFFFFFFF) == e["crc"]
    out.write_bytes(raw)


def stream_ts_member(e, out):
    s = member_data_start(e)
    dec, buf, header, rows, crc, n = zlib.decompressobj(-15), b"", None, [], 0, 0
    r = requests.get(CR_URL, headers={"Range": f"bytes={s}-{s+e['csize']-1}"}, stream=True, timeout=600)

    def eat(lines):
        nonlocal header, idx
        for ln in lines:
            if not ln:
                continue
            if header is None:
                header = ln.decode().split(",")
                idx = [header.index(w) for w in WANT]
                continue
            parts = ln.split(b",")
            rows.append([parts[0].decode()] + [parts[i].decode() for i in idx])

    idx = None
    for chunk in r.iter_content(1 << 20):
        o = dec.decompress(chunk)
        crc = zlib.crc32(o, crc); n += len(o); buf += o
        lines = buf.split(b"\n"); buf = lines.pop(); eat(lines)
    o = dec.flush(); crc = zlib.crc32(o, crc); n += len(o); buf += o
    eat(buf.split(b"\n"))
    assert n == e["usize"] and (crc & 0xFFFFFFFF) == e["crc"], "CRC/size mismatch"
    pd.DataFrame(rows, columns=["datetime"] + WANT).to_csv(out, index=False)
    return len(header)


def main():
    DATA.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    log = {"downloads": []}
    tgz = DATA / "coupled.tar.gz"
    if not tgz.exists():
        r = requests.get(MB_URL, timeout=600); r.raise_for_status(); tgz.write_bytes(r.content)
        log["downloads"].append({"url": MB_URL, "bytes": tgz.stat().st_size})
    with tarfile.open(tgz) as t:
        for m in ["coupled/bavaria_Donau.csv", "coupled/bavaria_Iller.csv"]:
            if not (DATA / m).exists():
                t.extract(m, DATA, filter="data")
    ents = zip_central_directory()
    g = DATA / "rivers_bavaria.p"; meta = DATA / "rivers_meta_bavaria.csv"
    ts = DATA / "causalrivers_bavaria_15cols_extract.csv"
    if not g.exists():
        fetch_small_member(ents["product/rivers_bavaria.p"], g)
    if not meta.exists():
        fetch_small_member(ents["product/rivers_meta_bavaria.csv"], meta)
    for p, k in [(g, "product/rivers_bavaria.p"), (meta, "product/rivers_meta_bavaria.csv")]:
        assert (zlib.crc32(p.read_bytes()) & 0xFFFFFFFF) == ents[k]["crc"], p
    if not ts.exists():
        stream_ts_member(ents["product/rivers_ts_bavaria.csv"], ts)
        log["downloads"].append({"url": CR_URL, "member": "product/rivers_ts_bavaria.csv",
                                 "bytes": ents["product/rivers_ts_bavaria.csv"]["csize"]})

    files = [tgz, DATA / "coupled/bavaria_Donau.csv", DATA / "coupled/bavaria_Iller.csv", g, meta, ts]
    manifest = {
        "mixbench_archive_url": MB_URL,
        "causalrivers_release_url": CR_URL,
        "causalrivers_zip_members_crc32": {k: hex(ents[k]["crc"]) for k in [
            "product/rivers_bavaria.p", "product/rivers_meta_bavaria.csv", "product/rivers_ts_bavaria.csv"]},
        "causalrivers_ts_member_bytes": {"compressed": ents["product/rivers_ts_bavaria.csv"]["csize"],
                                         "uncompressed": ents["product/rivers_ts_bavaria.csv"]["usize"]},
        "files": {str(p.relative_to(ROOT)): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files},
        "license": {"CausalRivers data": "Datenlizenz Deutschland Namensnennung 2.0 (dl-de/by-2-0) per CausalRivers README; repo code has no license file",
                    "MixBench-TS archive": "anonymous review repo; no explicit license file found; data re-distributed from CausalRivers"},
        "this_run_downloads": log["downloads"],
    }

    # ---------------- G0.0 checks ----------------
    G = pickle.load(open(g, "rb"))
    md = pd.read_csv(meta)
    raw = pd.read_csv(ts, parse_dates=["datetime"]).set_index("datetime")
    checks = {"graph": {"directed": G.is_directed(), "n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges()}}
    for name, cols, river in [("Bavaria-Donau", DONAU, "Donau"), ("Bavaria-Iller", ILLER, "Iller")]:
        f = DATA / f"coupled/bavaria_{river}.csv"
        m = pd.read_csv(f, parse_dates=["date"]).set_index("date")
        assert list(m.columns) == cols
        ids = [int(c) for c in cols]
        sub = G.subgraph(ids)
        und = nx.Graph(sub.to_undirected())
        n_pairs = len(ids) * (len(ids) - 1) // 2
        dt = m.index.to_series().diff().dropna().unique()
        r = raw.loc[m.index, cols]
        ok = raw[cols].notna().all(axis=1).values
        runs, s0 = [], None
        for k, v in enumerate(ok):
            if v and s0 is None: s0 = k
            if (not v) and s0 is not None: runs.append((k - s0, s0)); s0 = None
        if s0 is not None: runs.append((len(ok) - s0, s0))
        runs.sort(reverse=True)
        # hop distance on undirected skeleton of FULL graph restricted to subset nodes
        hop = dict(nx.all_pairs_shortest_path_length(und))
        checks[name] = {
            "file": str(f.relative_to(ROOT)), "shape": list(m.shape),
            "start": str(m.index.min()), "end": str(m.index.max()),
            "sampling_intervals": [str(x) for x in dt], "n_nan": int(m.isna().sum().sum()),
            "all_ids_in_graph": all(i in G for i in ids),
            "station_meta": md[md.ID.isin(ids)][["ID", "R", "X", "Y", "H", "original_id"]].to_dict("records"),
            "induced_directed_edges": sorted([list(e) for e in sub.edges()]),
            "n_undirected_pairs": n_pairs, "n_positive_pairs": und.number_of_edges(),
            "n_negative_pairs": n_pairs - und.number_of_edges(),
            "metric_defined": 0 < und.number_of_edges() < n_pairs,
            "induced_subgraph_is_single_path": nx.is_connected(und) and max(dict(und.degree()).values()) <= 2,
            "negatives_are_all_indirectly_connected_in_subgraph": all(
                hop[a].get(b, None) is not None for a in ids for b in ids if a != b),
            "hop_distance_counts_neg": pd.Series([hop[a][b] for i, a in enumerate(ids) for b in ids[i + 1:]
                                                  if hop[a][b] > 1]).value_counts().sort_index().to_dict(),
            "values_vs_causalrivers_raw": {
                "rows_aligned": int(len(r)), "raw_nan_in_segment": int(r.isna().sum().sum()),
                "max_abs_diff": float(np.nanmax(np.abs(m[cols].values - r.values))),
                "frac_equal_atol1e-4": float(np.mean(np.isclose(m[cols].values, r.values, rtol=0, atol=1e-4)))},
            "raw_range": [str(raw.index.min()), str(raw.index.max())],
            "segment_is_longest_nan_free_run_of_these_ids": runs[0][0] == len(m) and raw.index[runs[0][1]] == m.index.min(),
            "top3_nan_free_runs": [[int(L), str(raw.index[s])] for L, s in runs[:3]],
        }
    status = "PASS" if all(checks[n]["metric_defined"] and checks[n]["values_vs_causalrivers_raw"]["frac_equal_atol1e-4"] == 1.0
                           and checks[n]["all_ids_in_graph"] for n in ["Bavaria-Donau", "Bavaria-Iller"]) else "DATA_BLOCKED"
    checks["G00_status"] = status
    json.dump(manifest, open(RES / "data_manifest.json", "w"), indent=2, default=str)
    json.dump(checks, open(RES / "g00_checks.json", "w"), indent=2, default=str)
    print("G0.0:", status)
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
