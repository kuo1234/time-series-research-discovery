"""PAPER11-C label-free manifest (pre-seal). Byte hashes only for label files (anomalies.csv); never parses label content.
Records per series: benchmark, T (row count of the value csv), n windows from the image header, min|V|, #queries |V|<3,
sha256 of value csv / line image / saved ViT npz / reuse token+vector, and a label-blind duplicate check (sha of the value column).
Usage: python3 p11_manifest.py <RUN> <OUT> <mg0_vectors_manifest.json> <mmd token_manifest.json>"""
import json, pathlib, sys, collections
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
RUN, OUT, VMAN, TMAN = (pathlib.Path(a).resolve() for a in sys.argv[1:5]); OUT.mkdir(parents=True, exist_ok=True)
vman = json.load(open(VMAN)); tman = json.load(open(TMAN)); rows = []; label_files = {}
for b in pc.BENCH:
    for f in pc.members(RUN, b):
        p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x)
        n = int(np.load(p["img"], mmap_mode="r").shape[0]); V = [len(v) for v in pc.vsets(n)]
        an = p["data"] / "anomalies.csv"; label_files[str(an)] = pc.sha(an)
        key = f"{p['G']}/{f}"
        r = dict(benchmark=b, source=pc.SOURCE[b], group=p["G"], series=f, T=T, n_win=n, n_win_expected=pc.nwin(T), finite=bool(np.isfinite(x).all()),
                 min_V=min(V), q_V_lt3=sum(v < 3 for v in V), value_csv_sha=pc.sha(p["data"] / f"{f}.csv"), img_sha=pc.sha(p["img"]),
                 vit_npz_sha=pc.sha(p["vit"]), value_sha=__import__("hashlib").sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
                 reuse=b in pc.REUSE, mg0_vector_sha=vman.get(key) if b in pc.REUSE else None, token_sha=tman.get(key) if b in pc.REUSE else None)
        rows.append(r)
M = pd.DataFrame(rows); dup = M.groupby("value_sha").series.apply(list); dups = [v for v in dup if len(v) > 1]
M.to_csv(OUT / "p11_series_manifest.csv", index=False)
summ = dict(n_series=len(M), per_benchmark=M.groupby("benchmark").agg(series=("series", "size"), windows=("n_win", "sum")).to_dict("index"),
            windows_total=int(M.n_win.sum()), reuse_series=int(M.reuse.sum()), reuse_windows=int(M[M.reuse].n_win.sum()),
            new_series=int((~M.reuse).sum()), new_windows=int(M[~M.reuse].n_win.sum()), n_win_mismatch=int((M.n_win != M.n_win_expected).sum()),
            nonfinite=int((~M.finite).sum()), series_with_V_lt3=M[M.q_V_lt3 > 0][["benchmark", "series", "n_win", "q_V_lt3"]].to_dict("records"),
            reuse_missing_vector=int(M[M.reuse].mg0_vector_sha.isna().sum()), reuse_missing_token=int(M[M.reuse].token_sha.isna().sum()),
            duplicate_value_groups=dups, label_files_sha256=label_files)
json.dump(summ, open(OUT / "p11_manifest_summary.json", "w"), indent=1)
print(json.dumps({k: summ[k] for k in ("n_series", "windows_total", "reuse_series", "reuse_windows", "new_series", "new_windows", "n_win_mismatch", "nonfinite", "reuse_missing_vector", "reuse_missing_token")}))
print("V_lt3", summ["series_with_V_lt3"]); print("dups", dups)
