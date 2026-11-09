"""PAPER11-C shared set definitions (PAPER11_C_BENCH_PROTOCOL_v1.md). Label-free. Imports the sealed ec_sets / ex_sets unchanged."""
import hashlib, pathlib, sys
import numpy as np
W, S, OVL = 240, 60, 3
# benchmark -> (source group used by the sealed set module, dataset name inside it)
BENCH = {"NAB_Art": ("ec", "NABDEV", "artificialWithAnomaly"), "NAB_AdEx": ("ec", "NABDEV", "realAdExchange"),
         "NAB_AWS": ("ec", "NABU", "realAWSCloudwatch"), "NAB_Traffic": ("ec", "NABU", "realTraffic"), "NAB_Tweets": ("ec", "NABU", "realTweets"),
         "MSL": ("ex", "P", "MSL"), "SMAP": ("ex", "P", "SMAP"), "A1": ("ex", "P", "YAHOOA1"), "A2": ("ex", "P", "YAHOOA2"),
         "A3": ("ec", "A3", "YAHOOA3"), "A4": ("ec", "A4", "YAHOOA4")}
SOURCE = {b: ("NAB" if b.startswith("NAB") else "NASA" if b in ("MSL", "SMAP") else "Yahoo") for b in BENCH}
REUSE = ("NAB_Art", "NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets", "A3")      # tokens + M-G0 vectors exist (C already observed)
NEW = ("MSL", "SMAP", "A1", "A2", "A4")                                              # S1: C never computed
REAL_ONLY = ("NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets", "MSL", "SMAP", "A1")
def sets(run):
    run = pathlib.Path(run); sys.path.insert(0, str(run / "e_confirm_scripts")); import ec_sets
    sys.path.insert(0, str(run / "e_expand_scripts")); import ex_sets
    return ec_sets, ex_sets
def members(run, b):
    ec_sets, ex_sets = sets(run); kind, G, ds = BENCH[b]
    mod = ec_sets if kind == "ec" else ex_sets
    return [f for d, f in mod.members(run, G) if d == ds]
def paths(run, b, f):
    run = pathlib.Path(run); ec_sets, ex_sets = sets(run); kind, G, ds = BENCH[b]
    if kind == "ec":
        base = run / "VLM4TS" if G in ("A3", "NABDEV") else run / "e_confirm" / "VLM4TS"
        return dict(img=base / "results" / ds / f / f"{f}_line_img.npy", data=ec_sets.data_dir(run, G), vit=ec_sets.vit_score_path(run, G, f), G=G)
    return dict(img=run / "e_expand" / "VLM4TS" / "results" / ds / f / f"{f}_line_img.npy", data=ex_sets.data_dir(run, G),
                vit=ex_sets.vit_score_path(run, G, f), G=G)
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def nwin(T): return int((T - W) / S) + 1
def vsets(n): return [[j for j in range(n) if abs(i - j) > OVL] for i in range(n)]
