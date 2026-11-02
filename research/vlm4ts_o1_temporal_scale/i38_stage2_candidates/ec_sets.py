"""E-CONFIRM set definitions shared by all scripts. CONFIRM sets decide verdicts; DEV sets are descriptive only.
Smoke-test hooks (dev data only, never set in the real run): EC_LIMIT=<k> keeps the first k series per group;
EC_GROUPS=A3,NABDEV restricts the groups.
"""
import ast, os, pathlib
import pandas as pd

GROUPS = {"A4": ("confirm", ["YAHOOA4"]), "NABU": ("confirm", ["realAWSCloudwatch", "realTraffic", "realTweets"]),
          "A3": ("dev", ["YAHOOA3"]), "NABDEV": ("dev", ["artificialWithAnomaly", "realAdExchange"])}
if os.environ.get("EC_GROUPS"):
    GROUPS = {g: GROUPS[g] for g in os.environ["EC_GROUPS"].split(",")}

def data_dir(run, group):
    run = pathlib.Path(run)
    return run / "e_confirm" / "data" / "raw" if GROUPS[group][0] == "confirm" else run / "VLM4TS" / "data" / "raw"

def members(run, group):
    d = data_dir(run, group)
    m = pd.read_csv(d / "datasets_multivariate.csv", header=None, names=["d", "files"])
    meta = {r.d.strip(): list(ast.literal_eval(r.files)) for r in m.itertuples()}
    out = [(ds, f) for ds in GROUPS[group][1] for f in meta[ds]]
    k = int(os.environ.get("EC_LIMIT", "0"))
    return out[:k] if k else out

def vit_score_path(run, group, f):
    """Per-series npz with ORIG/FIXED/PONLY stitched vectors (window space)."""
    run = pathlib.Path(run)
    if group == "A3":
        return run / "e_align_20261027" / "scores" / "A3_w240" / f"{f}.npz"
    if group == "NABDEV":
        return run / "e_align_20261027" / "scores" / "NAB_w240" / f"{f}.npz"
    return run / "e_confirm" / "out" / "scores" / group / f"{f}.npz"
