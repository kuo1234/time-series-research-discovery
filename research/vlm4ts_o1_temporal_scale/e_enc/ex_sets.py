"""E-ENC set definitions (superset of E-EXPAND ex_sets.py; adds group Z = the 7 reserved TSB-AD-U families). Groups:
  P  = paper cohorts never used in this project: YAHOOA1, YAHOOA2 (official HF), MSL, SMAP (Orion bucket)
  X  = TSB-AD-U Eva series of the 12 X families (label-blind family-hash split, BASELINE_AUDIT section 3.2)
  DEV = Yahoo A3 (Phase R data, E-ALIGN scores) -- smoke tests only, never part of any verdict
Z families (Daphnet, Exathlon, LTDB, MITDB, NEK, SVDB, TODS) are never extracted from the archive.
Smoke-test hooks (DEV only, never in the real run): EX_LIMIT=<k>, EX_GROUPS=DEV.
"""
import ast, os, pathlib
import pandas as pd

P_DATASETS = ["YAHOOA1", "YAHOOA2", "MSL", "SMAP"]
X_FAMILIES = ["CATSv2", "IOPS", "MGAB", "OPPORTUNITY", "Power", "SED", "SMD", "SWaT", "Stock", "TAO", "UCR", "WSD"]
Z_FAMILIES = ["Daphnet", "Exathlon", "LTDB", "MITDB", "NEK", "SVDB", "TODS"]
GROUPS = {"P": P_DATASETS, "X": [f"TSBX_{f}" for f in X_FAMILIES], "Z": [f"TSBZ_{f}" for f in Z_FAMILIES], "DEV": ["YAHOOA3"]}
if os.environ.get("EX_GROUPS"):
    GROUPS = {g: GROUPS[g] for g in os.environ["EX_GROUPS"].split(",")}

def data_dir(run, group):
    run = pathlib.Path(run)
    if group == "Z":
        return run / "e_enc" / "data" / "raw"
    return run / "VLM4TS" / "data" / "raw" if group == "DEV" else run / "e_expand" / "data" / "raw"

def render_dir(run, group, ds, f):
    run = pathlib.Path(run)
    co = {"Z": run / "e_enc" / "VLM4TS", "DEV": run / "VLM4TS"}.get(group, run / "e_expand" / "VLM4TS")
    return co / "results" / ds / f

def members(run, group):
    m = pd.read_csv(data_dir(run, group) / "datasets_multivariate.csv", header=None, names=["d", "files"])
    meta = {r.d.strip(): list(ast.literal_eval(r.files)) for r in m.itertuples()}
    out = [(ds, f) for ds in GROUPS[group] if ds in meta for f in meta[ds]]
    k = int(os.environ.get("EX_LIMIT", "0"))
    return out[:k] if k else out

def vit_score_path(run, group, f):
    run = pathlib.Path(run)
    if group == "DEV":
        return run / "e_align_20261027" / "scores" / "A3_w240" / f"{f}.npz"
    if group == "Z":
        return run / "e_enc" / "out" / "scores" / "Z" / f"{f}.npz"
    return run / "e_expand" / "out" / "scores" / group / f"{f}.npz"

def family(ds):
    return ds[5:] if ds.startswith(("TSBX_", "TSBZ_")) else ds
