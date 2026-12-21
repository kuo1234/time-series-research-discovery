"""Read-only references for the two exposed cohorts. No model inference."""
import json
import os
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd

import detect as d

P11 = Path(os.environ.get("AD_PAPER11", "~/explore_2612/S12_PAPER11")).expanduser()
EXT = Path(os.environ.get("AD_EXT6", "~/explore_2612/S12_EITHER_EMPTY_1220b")).expanduser()
EXPOSURE = {"R_P11": "exposed; Owner-authorized; not independent",
            "R_EXT6": "exposed; A+D selection data; circular"}
COUNTS = ["TP", "FP", "FN"]


def inventory():
    return pd.read_csv(P11/"inventory.csv", keep_default_na=False).set_index("series", verify_integrity=True)


def reference(batch, manifest, truth):
    if batch == "R_P11":
        inv = inventory()
        old = pd.read_csv(P11/"orig.csv").set_index("series", verify_integrity=True)
        rows = []
        for m in manifest:
            key = m["key"]
            name = truth[key]["name"]
            # Some input hashes recur, even with different annotations.
            assert inv.at[name,"input_sha"] == m["input_sha256"]
            assert inv.at[name,"dataset"] == m["source"] == old.at[name,"dataset"]
            for j, alpha in enumerate(d.ALPHAS):
                rows.append(dict(key=key, alpha=alpha, **{c:int(old.at[name,c+str(j)]) for c in COUNTS}))
        return pd.DataFrame(rows)
    if batch != "R_EXT6":
        raise ValueError("Unknown reference cohort")
    with ZipFile(EXT/"either_empty.zip") as z:
        roster = {m["input_sha"]:m for m in json.loads(z.read("roster.json")) if m["cohort"]=="external"}
        with z.open("series.csv") as f:
            old = pd.read_csv(f, dtype={"key":str})
    old = old[(old.cohort=="external") & (old.arm=="ORIG")].copy()
    mapping = {}
    for m in manifest:
        prior = roster[m["input_sha256"]]
        assert prior["source"] == m["source"]
        mapping[prior["key"]] = m["key"]
    old["key"] = old.key.map(mapping)
    return old[["key","alpha",*COUNTS]]


def compare(batch, manifest, truth, series):
    """Forward raw A vs historical ORIG. The audit gates on MATCH."""
    try:
        ref = reference(batch, manifest, truth)
        cur = series[(series.method=="ORIG") & (series.direction=="F")]
        joined = cur.merge(ref, on=["key","alpha"], how="outer", validate="one_to_one",
                           suffixes=("", "_orig"), indicator=True)
        if not joined._merge.eq("both").all() or len(joined)!=3*len(manifest):
            raise ValueError("reference roster mismatch")
        differences = {}
        for r in joined.to_dict("records"):
            delta = {c:int(r[c]-r[c+"_orig"]) for c in COUNTS}
            if any(delta.values()):
                differences.setdefault(r["key"], []).append(dict(alpha=r["alpha"], **delta))
        def mean_max(suffix):
            tp,fp,fn = (joined.groupby(["source","alpha"])[k+suffix].sum() for k in COUNTS)
            return float((2*tp/(2*tp+fp+fn).clip(lower=1)).groupby(level=0).max().mean())
        return dict(status="DIFFER" if differences else "MATCH", direction="F", rows=len(joined),
                    matched=len(manifest)-len(differences), mismatched=len(differences),
                    A_F1max=mean_max(""), ORIG_F1max=mean_max("_orig"),
                    delta="A minus ORIG", differences=differences)
    except (OSError, BadZipFile, ValueError, KeyError, AssertionError) as exc:
        return dict(status="UNAVAILABLE", error=type(exc).__name__)
