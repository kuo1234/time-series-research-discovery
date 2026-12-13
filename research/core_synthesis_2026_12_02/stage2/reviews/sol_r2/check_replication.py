"""Recompute the preregistered decision from the archived condition-level rows."""
import ast
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2] / "agents/S2B_routing/followup2"
OUT = BASE / "part_b"
PRIMARY = "STITCHED_PRESERVE_DET_TRIM_NUM"
CONTROL = "ZFUSE_NUM"
FAR = "far_point_1pct"
EP = "fa_ep_per_1k_1pct"
COV = "strong_coverage_1pct"
INNER = "shift128_inner64_coverage_1pct"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


manifest = json.loads((OUT / "manifest.json").read_text())
prereg = sha(BASE / "PREREG_REPLICATION24.md")
assert prereg == manifest["prereg_sha256"] == (BASE / "PREREG_REPLICATION24.sha256").read_text().split()[0]
assert sha(BASE / "part_a_manifest.json") == manifest["part_a_manifest_sha256"]
assert sha(BASE / "run_replication24.py") in manifest["source_hashes"].values()
for filename, value in manifest["output_hashes"].items():
    if filename != "raw_num_cache.npz":
        assert sha(OUT / filename) == value

raw = pd.read_csv(OUT / "condition_metrics.csv")
assert not raw.duplicated(["dataset", "base", "cond", "method", "metric"]).any()
rep = raw[raw.dataset == "REPLICATION24"]
target_bases = {f"{kind}_{202612010000 + n}" for n in range(3, 11) for kind in ("AR2", "RWS", "SEAS")}
reference_bases = {f"{kind}_{202612010000 + n}" for n in range(1, 3) for kind in ("AR2", "RWS", "SEAS")}
assert set(rep.base) == target_bases == set(manifest["replication_bases"])
assert set(raw[raw.dataset == "EXPOSED6_REFERENCE"].base) == reference_bases
assert not target_bases & reference_bases
assert (rep.groupby("base").cond.nunique() == 53).all()
assert (rep[rep.core144_type].groupby("base").cond.nunique() == 24).all()
assert (rep.held_base == rep.base).all()
thresholds = pd.read_csv(OUT / "thresholds.csv")
tt = thresholds[thresholds.dataset == "REPLICATION24"]
assert len(tt) == 24 * 9 and (tt.n_calibration_bases == 23).all() and (tt.n_normal_series == 46).all()
assert (rep.merge(tt[["held_base", "method", "tau_1pct"]],
                  on=["held_base", "method"], validate="many_to_one").eval("tau == tau_1pct")).all()
print("24 replication bases disjoint from six references; 53/24 conditions per base; 216 tau rows with 23/46 calibration counts")

condition = rep[rep.core144_type]
bootstrap = np.random.default_rng(202612021003).integers(0, 24, (10_000, 24))
decisions = pd.read_csv(OUT / "replication_decision.csv").set_index("criterion")
paired_saved = pd.read_csv(OUT / "paired_deltas.csv")


def independent_checks(method):
    df = condition[condition.method.isin((method, CONTROL))]
    checks = {}

    def delta(group, metric):
        s = df[(df.group == group) & (df.metric == metric)]
        piv = s.pivot(index=["base", "cond"], columns="method", values="value")
        assert not piv.isna().any().any()
        base = (piv[method] - piv[CONTROL]).groupby(level="base").mean().to_numpy()
        assert len(base) == 24
        low, high = np.quantile(base[bootstrap].mean(axis=1), [.025, .975])
        published = paired_saved[(paired_saved.dataset == "REPLICATION24") &
            (paired_saved.method == method) & (paired_saved.control == CONTROL) &
            (paired_saved.group == group) & (paired_saved.metric == metric)].iloc[0]
        np.testing.assert_allclose((base.mean(), low, high),
                                   published[["mean_diff", "ci95_lo", "ci95_hi"]].astype(float), atol=1e-14)
        return base.mean(), low, high

    def absolute(group, metric):
        subset = df[(df.group == group) & (df.metric == metric) & (df.method == method)]
        return subset.groupby("base").value.mean().mean()

    def add(name, value, passes):
        checks[name] = bool(passes)
        if method == PRIMARY:
            row = decisions.loc[name]
            assert bool(passes) == row.passed
            text = re.sub(r"np\.float64\(([^()]+)\)", r"\1", row.value)
            np.testing.assert_allclose(value, ast.literal_eval(text), atol=1e-14)

    for metric, minimum in ((INNER, .10), (COV, .03)):
        value = delta("WS", metric)
        add("WS " + metric, value, value[0] >= minimum and value[1] > 0)
    for metric in ("weak_local_ap", "vus_pr"):
        value = delta("WS", metric)
        add("WS " + metric, value, value[1] >= -.02)
    for metric, upper in ((FAR, .01), (EP, .25)):
        value = delta("WS", metric)
        add("WS " + metric, value, value[2] <= upper)
    for metric in (COV, INNER):
        value = delta("S", metric)
        add("S " + metric, value, value[1] >= -.05)
    for group in ("N0", "N1"):
        for metric, limit in ((FAR, .005), (EP, .25)):
            value = delta(group, metric)
            add(group + " " + metric, value, value[1] >= -limit and value[2] <= limit)
        value = absolute(group, FAR)
        add(group + " candidate mean FAR", value, value <= .02)
    for group in ("BEN_LVL", "BEN_AMP"):
        for metric, limit in ((FAR, .01), (EP, .50)):
            value = delta(group, metric)
            add(group + " " + metric, value, value[2] <= limit)
        value = absolute(group, FAR)
        add(group + " candidate mean FAR", value, value <= .05)
        value = absolute(group, EP)
        add(group + " candidate episodes", value, value <= 3.5)
    assert set(checks) == set(decisions.index)
    return checks


for method in (PRIMARY, "SCALE_SAFE_ONLY", "SCALE_SAFE_PRESERVE_DET_TRIM_NUM"):
    checks = independent_checks(method)
    print(method, f"{sum(checks.values())}/{len(checks)}", [name for name, ok in checks.items() if not ok])
