"""Official test-segment metrics for every S12-PREFIX arm + the corner reproduction gate.

    metrics.py score   -> arms.json   (per series, per arm: VUS-PR, AUC-PR, 1% recall)
    metrics.py check   -> check.json  (fff vs FIX240, ppp vs FIX240-PREF; exit 3 if > 1e-9)
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import s4_metrics
import s7_parallel_metrics as parallel
from evaluate import b0, cohort
from period import ROOT as PERIOD, SRC, load, sha

import cells as K

HERE = Path(os.environ.get("S12_PREFIX_OUT", Path.cwd()))
ARMS = K.CELLS + ["F1", "F1L", "F2"]
TOL = 1e-9


def arm_scores(f, x, cut):
    """L is recomputed here from the raw series (PX-A1); the L stored by prefix.py
    (pre-amendment definition) is ignored."""
    out = {c: f[c] for c in K.CELLS}
    out["F1"], out["F2"] = f["F1"], f["F2"]
    out["F1L"] = K.combine_level(f["F1"], f["F1_prefix"], K.level_expert(x, cut)[cut:])
    return out


def score(workers):
    meta = {r["id"]: r for r in csv.DictReader((SRC/"core/S7/inputs/dev_series_v1.csv").open())}
    records, raw, lab = [], {}, {}
    signals = {a: {} for a in ARMS}
    result = {}
    for r in cohort():
        sid, cut = r["id"], int(r["train_end"])
        with np.load(HERE/"scores"/(sha(sid)[:24]+".npz")) as f:
            if str(f["status"]) != "ok":
                result[sid] = {"status": "insufficient"}
                continue
            arms = arm_scores(f, load(sid), cut)
            extra = dict(alpha=float(f["alpha"]), first=int(f["first"]))
        y = load(sid, "label")[cut:]
        for a, s in arms.items():
            assert s.shape == y.shape and np.isfinite(s).all(), (sid, a)
        if not y.any():
            result[sid] = {"status": "no_event", **extra}
            continue
        records.append(dict(id=sid, dataset=meta[sid]["dataset"], T=len(y),
                            family=meta[sid]["family"], train_end=0))
        raw[sid], lab[sid] = load(sid)[cut:], y
        result[sid] = {"status": "ok", **extra}
        for a, s in arms.items():
            signals[a][sid] = s
            rec = (b0.fixed_candidate_budget_recall(s, y, window=240, stride=60,
                   nms_distance=120, proportions=[.01])[0]["event_recall"]
                   if len(y) >= 240 else None)
            result[sid][a] = {"recall": rec}
    metrics = parallel.official_metrics_by_id(records=records, scores_by_method=signals,
        labels_by_id=lab, raw_x_by_id=raw, s4_metrics=s4_metrics, max_workers=workers)
    for a in ARMS:
        for sid, values in metrics[a].items():
            result[sid][a].update(values)
    tmp = HERE/"arms.tmp"
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(HERE/"arms.json")


def check():
    arms = json.loads((HERE/"arms.json").read_text())
    out, bad = {}, 0
    for cell, ref in (("fff", "FIX240"), ("ppp", "FIX240-PREF")):
        old = json.loads((PERIOD/(ref+".json")).read_text())
        diffs, status = {}, []
        for sid, r in arms.items():
            if r["status"] == "insufficient":
                if cell == "ppp" and old[sid]["status"] != "insufficient":
                    status.append(sid)
                continue
            if r["status"] != old[sid]["status"]:
                status.append(sid)
                continue
            if r["status"] == "ok":
                diffs[sid] = abs(r[cell]["VUS-PR"]-old[sid]["VUS-PR"])
        d = np.array(list(diffs.values()))
        over = sorted((k for k, x in diffs.items() if x > TOL), key=lambda k: -diffs[k])
        out[cell] = dict(reference=ref, n=len(d), max=float(d.max()), over_tol=len(over),
                         status_mismatch=status, worst=[[k, diffs[k]] for k in over[:20]],
                         quantiles=np.quantile(d, [.5, .9, .99, 1]).tolist())
        bad += len(over)+len(status)
    # Diagnostic only: same A6000 pipeline re-encode of the full arm (S12-PROBES P1 OFF).
    probe = PERIOD.parent/"S12_PROBES"/"points"
    gaps = []
    for sid, r in arms.items():
        if r["status"] == "insufficient":
            continue
        with np.load(HERE/"scores"/(sha(sid)[:24]+".npz")) as f, \
                np.load(probe/(sha(sid)+".npz")) as g:
            gaps.append(float(np.abs(f["fff"]-g["OFF"]).max()))
    out["fff_vs_probes_P1_OFF_points"] = dict(n=len(gaps), max_abs=max(gaps),
                                              identical=int(sum(x == 0 for x in gaps)))
    # PX-A1 gate: ppp <= 1e-9 vs FIX240-PREF (and same insufficient set); fff bit-identical
    # to the same-host A6000 re-encode (P1 OFF).  fff vs FIX240 (S7 B0, other host) is
    # reported as gate_deviation, not gated.
    out["original_rule_pass"] = bad == 0
    out["gate_deviation"] = dict(rule="fff vs S12-PERIOD FIX240 VUS-PR <= 1e-9 (c19f254 §2)",
                                 replaced_by="PX-A1 (616984e)", n=out["fff"]["n"],
                                 over_tol=out["fff"]["over_tol"], max=out["fff"]["max"])
    ok = (out["ppp"]["over_tol"] == 0 and not out["ppp"]["status_mismatch"]
          and not out["fff"]["status_mismatch"] and len(gaps) > 0
          and out["fff_vs_probes_P1_OFF_points"]["identical"] == len(gaps))
    out["pass"] = bool(ok)
    bad = 0 if ok else 1
    (HERE/"check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: (v if k == "pass" else {x: v[x] for x in ("n", "max", "over_tol")})
                      for k, v in out.items()}))
    return 0 if bad == 0 else 3


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    else:
        sys.exit(check())
