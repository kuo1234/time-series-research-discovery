"""Proxy check: S12-PROBES P1 OFF (S12 visual pipeline, full arm, A6000) vs S7 B0 (FIX240)."""
import json, numpy as np
import s4_metrics, s7_parallel_metrics as parallel
from period import sha, load
from evaluate import cohort, score_file
import csv
from period import SRC
meta = {r["id"]: r for r in csv.DictReader((SRC/"core/S7/inputs/dev_series_v1.csv").open())}
fix = json.load(open("../S12_PERIOD/FIX240.json"))
recs, raw, lab, sig = [], {}, {}, {}
for r in cohort():
    sid, cut = r["id"], int(r["train_end"])
    if fix[sid]["status"] != "ok": continue
    with np.load("../S12_PROBES/points/"+sha(sid)+".npz") as f:
        s = f["OFF"]
    y = load(sid, "label")[cut:]
    recs.append(dict(id=sid, dataset=meta[sid]["dataset"], T=len(y), family=meta[sid]["family"], train_end=0))
    raw[sid], lab[sid], sig[sid] = load(sid)[cut:], y, s
m = parallel.official_metrics_by_id(records=recs, scores_by_method={"OFF": sig}, labels_by_id=lab,
        raw_x_by_id=raw, s4_metrics=s4_metrics, max_workers=8)["OFF"]
d = {sid: m[sid]["VUS-PR"] - fix[sid]["VUS-PR"] for sid in m}
json.dump(d, open("precheck_off.json", "w"))
a = np.abs(np.array(list(d.values())))
print("n", len(a), "max", a.max(), "n>1e-9", int((a > 1e-9).sum()), "q", np.quantile(a, [.5, .9, .99]))
