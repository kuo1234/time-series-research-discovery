import csv
import io
import json
import sys

import numpy as np
import s4_metrics
import s7_p1 as b0
import s7_parallel_metrics as parallel
from period import ROOT, SRC, frozen, load, sha

STORE = SRC/"core/S7/out/S7_A3_G1_PILOT025_20261210/scores"
ARMS = ["FIX240", "PERk", "PER1", "FIX240-PREF", "PERk-PREF"]


def cohort():
    rows = list(csv.DictReader(io.StringIO(frozen("periods.csv").decode())))
    assert len(rows) == 559
    return rows


def score_file(row, arm):
    key = sha(row["id"])[:24]
    if arm == "FIX240":
        return STORE/key/"B0.npy"
    return ROOT/"scores"/key/(arm+".npy")


def width(r, arm):
    return 240 if arm.startswith("FIX") else int(r[arm.split("-")[0]] or 0)


def evaluate(arm, rows):
    records, raw, lab, signals, result = [], {}, {}, {}, {}
    metadata = {r["id"]: r for r in csv.DictReader(
        (SRC/"core/S7/inputs/dev_series_v1.csv").open())}
    for r in rows:
        sid, cut, w = r["id"], int(r["train_end"]), width(r, arm)
        if not w:
            continue
        y = load(sid, "label")[cut:]
        s = np.load(score_file(r, arm))
        if not len(s):
            assert arm.endswith("PREF")
            result[sid] = {"status": "insufficient"}
            continue
        if arm == "FIX240":
            s = s[cut:]
        assert s.shape == y.shape and np.isfinite(s).all()
        if not y.any():
            result[sid] = {"status": "no_event"}
            continue
        records.append(dict(id=sid, dataset=metadata[sid]["dataset"], T=len(y),
                            family=metadata[sid]["family"], train_end=0))
        raw[sid], lab[sid], signals[sid] = load(sid)[cut:], y, s
        result[sid] = {"status": "ok"}
        if len(y) >= w:
            result[sid]["recall"] = b0.fixed_candidate_budget_recall(
                s, y, window=w, stride=60, nms_distance=(w+1)//2,
                proportions=[.01])[0]["event_recall"]
    metrics = parallel.official_metrics_by_id(records=records, scores_by_method={arm: signals},
        labels_by_id=lab, raw_x_by_id=raw, s4_metrics=s4_metrics, max_workers=6)[arm]
    for sid, values in metrics.items():
        result[sid].update(values)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        x = np.sin(np.arange(2000)/8)
        y = (np.abs(np.arange(2000)-800) < 10).astype(int)
        print(parallel.official_metrics_by_id(
            records=[dict(id="demo", dataset="synthetic")],
            scores_by_method={"demo": {"demo": x+y}}, labels_by_id={"demo": y},
            raw_x_by_id={"demo": x}, s4_metrics=s4_metrics))
    else:
        frozen("switches.json")
        for arm in sys.argv[1:]:
            assert arm in ARMS
            path = ROOT/(arm+".json")
            if not path.exists():
                data = evaluate(arm, cohort())
                path.with_suffix(".tmp").write_text(json.dumps(data, allow_nan=False))
                path.with_suffix(".tmp").replace(path)
