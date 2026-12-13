"""One validation: original pool, last T1, multi vs sum and reference baselines."""
import csv
import json
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from round2_select import ROOT, Peaks, width
from round2_eval import evaluate, summary
from g0_ledger import event_spans, select_fixed_candidates


def choose(key, sid, n, info):
    x = np.load(Path("B0")/key/"B0.npy").astype(np.float64)
    assert x.shape == (n,) and np.isfinite(x).all()
    def top(fraction, distance=120):
        return [c.start for c in select_fixed_candidates(x, fraction_percent=fraction, nms_distance=distance)]
    h, pool = top(1), top(5)
    k = len(h)
    assert pool[:k] == h
    plans = {"H0": h, "NMS240": top(1, 240)}
    peaks = Peaks(x)
    left = set().union(*(range(s, s+240) for s in h[:-1]))
    lost = set(range(h[-1], h[-1]+240))-left
    pairs = []
    for j in range(k, len(pool)):
        added = set(range(pool[j], pool[j]+240))-left
        if len(lost) == len(added):
            pairs.append(peaks.pair(k-1, j, added-lost, lost-added))
    for method in ("sum", "multi"):
        valid = [p for p in pairs if p["scores"].get(method, 0)>0]
        plan = h.copy()
        if valid:
            plan[-1] = pool[max(valid, key=lambda p:p["scores"][method])["j"]]
        assert width(plan) == width(h)
        plans["old.last."+method] = plan
    return dict(series=sid, group=info["group_id"], family=info["family"], T=n,
                pools={"old": pool, "new": pool}, pairs={"old": pairs}, plans=plans)


def labels(r):
    source, name = r["series"].split("::")
    if source == "UCR2021":
        a, b = map(int, name.split("_")[-2:])
        assert 0 <= a <= b <= r["T"]
        return [(a, b)] if a < b else []
    assert source == "TSBADU"
    data = ROOT/"core2612/S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U"
    df = pd.read_csv(data/(name+".csv")).dropna()
    assert len(df) == r["T"], (name, len(df), r["T"])
    return event_spans(df["Label"].to_numpy(dtype=np.int64) == 1)


if __name__ == "__main__":
    t = process_time()
    p5 = json.loads(Path("selection.json").read_text())
    seen = {"TSBADU::"+r["series"] for r in p5}
    groups = {r["group"] for r in p5}
    with (ROOT/"core2612/S7/inputs/groups_v1.csv").open() as f:
        metadata = {Path(r["series_id"]).stem:r for r in csv.DictReader(f)}
    source = json.loads(Path("s7.json").read_text())
    jobs = [(key,sid,n) for key,(sid,n) in source.items() if sid not in seen]
    assert len(source) == 589 and len(jobs) == len({sid for _,sid,_ in jobs}) == 422
    assert all((Path("B0")/k/"B0.npy").is_file() for k,_,_ in jobs)
    rows = [choose(k,sid,n,metadata[sid.split("::")[1]]) for k,sid,n in sorted(jobs)]
    Path("validation_plans.json").write_text(json.dumps(rows,separators=(",",":")))
    selection = process_time()-t
    print("All plans saved:", len(rows), selection)
    t = process_time()
    cuts = json.loads(Path("DIRA_ROUND2_REPORT.json").read_text())["length_cutpoints"]
    for r in rows:
        evaluate(r, labels(r), cuts)
    keys = list(rows[0]["plans"])
    unseen = [r for r in rows if r["group"] not in groups]
    result = dict(arms=summary(rows, keys, True), unseen=summary(unseen, keys, True),
                  zero_event=[r["series"] for r in rows if not r["event_count"]],
                  shared_groups=sorted({r["group"] for r in rows}&groups),
                  families={f:summary([r for r in rows if r["family"] == f], keys)
                            for f in sorted({r["family"] for r in rows})}, rows=rows)
    result["cpu_seconds"] = [selection, process_time()-t]
    print(result["cpu_seconds"], result["arms"]["old.last.multi"]["pp"],result["unseen"]["old.last.multi"]["pp"])
    Path("validation.json").write_text(json.dumps(result, separators=(",",":"),allow_nan=False))
