"""CPU only. Run in lab's online/review7 with env.sh and frozen metadata."""
import csv
import hashlib
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import cells
import period
import prefix
import visual

sys.path.insert(0, str(visual.ROOT / "src"))
from preprocessing.preprocess import preprocess_time_series

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "out/full_e1_synthetic_v3"


def read(name):
    with (HERE / name).open() as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def quality(x, cut, s, arm):
    _, blank = next(visual.render(np.full(240, np.nan), 240, [0]))
    if arm == "F1":
        windows = cells.window_normalize(x, s, preprocess_time_series)
        batches = prefix.render_windows(windows, s)
    else:
        z = visual.prefix_normalize(x, cut)
        windows = np.lib.stride_tricks.sliding_window_view(z, 240)[s]
        batches = visual.render(z, 240, s)
    outside = (np.min(windows, axis=1) > 1) | (np.max(windows, axis=1) < 0)
    empty = np.zeros(len(s), bool)
    edge = np.zeros(len(s), bool)
    for j, images in batches:
        ink = images != blank
        empty[j:j+len(images)] = ~ink.any(axis=(1, 2, 3))
        edge[j:j+len(images)] = ink[:, :, [0, 1, -2, -1]].any(axis=(1, 2, 3))
    return outside, empty, edge


def replay(job):
    sid, meta, alias, entry = job
    x = period.load(sid)
    digest = sha(np.asarray(x, "<f8").tobytes())
    assert digest == alias["input_sha256"]
    cut, a, b = (int(meta[k]) for k in ("train_end", "event_start", "event_stop"))
    assert (len(x), cut, a, b, meta["group"]) == (
        int(meta["T"]), int(alias["train_end"]), int(alias["a"]), int(alias["b"]), alias["group"])
    path = ROOT / entry["scores_path"]
    assert sha(path.read_bytes()) == entry["scores_sha256"]
    s = np.arange((cut+59)//60*60, len(x)-239, 60)
    t = s + 239
    inside = (a <= t) & (t < b)
    overlap = (s < b) & (t >= a)
    rows = []
    with np.load(path) as d:
        np.testing.assert_array_equal(s, d["test_query_start"])
        np.testing.assert_array_equal(t, d["test_emitted_at"])
        for arm in ("F1", "ppp"):
            key = arm + "_ALL_"
            p, y = d[key+"prefix"], d[key+"test"]
            p = p[np.isfinite(p)]
            scored = bool(len(p))
            alarm = np.zeros(len(s), bool)
            threshold = ""
            if scored:
                assert np.isfinite(y).all()
                med = np.median(p)
                scale = np.ptp(np.quantile(p, [.25, .75])) or np.std(p) or 1.
                alarm = (y-med)/scale > np.quantile((p-med)/scale, .99)
                threshold = np.quantile(p, .99)
                np.testing.assert_array_equal(alarm, y > threshold)
            classes = np.select([~alarm, inside, overlap], [-1, 0, 1], default=2)
            np.testing.assert_array_equal(classes, d[key+"test_alert_class"])
            outside, empty, edge = quality(x, cut, s, arm)
            hit = (alarm & inside).any()
            pre = (alarm & (t < a)).sum()
            fp = alarm & ~overlap
            matched = t[alarm & overlap]
            rows.append(dict(id=sid, sha=digest, group=meta["group"], arm=arm,
                scored=int(scored), feasible=int(inside.any()), overlap=int(len(matched)>0),
                hit=int(hit), onset=int((alarm & ~np.r_[False, alarm[:-1]] & inside).any()),
                first=int(alarm.any() and inside[alarm.argmax()]), prior=int(hit and pre>0),
                pre=pre, pre_n=(t<a).sum()*scored, fp=fp.sum(), normal=(~overlap).sum()*scored,
                release=matched[0] if len(matched) else "",
                late=max(0, matched[0]-b+1) if len(matched) else "",
                next_release=t[t>=b][0]-b+1 if (t>=b).any() else "",
                threshold=threshold, test99=np.quantile(y,.99) if scored else "",
                testmax=y.max() if scored else "",
                best=y[inside].max() if scored and inside.any() else "",
                windows=len(s), outside=outside.sum(), empty=empty.sum(), edge=edge.sum(),
                empty_fp=(empty & fp).sum(), empty_overlap=(empty & overlap).sum(),
                edge_fp=(edge & fp).sum(), empty_rate=empty.mean(), edge_rate=edge.mean()))
    return rows


if __name__ == "__main__":
    manifest = json.loads((HERE / "v3_manifest.json").read_text())["completed"]
    entries = {v["id"]: v for v in manifest.values()}
    events, aliases = read("test_events.csv"), read("pr123_review6_aliases.csv")
    cohort = read("cohort.csv")
    assert len(cohort) == 109 and set(cohort) == set(aliases)
    assert all(r["E"] == "1" and events[i]["source"] == "E1" for i,r in cohort.items())
    jobs = [(i, events[i], aliases[i], entries[i]) for i in sorted(cohort)]
    with multiprocessing.get_context("fork").Pool(10) as pool:
        rows = sum(pool.map(replay, jobs, chunksize=1), [])
    with (HERE / "diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
