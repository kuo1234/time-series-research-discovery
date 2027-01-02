"""On the worker: check the launch chain and export only aggregate, path-free tables."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time

from launch import SEEDS, HERE, PROTOCOL, sha, check, read, utc
import audit
import controls
from legacy import RECEIPT


def write(path, rows):
    fields = list(dict.fromkeys(["panel", "arm", "reference", "policy", "n", "status"] +
                                [k for r in rows for k in r]))
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields, restval="NA", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path.name, len(rows), sha(path))


def pixel_check(engine, pins):
    """Re-render just the five synthetic query images per block. No encoder."""
    import torch
    check(engine, pins["eng.py"])
    check(engine.with_name("frame.npy"), pins["frame.npy"])
    spec = importlib.util.spec_from_file_location("eng", engine)
    eng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng)
    with torch.inference_mode():
        for panel in ("smoke", "dev", "holdout"):
            start = utc()
            t = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            blocks = 0
            for seed in SEEDS[panel]:
                for sign in (-1, 1):
                    data = list(audit.gpu15.panel(seed, sign))
                    for bg in (60, 83):
                        views = [z.reshape(96, 60)[p//60] for b, k, z, p, _ in data
                                 if b == bg and k in ("single", *audit.REPEAT)]
                        raster = controls.raster(eng, audit.np.stack(views))
                        assert len(raster) == 5 and torch.equal(raster, raster[:1].expand_as(raster))
                        blocks += 1
            yield dict(panel=panel, arm="G1_pixel", reference="single", policy="query_rerender",
                       n=blocks, status="PASS", renders=blocks*5, images=0, query_pairs=blocks*4,
                       replay_diff=0, peak_bytes=torch.cuda.max_memory_allocated(), start=start,
                       end=utc(), seconds=time.perf_counter()-t)


def g2(work, cfg, pin):
    end = read(work/"g2.done", pin)
    start = read(work/"g2.start", end["start_pin"])
    assert start["config"] == cfg and end["start"] == start["start"]
    root = work/"g2"
    sealed = read(root/"sealed.json", end["seal"])
    assert read(root/"freeze.json", sealed["freeze"]) == dict(seeds=SEEDS["g2"], code=sha(HERE/"controls.py"))
    for kind in ("contamination", "impossible"):
        bill = sealed["bills"][kind]
        rows = read(root/(kind+".json"), bill["data"])
        assert start["start"] <= bill["start"] < bill["end"] <= end["end"]
        pollution = kind == "contamination"
        assert len(rows) == (480 if pollution else 80)
        flank = (80*4*2*sum(map(len, audit.POOL))*7*8 if pollution else sum(x["flank_pairs"] for x in rows))
        yield list(controls.summarize(kind, rows)), dict(
            panel="G2", arm=kind, reference="original" if pollution else "identical",
            policy="synthetic", n=80, status="PASS", images=80*(144 if pollution else 96),
            renders=80*(99 if pollution else 96), padding=0, failures=0, replay_diff=0,
            central_pairs=0 if pollution else sum(x["central_pairs"] for x in rows),
            flank_pairs=flank, lock=start["lock"], freeze=sealed["freeze"], seal=end["seal"],
            done=pin, **{k: bill[k] for k in ("start", "end", "seconds", "peak_bytes")})
    yield [], dict(panel="G2", arm="startup", reference="shared", policy="overhead", n=1, status="PASS",
                   start=end["start"], end=end["end"], images=0, renders=0,
                   seconds=end["seconds"]-sum(b["seconds"] for b in sealed["bills"].values()))


def export(work, engine, dest, lock_pin, h_pin, g_pin, legacy_pin, pixel_pin):
    lock = read(work/"prelock.json", lock_pin)
    locked = lock.pop("locked_utc")
    assert lock["protocol"] == PROTOCOL == sha(HERE/"protocol.md")
    assert lock["launcher"] == sha(HERE/"launch.py") and lock["seeds"] == SEEDS
    for name, pin in lock["analysis"].items():
        check(HERE/name, pin)
    old = read(work/"old.json", legacy_pin)
    costs = [dict(panel="G2_old", arm="five", reference="NIGHT14", policy="cpu_replay",
                  n=1422, matched=1418, status="PASS", images=0, renders=0, replay_diff=0,
                  seconds=old["seconds"], seal=RECEIPT, done=legacy_pin)]
    rows = old["rows"]
    for panel in ("smoke", "dev", "holdout"):
        g, cost = audit.load(work, panel, h_pin if panel == "holdout" else lock["engineering"][panel])
        start = json.loads((work/(panel+".start")).read_bytes())
        assert start["config"] == {k: lock[k] for k in start["config"]}
        costs.append(cost)
        rows.extend(audit.summarize(panel, g))
    assert costs[1]["end"] < costs[2]["start"] < costs[2]["end"] < locked < costs[3]["start"]
    for part, cost in g2(work, lock, g_pin):
        costs.append(cost)
        rows.extend(part)
    assert costs[3]["end"] < costs[6]["start"] <= costs[4]["start"] < costs[4]["end"] <= costs[5]["start"]
    for i in (3, 4, 5):
        assert costs[i]["lock"] == lock_pin
        costs[i]["locked_utc"] = locked
    costs.extend(pixel_check(engine, lock["pins"]))
    costs.append(dict(read(work/"old_pixels.json", pixel_pin), done=pixel_pin))
    for c in costs:
        c.update(calls=c["images"]//8, protocol=PROTOCOL, real_images=0)
    costs.append(dict(panel="real", arm="P3", reference="none", policy="synthetic_only", n=0,
                      status="NOT_RUN", reason="no_real_authorization"))
    dest.mkdir()
    write(dest/"gpu_controls.csv", rows)
    write(dest/"gpu_cost.csv", costs)
    print("gates", audit.Counter((r["policy"], r["status"]) for r in rows if r["panel"] == "holdout"))


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:4]), *sys.argv[4:])
