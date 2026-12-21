"""Development-only byte checks on archived inputs. No annotations or detections."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import scores


def compare(old, work, near=False):
    seal = json.loads((old/"seal.json").read_bytes())
    assert seal["batch"] == ("R_P11" if near else "S4")
    assert (old/"seal.json.sha256").read_text().split()[0] == scores.digest(old/"seal.json")
    records = {r["key"]: r for r in seal["receipts"]}
    keys = {p.stem for p in (work/"local").glob("*.npz")}
    assert len(keys) == (8 if near else 576)
    assert keys == {p.stem for p in (work/"local").glob("*.json")}
    totals = {}
    for key in sorted(keys):
        path = work/"local"/(key+".npz")
        ref = records[key]
        assert ref["npz_sha256"] == scores.digest(path)
        assert path.read_bytes() == (old/"local"/path.name).read_bytes()
        row = json.loads(path.with_suffix(".json").read_bytes())
        counts = row.pop("nonfinite") if near else row["nonfinite"]
        assert bool(counts) == near
        for name, n in counts.items():
            totals[name] = totals.get(name, 0) + n
        assert row == {k: v for k, v in ref.items() if k != "arrays"}
        assert scores.dump(row) == (old/"local"/(key+".json")).read_bytes()
        scores.read(work, dict(row, cohort=seal["batch"]))
    print("PASS exact NPZ, old sidecar bytes and score arrays", len(keys), len(keys)*len(scores.NAMES),
          "nonfinite", totals)


def near_constant(old, work, names, model, eu):
    import predict
    import real
    import torch

    assert len(set(names)) == 8
    work.mkdir()
    predict.cuda_setup()
    weights = predict.encode.load(model, "cuda")
    evaluator = predict.trial.load_eu(eu)
    with torch.inference_mode(), ThreadPoolExecutor(1) as renderer:
        for m, x, extra in real.rows("R_P11"):
            if extra["name"] not in names:
                continue
            z, points, counts = predict.encode.normalize(x), {}, {}
            for v3, images in ((False, predict.full(z)), (True, predict.encode.v3(z))):
                raw = predict.tokens(images, m["windows"], 16, weights, renderer)
                points.update(predict.project(raw, len(x), evaluator, v3, counts))
            scores.store(work, m, points, counts)
    compare(old, work, True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--near", nargs=8)
    p.add_argument("--model", type=Path)
    p.add_argument("--eu", type=Path)
    args = p.parse_args()
    if args.near:
        near_constant(args.old, args.work, args.near, args.model, args.eu)
    else:
        compare(args.old, args.work)
