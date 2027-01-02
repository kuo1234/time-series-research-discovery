"""Optional, separately seeded matched synthetic validation. No upload or network."""

import argparse
import json
import platform
import tempfile
import zipfile
from pathlib import Path

import evaluate as ev
import matplotlib
import numpy as np
import pandas as pd
import scipy
import signals as sg
import torch
from signals import BASE, cohort, trial

import encode  # isort: skip


def dump(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()


def cases(mode):
    # No overlap in RNG seeds or identifiers with the original stress run.
    seed = 2026122001 if mode == "smoke" else 2026122002
    old = cohort.SEED
    try:
        cohort.SEED = seed
        for i, (m, x, y) in enumerate(cohort.stress()):
            if mode == "smoke" and i >= 2:
                break
            m = m.copy()
            for name in ("key", "pair"):
                m[name] = cohort.sha(f"mp/{seed}/{m[name]}".encode())[:24]
            yield m, x, y
    finally:
        cohort.SEED = old


def config(mode, evaluator, device, batch):
    assert cohort.digest(evaluator) == trial.EVALUATOR
    code = [Path(k.__file__) for k in (encode, sg, ev, trial, sg.ms, cohort, encode.s4)]
    code.extend(
        [
            Path(__file__),
            BASE.parent / "review" / "points.py",
            BASE.parent / "review" / "audit.py",
        ]
    )
    return {
        "mode": mode,
        "seed": 2026122001 if mode == "smoke" else 2026122002,
        "device": device,
        "batch": batch,
        "python": platform.python_version(),
        "packages": {
            k.__name__: k.__version__ for k in (torch, np, pd, scipy, matplotlib)
        },
        "device_type": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "weights": encode.WEIGHTS,
        "evaluator": trial.EVALUATOR,
        "code": {p.name: cohort.digest(p) for p in code},
    }


def receipt(work, m):
    dest = work / "local"
    v = sg.read(dest, m)
    assert set(v) == set(ev.DETECTORS + ev.OTHERS)
    info = json.loads((dest / (m["key"] + ".json")).read_text())
    info["pair"] = m["pair"]
    return info


def predict(args):
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    dest = work / "local"
    spec = config(args.mode, args.evaluator, args.device, args.batch)
    if (work / "seal.json").exists():
        raise ValueError("Already sealed. Use evaluate or a new directory.")
    cfg = work / "config.json"
    if cfg.exists():
        assert cfg.read_bytes() == dump(spec)
    else:
        assert not list(work.iterdir())
        cfg.write_bytes(dump(spec))
    dest.mkdir(exist_ok=True)
    eu = trial.load_eu(args.evaluator)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    weights = encode.load(args.model, args.device)
    rows = []
    for meta, x, _ in cases(args.mode):
        k = meta["key"]
        if not (dest / (k + ".json")).exists():
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                scratch = Path(tmp)
                scores = {}
                for view in ("full", "v3"):
                    encode.encode(meta, x, view, weights, scratch, args.batch)
                    path = scratch / (k + "_" + view + ".npy")
                    scores.update(sg.project_file(path, meta, eu, view == "v3"))
                sg.store(dest, meta, scores)
        rows.append(receipt(work, meta))
    assert len(rows) == (2 if args.mode == "smoke" else 576)
    seal = work / "seal.json"
    seal.write_bytes(dump({"config": spec, "receipts": rows}))
    print(args.mode, "sealed", len(rows), cohort.digest(seal), flush=True)


def test_items(work, mode, receipts):
    for (m, _, y), r in zip(cases(mode), receipts, strict=True):
        assert receipt(work, m) == r
        yield m, y, sg.read(work / "local", m)


def pair_stats(detail, mode):
    # Both sides get the same event location, for evaluation only.
    pos = {}
    for m, _, y in cases(mode):
        if y.any():
            lo, hi = trial.intervals(y)[0]
            pos[m["pair"]] = (int(lo), int(hi))
    assert len(pos) == (1 if mode == "smoke" else 288)
    rows = []
    for m, _, y in cases(mode):
        lo, hi = pos[m["pair"]]
        rows.append([m["key"], m["pair"], hi - lo, m["T"], int(y.any())])
    roster = pd.DataFrame(rows, columns=["key", "pair", "width", "T", "injected"])
    fixed = detail[detail.alpha == 0.1].merge(roster, on="key", validate="many_to_one")
    assert fixed.groupby(["pair", "arm"]).size().eq(2).all()
    group = ["arm", "T", "width", "injected"]
    tab = fixed.groupby(group)[ev.MEASURES].sum()
    tab["n"] = fixed.groupby(group).size()
    return tab.reset_index()


def evaluate(args):
    work = args.work
    seal = work / "seal.json"
    if cohort.digest(seal) != args.expected:
        raise ValueError("Prediction seal does not match the recorded SHA-256")
    obj = json.loads(seal.read_bytes())
    spec = obj["config"]
    mode = spec["mode"]
    assert config(mode, args.evaluator, spec["device"], spec["batch"]) == spec
    assert (work / "config.json").read_bytes() == dump(spec)
    items = test_items(work, mode, obj["receipts"])
    sets = (
        {"smoke": cohort.FAMILIES[:1]}
        if mode == "smoke"
        else {"new_pairs": cohort.FAMILIES}
    )
    out, detail = ev.tables(items, trial.load_eu(args.evaluator), sets)
    out["duration"] = pair_stats(detail, mode)
    folder = work / "tables"
    ev.save(out, folder)
    files = sorted(folder.glob("*.csv")) + [seal, work / "config.json"]
    sums = "".join(f"{cohort.digest(p)}  {p.relative_to(work)}\n" for p in files)
    (work / "SHA256SUMS").write_text(sums)
    archive = work / ("mp_" + mode + ".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in [*files, work / "SHA256SUMS"]:
            z.write(path, path.relative_to(work))
    archive.with_suffix(".zip.sha256").write_text(
        f"{cohort.digest(archive)}  {archive.name}\n"
    )
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(
            cohort.sha(z.read(str(p.relative_to(work)))) == cohort.digest(p)
            for p in files
        )
    print("Verified", archive, cohort.digest(archive))


@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("evaluator", type=Path)
    cmd = parser.add_subparsers(dest="action", required=True)
    p = cmd.add_parser("predict")
    p.add_argument("model", type=Path)
    p.add_argument("--mode", choices=["smoke", "full"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--batch", type=int, default=16)
    e = cmd.add_parser("evaluate")
    e.add_argument("expected")
    args = parser.parse_args()
    if args.action == "predict":
        predict(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
