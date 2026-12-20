"""Check every receipt, then commit predictions and publish an external digest."""

import argparse
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import gzip
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cohorts
import scores


def _field(x):
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            raise ValueError("Nonfinite prediction field")
        return format(x, ".17g")
    return x


def _writer(stack, path, columns):
    f = stack.enter_context(path.open("wb"))
    gz = stack.enter_context(gzip.GzipFile(filename="", fileobj=f, mode="wb", compresslevel=6, mtime=0))
    text = stack.enter_context(io.TextIOWrapper(gz, encoding="utf-8", newline=""))
    writer = csv.writer(text, lineterminator="\n")
    assert not {"batch", "key"}.intersection(columns)
    writer.writerow(["batch", "key", *columns])

    return text.write


def _csv(m, rows, columns):
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    names = set(columns)
    for row in rows:
        if isinstance(row, dict):
            if row.keys() != names:
                raise ValueError("Inconsistent prediction row keys")
            row = [row[c] for c in columns]
        if len(row) != len(columns):
            raise ValueError("Inconsistent prediction row size")
        writer.writerow([m["cohort"], m["key"], *map(_field, row)])
    return text.getvalue()


def _predict(job):
    import detect
    work, m, receipt = job
    points = scores.read(work, m)
    assert scores.digest(work / "local" / (m["key"] + ".npz")) == receipt["npz_sha256"]
    assert receipt["scores"] == {k: scores.sha(v.tobytes()) for k, v in points.items()}
    a, b = detect.predict(points, m["T"])
    return _csv(m, a, detect.ALARM_COLUMNS), _csv(m, b, detect.MARKER_COLUMNS)


def run(work, workers=1):
    seal = work / "seal.json"
    if seal.exists():
        raise FileExistsError("Refusing to overwrite seal")
    import detect
    start = datetime.now(timezone.utc).isoformat()
    cfg = work / "predict_config.json"
    spec = json.loads(cfg.read_bytes())
    batch = spec["batch"]
    assert spec["plan_sha"] == scores.PLAN_SHA and spec["seed"] == cohorts.SEEDS[batch]
    scores.verify_code(spec)
    code = scores.code_hashes()
    manifest = work / "manifest.csv"
    d = scores.read_manifest(manifest)
    expected = cohorts.manifest(batch)
    assert list(d) == list(expected)
    assert scores.manifest_hash(d) == spec["manifest_sha256"] == scores.manifest_hash(expected)
    if not d.status.isin(["ok", "resumed"]).all():
        raise ValueError("INCOMPLETE: unresolved manifest rows")
    for ext in (".json", ".npz"):
        if {p.stem for p in (work / "local").glob("*" + ext)} != set(d.key):
            raise ValueError("INCOMPLETE: missing or unexpected local files")
    receipts = []
    for m in d.to_dict("records"):
        points = scores.read(work, m)
        receipt = scores.receipt(work / "local" / (m["key"] + ".npz"), m, points)
        receipt["arrays"] = {k: dict(dtype=a.dtype.str, shape=list(a.shape)) for k, a in points.items()}
        receipts.append(receipt)

    files = ("alarms.csv.gz", "markers.csv.gz")
    dest = work / "predictions"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        scratch = Path(tmp)
        with ExitStack() as stack:
            alarms = _writer(stack, scratch / files[0], detect.ALARM_COLUMNS)
            markers = _writer(stack, scratch / files[1], detect.MARKER_COLUMNS)
            jobs = [(work, m, r) for m, r in zip(d.to_dict("records"), receipts, strict=True)]
            ordered = map if workers == 1 else stack.enter_context(mp.Pool(workers)).imap
            for a, b in ordered(_predict, jobs):
                alarms(a)
                markers(b)
        predictions = {name: scores.digest(scratch / name) for name in files}
        assert code == scores.code_hashes()
        payload = dict(batch=batch, plan_sha=spec["plan_sha"], impl_sha=spec["impl_sha"],
            method="AD-v1: A+D forward; LGM_0; F/Bi; alpha=0.1,0.01,0.001",
            config=spec, code=code, predict_config_sha256=scores.digest(cfg),
            manifest=d.to_dict("records"), manifest_sha256=scores.digest(manifest),
            receipts=receipts, predictions=predictions, success=d.key.tolist(), failed=[],
            resumed=d.loc[d.status == "resumed", "key"].tolist(), start_utc=start,
            end_utc=datetime.now(timezone.utc).isoformat())
        pending = scratch / "seal.json"
        pending.write_bytes(scores.dump(payload))
        for name in files:
            (scratch / name).replace(dest / name)
        os.link(pending, seal)
    h = scores.digest(seal)
    scores.atomic(work / "seal.json.sha256", f"{h}  seal.json\n".encode())
    print("SEALED", batch, len(d), h, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 18), default=12)
    args = p.parse_args()
    run(args.work, args.workers)
