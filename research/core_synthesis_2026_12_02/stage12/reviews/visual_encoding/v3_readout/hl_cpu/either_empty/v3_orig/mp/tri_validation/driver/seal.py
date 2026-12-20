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
    work, m, calibration, expected = job
    points, receipt = scores.read(work, m, with_receipt=True)
    if expected and scores.sha(scores.dump(receipt)) != expected:
        raise ValueError("Receipt changed since prediction")
    receipt["arrays"] = {k: dict(dtype=a.dtype.str, shape=list(a.shape)) for k, a in points.items()}
    a, b, c = detect.predict(points, m["T"], calibration)
    return (receipt, _csv(m, a, detect.ALARM_COLUMNS), _csv(m, b, detect.MARKER_COLUMNS),
            _csv(m, c, detect.DECISION_COLUMNS))


def resources(work, d):
    log = work / "predict.log"
    rows = [json.loads(line) for line in log.read_bytes().splitlines()] if log.exists() else []
    completed = {r["key"]: r for r in rows if r["event"] == "series" and r["status"] == "ok"}
    stats = dict(windows=int(d.windows.sum()), encoded_series=len(d)*2,
                 encoded_windows=int(d.windows.sum())*2, attempts=sum(r["event"] == "start" for r in rows),
                 failed_attempts=sum(r["event"] == "failed" for r in rows),
                 unlogged_series=len(set(d.key)-completed.keys()),
                 peak_bytes=max((r.get("peak_bytes", 0) for r in rows), default=0),
                 reserved_bytes=max((r.get("reserved_bytes", 0) for r in rows), default=0))
    if rows:
        stats.update(start_utc=rows[0]["utc"], end_utc=rows[-1]["utc"],
                     elapsed_seconds=(datetime.fromisoformat(rows[-1]["utc"]) -
                                      datetime.fromisoformat(rows[0]["utc"])).total_seconds())
    for name in ("full", "v3"):
        views = [r["views"][name] for r in completed.values()]
        stats[name] = dict(series=len(d), windows=stats["windows"],
                           seconds=sum(v["seconds"] for v in views),
                           peak_bytes=max((v["peak_bytes"] for v in views), default=0),
                           reserved_bytes=max((v["reserved_bytes"] for v in views), default=0))
    stats["encode_seconds"] = stats["full"]["seconds"] + stats["v3"]["seconds"]
    return stats, {k: r["receipt_sha256"] for k, r in completed.items()}


def run(work, workers=1, calibration=None):
    seal = work / "seal.json"
    if seal.exists() or (work / "seal.json.sha256").exists():
        raise FileExistsError("Refusing to overwrite seal")
    import calibrate
    import detect
    start = datetime.now(timezone.utc).isoformat()
    cfg = work / "predict_config.json"
    spec = json.loads(cfg.read_bytes())
    batch = spec["batch"]
    assert batch in cohorts.PLAN["seeds"]
    assert spec["plan_sha"] == scores.PLAN_SHA and spec["seed"] == cohorts.SEEDS[batch]
    protocol_hash = scores.digest(cohorts.PROTOCOL)
    assert spec["protocol_sha256"] == protocol_hash
    path = Path(calibration if calibration is not None else calibrate.PATH)
    cal_hash = calibrate.digest(path) if calibration is not None or path.exists() else None
    if spec.get("calibration_sha256", cal_hash) != cal_hash:
        raise ValueError("Calibration changed since prediction")
    cal = calibrate.load(path) if cal_hash and batch in cohorts.PLAN["synthetic"]["primary_batches"] else None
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
    stats, hashes = resources(work, d)
    if batch in cohorts.FORMAL and (not stats["attempts"] or not hashes):
        raise ValueError("Missing prediction log or receipt hashes")
    receipts = []
    files = ("alarms.csv.gz", "markers.csv.gz", "decisions.csv.gz")
    dest = work / "predictions"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        scratch = Path(tmp)
        with ExitStack() as stack:
            alarms = _writer(stack, scratch / files[0], detect.ALARM_COLUMNS)
            markers = _writer(stack, scratch / files[1], detect.MARKER_COLUMNS)
            decisions = _writer(stack, scratch / files[2], detect.DECISION_COLUMNS)
            jobs = [(work, m, cal, hashes.get(m["key"])) for m in d.to_dict("records")]
            ordered = map if workers == 1 else stack.enter_context(mp.Pool(workers)).imap
            for receipt, a, b, c in ordered(_predict, jobs):
                receipts.append(receipt)
                alarms(a)
                markers(b)
                decisions(c)
        predictions = {name: scores.digest(scratch / name) for name in files}
        assert code == scores.code_hashes()
        assert cal_hash == (calibrate.digest(path) if path.exists() else None)
        assert protocol_hash == scores.digest(cohorts.PROTOCOL)
        assert scores.dump(spec) == cfg.read_bytes() and d.to_csv(index=False).encode() == manifest.read_bytes()
        payload = dict(batch=batch, plan_sha=spec["plan_sha"], impl_sha=spec["impl_sha"],
            method="tri-v1: AB3P_Bi vs ORIG_Bi; raw; author F1-max",
            protocol_sha256=protocol_hash, calibration_sha256=cal_hash, resources=stats,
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
    p.add_argument("--workers", type=int, choices=range(1, 18), default=6)
    p.add_argument("--calibration", type=Path, help="default: calibrate.PATH")
    args = p.parse_args()
    run(args.work, args.workers, args.calibration)
