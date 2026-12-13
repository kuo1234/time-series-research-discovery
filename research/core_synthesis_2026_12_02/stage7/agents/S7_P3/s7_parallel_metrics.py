"""Process-parallel drop-in for ``p2_eval.official_metrics_by_id``; no math changes.

Each worker calls the original serial function on exactly one record, so every
value comes from the same code on the same inputs (single-threaded BLAS/OpenMP,
as in the parent). Results are reassembled in the original record order.
Bootstrap, decisions and Holm run afterwards, unchanged, in the parent.
Workers are forked so the harness object (module, wrapper class or closure) and
the score maps are inherited rather than pickled; only an index goes out and a
small metric dict comes back.
"""
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np

import p2_eval

SERIAL = getattr(p2_eval.official_metrics_by_id, "serial",
                 p2_eval.official_metrics_by_id)
MAX_WORKERS = 12
MIN_RAM_GIB = 6.0
PER_WORKER_GIB = 1.0
_JOB = None


def available_gib():
    with open("/proc/meminfo") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def worker_count(n_tasks, maximum=MAX_WORKERS):
    idle = (os.cpu_count() or 1) - math.ceil(os.getloadavg()[0]) - 2
    ram = int((available_gib() - MIN_RAM_GIB) // PER_WORKER_GIB)
    return max(1, min(maximum, idle, ram, n_tasks))


def _init():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def _one(index):
    serial, records, scores, labels, raw, harness = _JOB
    row = records[index]
    sid = str(row["id"])
    return serial(records=[row],
                  scores_by_method={m: {sid: s[sid]} for m, s in scores.items()},
                  labels_by_id={sid: labels[sid]}, raw_x_by_id={sid: raw[sid]},
                  s4_metrics=harness)


def official_metrics_by_id(*, records, scores_by_method, labels_by_id, raw_x_by_id,
                           s4_metrics, max_workers=MAX_WORKERS):
    global _JOB
    records = list(records)
    kwargs = dict(records=records, scores_by_method=scores_by_method,
                  labels_by_id=labels_by_id, raw_x_by_id=raw_x_by_id, s4_metrics=s4_metrics)
    # Whole-cohort ID contract, identical messages to the serial function.
    ids = {str(row["id"]) for row in records}
    if not ids or set(labels_by_id) != ids or set(raw_x_by_id) != ids:
        raise p2_eval.P2EvaluationError("record/label/raw-series ID sets differ")
    for method, score_map in scores_by_method.items():
        if set(map(str, score_map)) != ids:
            raise p2_eval.P2EvaluationError(f"{method}: score IDs differ from the common cohort")
    while available_gib() < MIN_RAM_GIB:
        print("parallel metrics: waiting for >= 6 GiB available RAM", flush=True)
        time.sleep(30)
    workers = worker_count(len(records), max_workers)
    if workers < 2 or _JOB is not None:
        return SERIAL(**kwargs)
    # Longest series first for load balance; collection is by original index.
    order = sorted(range(len(records)),
                   key=lambda i: -np.size(labels_by_id[str(records[i]["id"])]))
    _JOB = (SERIAL, records, scores_by_method, labels_by_id, raw_x_by_id, s4_metrics)
    started = time.monotonic()
    try:
        pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"),
                                   initializer=_init)
        try:
            futures = {i: pool.submit(_one, i) for i in order}
            parts = [futures[i].result() for i in range(len(records))]
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
    except BrokenProcessPool as exc:
        # Infrastructure failure only (e.g. a killed worker): same function, serially.
        print(f"parallel metrics: pool broke ({exc!r}); recomputing serially", flush=True)
        return SERIAL(**kwargs)
    finally:
        _JOB = None
    output = {method: {} for method in scores_by_method}
    for row, part in zip(records, parts):
        sid = str(row["id"])
        for method in scores_by_method:
            output[method][sid] = part[method][sid]
    print(f"parallel metrics: {len(records)} series x {len(scores_by_method)} methods, "
          f"{workers} workers, {time.monotonic() - started:.1f}s", flush=True)
    return output


official_metrics_by_id.serial = SERIAL


def install():
    """Route every ``p2_eval.official_metrics_by_id`` caller through the pool."""
    p2_eval.official_metrics_by_id = official_metrics_by_id
    return official_metrics_by_id
