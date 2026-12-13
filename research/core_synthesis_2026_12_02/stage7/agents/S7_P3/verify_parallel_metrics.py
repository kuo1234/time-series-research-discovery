"""kuo check: parallel == serial with the real S4 harness (synthetic + 3 real series).

Real series are compared only as parallel-vs-serial metric values of fixed
zero-shot scores; no P2/P3/P4 output or decision is read.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / n) for n in ("S7_P2", "S7_P1", "S7_A4")]
import p2_eval  # noqa: E402
import p3_eval  # noqa: E402
import s7_a4_data  # noqa: E402
import s7_p1  # noqa: E402
import s7_parallel_metrics as par  # noqa: E402
import s7_streaming_scores as store  # noqa: E402

CORE = Path.home() / "core2612"
POOL = CORE / "S7/out/S7_A3_G1_PILOT025_20261210"
CODE = HERE.parents[2]


def bitwise(a, b):
    assert list(a) == list(b)
    for m in a:
        assert list(a[m]) == list(b[m])
        for sid in a[m]:
            assert a[m][sid].keys() == b[m][sid].keys()
            for k, v in a[m][sid].items():
                assert np.float64(v).tobytes() == np.float64(b[m][sid][k]).tobytes(), (m, sid, k)
    return sum(len(r) * 2 for r in a.values())


def decisions(metrics, records):
    out = {}
    for left in ("A", "B"):
        rows = {}
        for scope in ("overall", *p3_eval.STRATA):
            keep = {r["id"]: {"group_id": r["group_id"]} for r in records
                    if scope == "overall" or r["stratum"] == scope}
            delta = {s: metrics[left][s]["VUS-PR"] - metrics["C"][s]["VUS-PR"] for s in keep}
            rows[scope], _ = p3_eval._group_bootstrap_summary(delta, keep, name=scope, seed=104)
        out[left] = dict(rows=rows, decision=p3_eval.classify_p3_effect(
            rows["overall"], {k: rows[k] for k in p3_eval.STRATA}, holm_passed=True))
    return out


def timed(fn, **kw):
    t = time.monotonic()
    result = fn(**kw)
    return result, time.monotonic() - t


def main():
    provenance = json.loads((POOL / "s7_data_receipt_source_repair_20261212_retry3.json").read_bytes())
    loaded = s7_a4_data.load_s4_metrics_module(
        CODE / "stage4/harness", expected_sha256=provenance["s4_metrics_module_sha256"])
    harness = loaded.module
    inputs = CORE / "S7/inputs"
    pool, _ = s7_p1.build_cohort_metadata(inputs / "dev_series_v1.csv", inputs / "groups_v1.csv",
                                          inputs / "p5_training_lineage_exclusion_v1.csv")
    lengths = np.array([r["T"] for r in pool])
    rng = np.random.default_rng(104)
    # Synthetic: 36 series whose lengths are drawn from the pool's T distribution.
    records, labels, raw, scores = [], {}, {}, {"A": {}, "B": {}, "C": {}}
    for i, T in enumerate(rng.choice(lengths, 36)):
        sid = f"syn{i:02d}"
        y = np.zeros(T, dtype=np.uint8)
        for start in rng.integers(0, T - 50, 3):
            y[start:start + int(rng.integers(1, 40))] = 1
        records.append(dict(id=sid, group_id=f"g{i // 2}", stratum=p3_eval.STRATA[i % 3],
                            dataset="UCR-Archive-2021", T=int(T)))
        labels[sid] = y
        raw[sid] = np.cumsum(rng.normal(size=T)) + 5 * y
        for j, m in enumerate(scores):
            scores[m][sid] = (rng.random(T) + j * .3 * y).astype(np.float32)
    kw = dict(records=records, scores_by_method=scores, labels_by_id=labels,
              raw_x_by_id=raw, s4_metrics=harness)
    serial, t_serial = timed(par.SERIAL, **kw)
    parallel, t_parallel = timed(par.official_metrics_by_id, **kw)
    n_syn = bitwise(serial, parallel)
    d1, d2 = decisions(serial, records), decisions(parallel, records)
    assert json.dumps(d1, sort_keys=True) == json.dumps(d2, sort_keys=True)
    # Real: shortest, median and longest of the 589-ID pool (fixed zero-shot scores only).
    order = np.argsort(lengths, kind="stable")
    picks = [pool[i] for i in (order[0], order[len(order) // 2], order[-1])]
    loader = s7_a4_data.VerifiedRecordLoader(CORE / "S4_BENCH/data/series", loaded, provenance)
    rrec, rlab, rraw, rsc = [], {}, {}, {"B0": {}, "R2": {}, "B0__T7_k3": {}}
    for row in picks:
        sid = row["id"]
        record = loader(sid)
        folder = store.score_store_dir(POOL / "scores", sid)
        meta = json.loads((folder / "meta.json").read_bytes())
        for arm in rsc:
            a = np.load(folder / f"{arm}.npy", allow_pickle=False)
            assert store.sha256_array(a) == meta["point_scores"][arm]["point_score_sha256"]
            rsc[arm][sid] = a
        rrec.append(row)
        rlab[sid], rraw[sid] = record["label"].reshape(-1), record["x"].reshape(-1)
    kw = dict(records=rrec, scores_by_method=rsc, labels_by_id=rlab, raw_x_by_id=rraw,
              s4_metrics=harness)
    rs, rt_serial = timed(par.SERIAL, **kw)
    rp, rt_parallel = timed(par.official_metrics_by_id, **kw)
    n_real = bitwise(rs, rp)
    # LPT bound for 586-ish series with 12 workers, cost taken as proportional to T.
    bound = lengths.sum() / max(lengths.sum() / 12, lengths.max())
    print(json.dumps(dict(
        synthetic=dict(series=len(records), values=n_syn, bitwise_identical=True,
                       decisions_identical=True, decisions=[d1[k]["decision"] for k in d1],
                       serial_s=round(t_serial, 1), parallel_s=round(t_parallel, 1),
                       speedup=round(t_serial / t_parallel, 2)),
        real=dict(ids=[r["id"] for r in rrec], T=[r["T"] for r in rrec], values=n_real,
                  bitwise_identical=True, serial_s=round(rt_serial, 1),
                  parallel_s=round(rt_parallel, 1)),
        workers_now=par.worker_count(10**6), lpt_bound_12_workers=round(float(bound), 2)),
        indent=1))


if __name__ == "__main__":
    main()
