"""P4-A7.3(a). Run `plan` before `check` in the separate kuo scratch tree."""
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

CORE = Path.home() / "core2612"
ROOT = CORE / "S7_P2_RUN_20261212"
CODE = ROOT / "code"
OUT = CORE / "S7_AUDIT_FOLLOWUP_20261215"
PLAN = OUT / "sample.json"
TRAIN = ROOT / "s7_p2_nested_training_receipt.json"
CSV = ROOT / "evaluation/s7_p2_oof_metrics.csv"
INPUTS = CORE / "S7/inputs"
METHODS = ("P2", "APP", "gate-only", "P1", "B0")
KEYS = ("VUS-PR", "AUC-PR")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def plan():
    receipt = json.loads(TRAIN.read_bytes())
    with (INPUTS/"dev_series_v1.csv").open() as f:
        meta = {r["id"]: r for r in csv.DictReader(f)}
    folds = {s: r["fold"] for r in receipt["folds"] for s in r["test_ids"]}
    assert len(folds) == 586 and sorted(folds) == receipt["cohort_ids"]
    picks = []

    def add(sid, why, primary):
        picks.append(dict(id=sid, T=int(meta[sid]["T"]), fold=folds[sid],
                          reason=why, primary=primary))

    # Five triples + three supplements = 18 positions. Retain every position.
    # Nine balanced length picks for the separate 12-ID view: 3 of each rank.
    for k, selected in enumerate(("SM", "ML", "LS", "SM", "L"), 1):
        ids = sorted((s for s in folds if folds[s] == k), key=lambda s: (int(meta[s]["T"]), s))
        for rank, idx in zip("SML", (0, len(ids)//2, -1)):
            add(ids[idx], rank, rank in selected)
    for family in ("UCR", "OPPORTUNITY", "Stock"):
        add(min(s for s in folds if meta[s]["family"] == family), family, True)
    assert len({r["id"] for r in picks if r["primary"]}) == 12
    # Also cover the UCR stratum, distinct from TSB's UCR family.
    add(min(s for s in folds if s.startswith("UCR2021::")), "UCR2021-stratum", False)
    write(PLAN, dict(picks=picks, receipt_sha256=sha(TRAIN),
                     manifest_sha256=sha(INPUTS/"dev_series_v1.csv"),
                     rank_order="ascending (T,id); S=0, M=n//2, L=n-1"))
    print("fixed", len(picks), "positions;", len({r["id"] for r in picks}), "unique IDs")


def serial(rows, scores, labels, raw):
    import p2_eval
    import s4_metrics
    assert Path(p2_eval.official_metrics_by_id.__code__.co_filename).resolve() == (
        CODE/"stage7/agents/S7_P2/p2_eval.py")
    assert "s7_parallel_metrics" not in sys.modules
    ids = [r["id"] for r in rows]
    return p2_eval.official_metrics_by_id(
        records=rows, scores_by_method={m: {s: scores[m][s] for s in ids} for m in METHODS},
        labels_by_id={s: labels[s] for s in ids}, raw_x_by_id={s: raw[s] for s in ids},
        s4_metrics=s4_metrics)


def check():
    import numpy as np
    sys.path[:0] = [str(CODE/"stage7/agents/S7_P2"), str(CODE/"stage4/harness")]
    import p2_data
    import s4_metrics
    from s7_a4_data import npz_path

    fixed = json.loads(PLAN.read_bytes())
    assert fixed["receipt_sha256"] == sha(TRAIN)
    assert fixed["manifest_sha256"] == sha(INPUTS/"dev_series_v1.csv")
    receipt = json.loads(TRAIN.read_bytes())
    assert receipt["evaluation_engine"] == "parallel_shadow"
    picks = fixed["picks"]
    ids = sorted({r["id"] for r in picks})
    files = [INPUTS/name for name in ("dev_series_v1.csv", "groups_v1.csv",
                                      "p5_training_lineage_exclusion_v1.csv")]
    pool, _ = p2_data.s7.build_cohort_metadata(*files)
    rows = [r for r in pool if r["id"] in ids]
    assert sorted(r["id"] for r in rows) == ids
    files += [TRAIN, CSV, PLAN, CODE/"stage7/agents/S7_P2/p2_eval.py",
              CODE/"stage4/harness/s4_metrics.py", Path(__file__).resolve()]
    hashes = {str(p.relative_to(CORE)): sha(p) for p in files}
    raw, labels, scores = {}, {}, {}
    series = CORE/"S4_BENCH/data/series"
    for sid in ids:
        path = npz_path(series, sid)
        hashes[str(path.relative_to(CORE))] = sha(path)
        rec = s4_metrics.load_record(series, sid)
        labels[sid], raw[sid] = rec["label"].reshape(-1), rec["x"].reshape(-1)
    for method in METHODS:
        entry = (receipt["score_files"] | receipt["baseline_score_files"])[method]
        path = ROOT/"oof_scores"/f"{method}.npz"
        assert path.samefile(entry["path"]) and sha(path) == entry["sha256"]
        hashes[str(path.relative_to(CORE))] = entry["sha256"]
        with np.load(path, allow_pickle=False) as z:
            scores[method] = {s: z[s] for s in ids}

    # Five independent serial calls, one per fold. No patch or parallel evaluator.
    fold = {r["id"]: r["fold"] for r in picks}
    children = []
    for k in range(1, 6):
        pid = os.fork()
        if pid == 0:
            part = serial([r for r in rows if fold[r["id"]] == k], scores, labels, raw)
            write(OUT/f"fold_{k}.json", part)
            os._exit(0)
        children.append(pid)
    statuses = [os.waitpid(pid, 0)[1] for pid in children]
    assert not any(statuses)
    actual = {}
    for k in range(1, 6):
        part = json.loads((OUT/f"fold_{k}.json").read_bytes())
        for m in METHODS:
            for s, values in part[m].items():
                actual[s, m] = values
    with CSV.open() as f:
        ref = {}
        for r in csv.DictReader(f):
            if r["id"] in ids:
                key = r["id"], r["method"]
                assert key not in ref
                ref[key] = {metric: float(r[metric]) for metric in KEYS}
    assert set(actual) == set(ref) == {(s, m) for s in ids for m in METHODS}

    def summary(subset):
        pairs = [(actual[s, m][key], ref[s, m][key])
                 for s in sorted(subset) for m in METHODS for key in KEYS]
        return dict(ids=len(subset), values=len(pairs),
                    mismatches=sum(struct.pack(">d", a) != struct.pack(">d", b) for a,b in pairs),
                    max_abs_error=max(abs(a-b) for a,b in pairs))
    result = dict(primary12=summary({r["id"] for r in picks if r["primary"]}),
                  all_requested=summary({r["id"] for r in picks[:-1]}),
                  all_checked=summary(ids), per_id={s: summary([s]) for s in ids},
                  input_sha256=hashes, methods=METHODS, metrics=KEYS, plan_sha256=sha(PLAN))
    write(OUT/"serial_result.json", result)
    print(result["primary12"], result["all_requested"], result["all_checked"])


if __name__ == "__main__":
    {"plan": plan, "check": check}[sys.argv[1]]()
