"""One-shot kuo Phase 3 coordinator. --dry-run uses only CPU fixtures."""
import argparse
import json
import os
from pathlib import Path
import signal
import time
import traceback

import numpy as np

import p3_eval
import p3_isolated as jobs
import p3_pipeline as fit
import p3_preflight
import p2_data as data
import p2_model
import s7_a4_data
import s7_p1
import s7_parallel_metrics
import s7_p2_crosscheck

CORE = Path.home() / "core2612"
ROOT = CORE / "S7_P3_RUN_20261212"
P2 = CORE / "S7_P2_RUN_20261212"
POOL = CORE / "S7/out/S7_A3_G1_PILOT025_20261210"
PHASE1 = POOL / "a4_unlock_prep_4a71501/formal-output/s7_a4_result.json"
TOKENS = CORE / "S7_P2_A3_tokens_kuo_20261211/tokens"
METRICS = Path(__file__).resolve().parents[3] / "stage4/harness"


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def wait_for_p2(path):
    while True:
        if path.exists():
            status = read(path)
            if status["status"] == "P2_FAILED":
                raise RuntimeError(f"P2_FAILED: {status.get('error', path)}")
            if status["status"] == "P2_COMPLETE":
                return status
        time.sleep(30)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def formal_inputs(status):
    receipt = read(Path(status["training_receipt"]))
    p2_path = Path(status["oof_predictions_path"])
    source = receipt["score_files"]["P2"]
    if (status["synthetic"] or not p2_path.samefile(source["path"])
            or data.file_sha256(p2_path) != source["sha256"]):
        raise ValueError("P2 OOF prediction file differs from training receipt")
    if not PHASE1.samefile(status["phase1_result"]):
        raise ValueError("unexpected Phase 1 source")
    phase1 = read(PHASE1)
    inputs = CORE / "S7/inputs"
    pool, _ = s7_p1.build_cohort_metadata(
        inputs / "dev_series_v1.csv", inputs / "groups_v1.csv",
        inputs / "p5_training_lineage_exclusion_v1.csv")
    kept = set(receipt["cohort_ids"])
    records = [row for row in pool if row["id"] in kept]
    ids = [row["id"] for row in records]
    data.validate_phase1_oof(phase1, records)
    if (len(pool) != 589 or set(ids) != kept
            or set(fit.p2_pipeline.token_pool_ids(ids, phase1)) != {r["id"] for r in pool}):
        raise ValueError("Phase 1/P2 common cohort mismatch")
    aggregate = Path(receipt["token_aggregate_receipt"]["path"])
    store = data.a4.PointScoreStore(POOL / "scores", records)
    data_receipt = read(POOL / "s7_data_receipt_source_repair_20261212_retry3.json")
    metrics = s7_a4_data.load_s4_metrics_module(
        METRICS, expected_sha256=data_receipt["s4_metrics_module_sha256"])
    loader = s7_a4_data.VerifiedRecordLoader(
        CORE / "S4_BENCH/data/series", metrics, data_receipt)
    labels, raw, tokens = {}, {}, {}
    for i, row in enumerate(pool):
        if i % 25 == 0:
            jobs.check_ram()
        sid = row["id"]
        tokens[sid] = data.load_column_token(TOKENS, sid)
        if tokens[sid]["length"] != row["T"]:
            raise ValueError(f"{sid}: token length mismatch")
        if sid not in kept:
            continue
        entry = loader(sid)
        labels[sid], raw[sid] = entry["label"].reshape(-1), entry["x"].reshape(-1)
    config = dict(records=records, phase1_result=phase1, point_score_store=store,
                  labels_by_id=labels, token_inputs_by_id=tokens,
                  phase1_result_sha256=data.file_sha256(PHASE1),
                  token_aggregate_receipt=aggregate, device="cuda")
    parity = dict(expected_p2_training_receipt=receipt,
                  token_aggregate_receipt_sha256=data.file_sha256(aggregate))
    return config, parity, raw, metrics.module, p2_path


def fixture(root):
    import test_s7_p2_synthetic as synth
    directory = root / "p2"
    directory.mkdir()
    records = synth.synthetic_records()
    scores = {r["id"]: np.linspace(0, 1, r["T"], dtype=np.float32) for r in records}
    np.savez(directory / "P2.npz", **scores)
    save(directory / "STATUS.json", {"status": "P2_COMPLETE",
                                    "oof_predictions_path": str(directory / "P2.npz")})
    return directory


def synthetic_inputs(root, status):
    import test_s7_p2_synthetic as synth
    records = synth.synthetic_records()
    phase1 = synth.make_phase1_result(records)
    phase1["cohort"].update(n_pool=len(records)+1, zero_event_removed_ids=["zero"],
                            n_zero_event_removed=1, excluded=[], n_excluded=0)
    rng = np.random.default_rng(20261208)
    raw = {r["id"]: rng.normal(size=r["T"]) for r in records}
    labels = {sid: np.zeros(len(x), dtype=np.uint8) for sid, x in raw.items()}
    for y in labels.values():
        y[95:125] = 1
    config = dict(records=records, phase1_result=phase1,
                  point_score_store=synth.SyntheticPointStore(records),
                  labels_by_id=labels,
                  token_inputs_by_id=synth.synthetic_token_inputs(records + [{"id": "zero"}]),
                  allow_synthetic_context=True, device="cpu",
                  recipe=p2_model.TrainingRecipe(epochs=1, batch_size=4,
                                                 windows_per_group_per_epoch=4))
    metrics = s7_a4_data.load_s4_metrics_module(METRICS).module
    return config, {}, raw, metrics, Path(status["oof_predictions_path"])


def seed_outputs(rows):
    result = {seed: {} for seed in fit.SEEDS}
    if len(rows) != 15:
        raise ValueError("incomplete nested fits")
    for row in rows:
        scores = load_npz(row["seed_score_file"])
        target = result[row["seed"]]
        if set(scores) != set(row["test_ids"]) or target.keys() & scores.keys():
            raise ValueError("invalid held-out seed scores")
        target.update(scores)
    return result


def execute(root, dry, report):
    if not dry and (root / "preflight.json").exists():
        preflight = read(root / "preflight.json")
    else:
        report("P3_BENCHMARK")
        preflight = jobs.benchmark(dry)
        save(root / "preflight.json", preflight)
    bench = preflight["batch_benchmark"]
    report("P3_BENCHMARK_MEASURED", benchmark=bench)
    if not dry:
        p3_preflight.validate_synthetic_preflight(preflight)
    report("P3_WAITING_P2")
    upstream = fixture(root) if dry else P2
    status = wait_for_p2(upstream / "STATUS.json")
    report("P3_LOADING_INPUTS")
    config, parity, raw, metrics, path = (
        synthetic_inputs(root, status) if dry else formal_inputs(status))
    config.update(output_dir=root, isolated=True, runtime_check=jobs.check_ram,
                  synthetic_preflight_receipt=preflight)
    scores = {"P2": load_npz(path)}
    if set(scores["P2"]) != set(raw):
        raise ValueError("P2 OOF IDs differ from P3")
    report("P3_P2_CROSSCHECK")
    crosscheck = dict(records=config["records"], scores_by_method={"P2": scores["P2"]},
                      labels_by_id=config["labels_by_id"], raw_x_by_id=raw, s4_metrics=metrics)
    reference = (s7_p2_crosscheck.synthetic_reference(root / "upstream_evaluation.json",
                                                     **crosscheck)
                 if dry else status["evaluation"])
    report("P3_P2_CROSSCHECK", p2_crosscheck=s7_p2_crosscheck.check(
        **crosscheck, evaluation_path=reference))
    seeds, pairs, gates, oof = {}, {}, {}, {}
    for arm in fit.ARMS:
        report("P3_NESTED", arm=arm, p2_oof_path=str(path))
        output = fit.run_nested_training(arm=arm, **config, **parity)
        rows = output["receipt"]["training"]
        seeds[arm] = seed_outputs(rows)
        scores[arm] = output["scores_by_arm"]
        oof[arm] = output["receipt"]["score_files"]["P2"]["path"]
        if arm == "P3-RANK":
            scores.update(output["baseline_scores"])
            pairs[arm] = [{k: row[k] for k in ("outer_fold", "seed", "epoch_pair_statistics")}
                          for row in rows]
        else:
            gates[arm] = output["gates_by_arm"]
    report("P3_EVALUATING", arm=None, oof_scores=oof,
           incart="NOT_MET_UNAVAILABLE")
    evaluation = p3_eval.evaluate_oof(
        scores_by_method=scores, labels_by_id=config["labels_by_id"],
        raw_x_by_id=raw, records=config["records"], s4_metrics=metrics,
        gates_by_arm=gates, seed_scores_by_arm=seeds, pair_statistics_by_arm=pairs)
    if not dry:
        p2 = read(Path(status["evaluation"]))["per_id_metrics"]["P2"]
        for row in config["phase1_result"]["outer"]["oof"]:
            sid = row["id"]
            for method, expected in (("P2", p2[sid]["VUS-PR"]), ("B0", row["B0_VUS-PR"]),
                                     ("P1", row["combo_VUS-PR"])):
                actual = evaluation["per_id_metrics"][method][sid]["VUS-PR"]
                if not np.isclose(actual, expected, atol=1e-12, rtol=1e-12):
                    raise ValueError(f"{method}/{sid}: upstream VUS-PR mismatch")
    result = root / "s7_p3_oof_evaluation.json"
    save(result, evaluation)
    decisions = {a: evaluation["primary_arm_minus_P2"][a]["decision"] for a in fit.ARMS}
    checkpoints = {}
    for arm in fit.ARMS:
        report("P3_FINAL", arm=arm, phase3_result_path=str(result), decisions=decisions)
        final = fit.train_final_models(arm=arm, **config)
        files = {r["seed"]: r["checkpoint"] for r in final["training"]}
        if set(files) != set(fit.SEEDS) or not all(Path(p).is_file() for p in files.values()):
            raise ValueError(f"{arm}: incomplete final checkpoints")
        checkpoints[arm] = files
    report("P3_COMPLETE", arm=None, final_checkpoints=checkpoints)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    dry = parser.parse_args().dry_run
    s7_parallel_metrics.install()
    root = ROOT / "dry-run" if dry else ROOT
    root.mkdir(exist_ok=True)
    state = {"pid": os.getpid(), "synthetic": dry}
    (root / "started.pid").open("x").write(f"{os.getpid()}\n")

    def report(status, **extra):
        state.update(status=status, updated_unix=time.time(), **extra)
        save(root / "STATUS.json", state)
        print(time.ctime(), status, extra, flush=True)

    def terminate(*_):
        raise InterruptedError("controller terminated")

    signal.signal(signal.SIGTERM, terminate)
    try:
        if not dry:
            smoke = read(ROOT / "dry-run/STATUS.json")
            if smoke["status"] != "P3_COMPLETE" or not smoke["synthetic"]:
                raise RuntimeError("synthetic chain incomplete")
        execute(root, dry, report)
    except BaseException as error:
        traceback.print_exc()
        report("P3_FAILED", failed_stage=state.get("status"), error=repr(error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
