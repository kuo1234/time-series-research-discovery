"""One-shot kuo P4 chain. Wait on atomic P2 status replacement via inotify."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time
import traceback
from contextlib import contextmanager

import numpy as np
import torch
import p4_route as route
from p4_route import data, pipe, p2, s7, require
import s7_a4_data
import s7_streaming_scores as store
import s7_parallel_metrics
import s7_p2_crosscheck

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE / "stage6/agents/S6_W2R"))
import w2r_resources as resources

CORE = Path.home() / "core2612"
ROOT = CORE / "S7_P4_RUN_20261213"
P2_STATUS = CORE / "S7_P2_RUN_20261212/STATUS.json"
POOL = CORE / "S7/out/S7_A3_G1_PILOT025_20261210"
LEDGER = CORE / "S4_LEDGER/stage4_ledger.jsonl"
CAP = 0.05


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, sort_keys=True) + "\n")
    temp.replace(path)


def wait_p2(path, stage="P2"):
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "inotify_init1")
    try:
        # Subscribe before checking state, so a concurrent replacement cannot be lost.
        if libc.inotify_add_watch(fd, os.fsencode(path.parent), 0x80) < 0:
            raise OSError(ctypes.get_errno(), "cannot watch P2 directory")
        while True:
            state = read(path)
            if state["status"] == f"{stage}_COMPLETE":
                return state
            allowed = {"P2_RUNNING", "P4_WAITING_P2", "P4_CHECK_INPUTS", "P4_P2_CROSSCHECK",
                       "P4_NESTED", "P4_EVALUATING", "P4_FINAL"}
            require(state["status"].startswith(stage + "_") and state["status"] in allowed,
                    f"{stage} stopped: {state}")
            while os.fsencode(path.name) + b"\0" not in os.read(fd, 65536):
                pass
    finally:
        os.close(fd)


@contextmanager
def reservation(dry):
    if dry:
        yield lambda: None
        return
    run_id = f"S7_P4_{os.getpid()}"
    resources.W2R_AGENT = "S7_P4"
    # Skip occupied slots, including stale reservations. Never reclaim another job.
    lock = None
    while lock is None:
        resources.wait_for_launch_memory()
        with resources.gpu_fraction_guard(LEDGER):
            snap = resources.gpu_resource_snapshot(LEDGER)
            if len(snap["active_pids"]) < 10 and snap["total_fraction"] + CAP <= .95 + 1e-10:
                for slot in (6, 7, 8, 9):
                    candidate = LEDGER.parent / f"gpu_slot{slot}.lock"
                    try:
                        candidate.mkdir()
                    except FileExistsError:
                        continue
                    save(candidate / "owner.json", dict(agent="S7_P4", pid=os.getpid(),
                         host=socket.gethostname(), slot=slot, run_id=run_id, memory_fraction=CAP))
                    lock = candidate
                    break
        if lock is None:
            time.sleep(15)
    last = -float("inf")

    def guard():
        nonlocal last
        if time.monotonic() - last < 10:
            return
        resources.wait_for_launch_memory()
        require(read(lock / "owner.json")["run_id"] == run_id, "lost P4 GPU reservation")
        snap = resources.gpu_resource_snapshot(LEDGER)
        require(snap["total_fraction"] <= .95 + 1e-10 and len(snap["active_pids"]) <= 10,
                "shared GPU budget exceeded")
        last = time.monotonic()

    try:
        guard()
        print("P4 reservation", lock, CAP, flush=True)
        torch.cuda.set_per_process_memory_fraction(CAP, device=0)
        yield guard
    finally:
        resources.release_shared_gpu_slot(lock, run_id=run_id)


def load_formal(status):
    require(status["synthetic"] is False and len(status["final_models"]) == 3
            and all(Path(p).is_file() for p in status["final_models"]), "P2 final models missing")
    resources.wait_for_launch_memory()
    receipt = read(status["training_receipt"])
    phase1 = read(status["phase1_result"])
    path = Path(status["oof_predictions_path"])
    source = receipt["score_files"]["P2"]
    require(receipt["status"] == "PASS_TRAINED" and receipt["outer_predictions_are_oof"]
            and path.samefile(source["path"]) and data.file_sha256(path) == source["sha256"]
            and data.file_sha256(Path(status["phase1_result"])) == receipt["phase1_result_sha256"],
            "P2 upstream inputs differ")
    folder = CORE / "S7/inputs"
    pool, _ = s7.build_cohort_metadata(folder / "dev_series_v1.csv", folder / "groups_v1.csv",
                                      folder / "p5_training_lineage_exclusion_v1.csv")
    ids = set(receipt["cohort_ids"])
    rows = [r for r in pool if r["id"] in ids]
    require(len(rows) == 586 and len(pool) == 589 and
            set(pipe.token_pool_ids(sorted(ids), phase1)) == {r["id"] for r in pool}, "A5 mismatch")
    oof = data.validate_phase1_oof(phase1, rows)
    for row in receipt["folds"]:
        choice = data.phase1_outer_selection(phase1, row["fold"], oof, rows)
        require(choice == row["phase1_selection_applied_to_train_and_test"]["selection"],
                "P2 fold selection mismatch")
    aggregate = receipt["token_aggregate_receipt"]
    token_path = Path(aggregate["path"])
    tokens = {}
    for i, r in enumerate(pool):
        if i % 20 == 0:
            resources.wait_for_launch_memory()
        tokens[r["id"]] = data.load_column_token(token_path.parent, r["id"])
    checked = data.validate_complete_token_aggregate_receipt(
        token_path, expected_ids=list(tokens), token_inputs_by_id=tokens)
    require(checked["sha256"] == aggregate["sha256"], "P2 token pool mismatch")
    provenance = read(POOL / "s7_data_receipt_source_repair_20261212_retry3.json")
    metrics = s7_a4_data.load_s4_metrics_module(CODE / "stage4/harness",
        expected_sha256=provenance["s4_metrics_module_sha256"])
    loader = s7_a4_data.VerifiedRecordLoader(CORE / "S4_BENCH/data/series", metrics, provenance)
    items, labels, raw, b0 = {}, {}, {}, {}
    with np.load(receipt["baseline_score_files"]["B0"]["path"], allow_pickle=False) as base:
        for i, r in enumerate(rows):
            if i % 10 == 0:
                resources.wait_for_launch_memory()
            sid = r["id"]
            folder = store.score_store_dir(POOL / "scores", sid)
            meta = read(folder / "meta.json")
            require(meta["id"] == sid and meta["status"] == "complete"
                    and tokens[sid]["length"] == r["T"], f"{sid} store mismatch")
            scores = {}
            for arm in route.FIXED:
                a = np.load(folder / f"{arm}.npy", allow_pickle=False)
                require(a.dtype == np.float32 and store.sha256_array(a) ==
                        meta["point_scores"][arm]["point_score_sha256"], f"{sid}/{arm} mismatch")
                scores[arm] = a
            require(np.array_equal(scores["B0"], base[sid]), f"{sid} P2 B0 mismatch")
            items[sid] = route.series(tokens[sid], scores)
            b0[sid] = scores["B0"]
            record = loader(sid)
            raw[sid], labels[sid] = record["x"].reshape(-1), record["label"].reshape(-1)
    return rows, items, labels, raw, b0, receipt, p2.DEFAULT_RECIPE, metrics.module, phase1


def replay_control(root, audit, items, rows, labels, raw, device, guard, harness, result,
                   arm=route.ARM, name="ROUTE-mean-gate", window_mean=False):
    """Replay each held-out fold from its own three trained checkpoints of ``arm``."""
    scores = {}
    for split in audit:
        folder = root / f"fold_{split['fold']}"
        ctx, scaler = route.scale(split["train_ids"], items)
        per_seed = {}
        for seed in pipe.SEEDS:
            guard()
            ck = torch.load(folder / f"route_{seed}.pt", map_location="cpu", weights_only=True)
            require(ck["seed"] == seed and ck["arm"] == arm and ck["scaler"] == scaler
                    and ck["split"] == folder.name, f"{arm} replay identity mismatch")
            model = route.Route(arm).to(device).eval()
            model.load_state_dict(ck["state_dict"])
            per_seed[seed] = {}
            for sid in split["test_ids"]:
                guard()
                item = items[sid]
                item.hidden_mean = p2._model_hidden_mean(model, item.tokens, device)
                pred, weights = route.sequence_prediction(model, item, ctx[sid], device,
                                                          window_mean=window_mean)
                route.validate_gate(weights)
                per_seed[seed][sid] = pred
            pipe._save_score(folder / f"{name}_{seed}.npz", per_seed[seed])
        scores.update(p2.mean_seed_probabilities(per_seed))
    pipe._save_score(root / f"{name}.npz", scores)
    metrics = route.p2_eval.official_metrics_by_id(records=rows, scores_by_method={name: scores},
        labels_by_id=labels, raw_x_by_id=raw, s4_metrics=harness)
    metrics[arm] = result["per_id_metrics"][arm]
    return dict(per_id_metrics=metrics[name], formal_minus_control={
        key: route.contrast(metrics, rows, name, key, arm) for key in ("VUS-PR", "AUC-PR")})


def execute(root, dry, report):
    counts = route.counts()
    report("P4_WAITING_P2", parameters=counts, incart="NOT_MET_UNAVAILABLE")
    status = wait_p2(root / "upstream/STATUS.json" if dry else P2_STATUS)
    report("P4_CHECK_INPUTS", p2_oof_path=status["oof_predictions_path"])
    if dry:
        from p4_synthetic import load_fixture
        inputs = load_fixture(root, status)
    else:
        inputs = load_formal(status)
    rows, items, labels, raw, b0, receipt, recipe, harness, phase1 = inputs
    with np.load(status["oof_predictions_path"], allow_pickle=False) as z:
        baseline = dict(z)
    require(set(baseline) == set(items) and all(
        v.shape == (items[s].length,) and np.isfinite(v).all() for s, v in baseline.items()),
        "invalid P2 predictions")
    report("P4_P2_CROSSCHECK")
    crosscheck = dict(records=rows, scores_by_method={"P2": baseline, "B0": b0},
                      labels_by_id=labels, raw_x_by_id=raw, s4_metrics=harness)
    reference = (s7_p2_crosscheck.synthetic_reference(root / "upstream_evaluation.json",
                                                     **crosscheck)
                 if dry else status["evaluation"])
    report("P4_P2_CROSSCHECK", p2_crosscheck=s7_p2_crosscheck.check(
        **crosscheck, evaluation_path=reference))
    audit = route.partitions(rows, items, labels, receipt, recipe)
    references = route.select_references(rows, phase1)
    save(root / "reference_choices.json", references)
    save(root / "input_identity.json", dict(folds=audit, token_pool=receipt["token_aggregate_receipt"],
         experts=route.EXPERTS, recipe=recipe.receipt(), parameters=counts,
         seeds=pipe.SEEDS, expected_changes=["expert_set", "context_width"]))
    device = torch.device("cpu" if dry else "cuda")
    scores, gates = {"B0": b0, "P2": baseline}, {}
    folders = {route.ARM: root, route.SERIES: root / route.SERIES}
    with reservation(dry) as guard:
        for arm, folder in folders.items():
            scores[arm], gates[arm] = {}, {}
            for split in audit:
                name = f"fold_{split['fold']}"
                report("P4_NESTED", split=name, arm=arm)
                pred, weights, _ = route.fit_split(folder / name, name, rows, split["test_ids"],
                                                  labels, items, recipe, device, guard, arm)
                require(not scores[arm].keys() & pred.keys(), "duplicate OOF predictions")
                scores[arm].update(pred)
                gates[arm].update(weights)
            pipe._save_score(root / f"{arm}.npz", scores[arm])
            pipe._save_score(folder / "gate_weights.npz", gates[arm])
        report("P4_EVALUATING", oof_predictions_path=str(root / "P4-ROUTE.npz"), split=None, arm=None)

        class CheckedMetrics:
            @staticmethod
            def evaluate_one(*args):
                guard()
                return harness.evaluate_one(*args)

        result = route.evaluate(rows, scores, gates, labels, raw, CheckedMetrics, references)
        delta = result["primary_P4_minus_P2"]["overall"]["delta"]
        result["mean_gate_control"] = dict(trigger_delta=delta, threshold=.02, ran=False)
        if dry or delta >= .02:
            control = replay_control(root, audit, items, rows, labels, raw, device, guard,
                                     CheckedMetrics, result)
            result["mean_gate_control"].update(ran=True, synthetic_override=dry, **control)
        # P4-A6 plan B (always): SERIES weight = mean of per-window softmaxes.
        result["series_window_mean_control"] = replay_control(
            root / route.SERIES, audit, items, rows, labels, raw, device, guard, CheckedMetrics,
            result, arm=route.SERIES, name="SERIES-window-mean-gate", window_mean=True)
        if not dry:
            upstream = read(status["evaluation"])["per_id_metrics"]
            for method in ("P2", "B0"):
                for sid, values in result["per_id_metrics"][method].items():
                    require(np.isclose(values["VUS-PR"], upstream[method][sid]["VUS-PR"],
                                       atol=1e-12, rtol=1e-12), f"{method}/{sid} metric mismatch")
        path = root / "s7_p4_oof_evaluation.json"
        save(path, result)
        report("P4_FINAL", evaluation=str(path), decision=result["primary_P4_minus_P2"]["decision"])
        finals = {}
        for arm, folder in folders.items():
            report("P4_FINAL", arm=arm)
            _, _, models = route.fit_split(folder / "final", "final", rows, [], labels, items,
                                           recipe, device, guard, arm)
            for seed, file in models.items():
                checkpoint = torch.load(file, weights_only=True, map_location="cpu")
                require(checkpoint["seed"] == seed and checkpoint["arm"] == arm, "wrong model")
                route.Route(arm).load_state_dict(checkpoint["state_dict"])
            finals[arm] = list(models.values())
    report("P4_COMPLETE", arm=None, final_models=finals[route.ARM], final_models_by_arm=finals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    dry = parser.parse_args().synthetic
    s7_parallel_metrics.install()
    root = ROOT / "synthetic" if dry else ROOT
    root.mkdir(exist_ok=True)
    with (root / "controller.pid").open("x") as f:
        print(os.getpid(), file=f)
    state = dict(pid=os.getpid(), synthetic=dry, amendment="P4-A3")
    if not dry:
        state.update(pt_status="PT_WAITING_P4", pt_status_path=str(ROOT/"PT/STATUS.json"))

    def report(status, **extra):
        state.update(status=status, updated_unix=time.time(), **extra)
        save(root / "STATUS.json", state)
        print(time.ctime(), status, extra, flush=True)

    def terminated(*_):
        raise InterruptedError("SIGTERM")

    signal.signal(signal.SIGTERM, terminated)
    try:
        if dry:
            from p4_synthetic import prepare
            prepare(root)
        else:
            require(socket.gethostname().split(".")[0] in ("kuo", "spark-3994"), "kuo only")
            smoke = read(ROOT / "synthetic/STATUS.json")
            require(smoke["synthetic"] and smoke["status"] == "P4_COMPLETE"
                    and route.SERIES in smoke["final_models_by_arm"]
                    and read(ROOT / "synthetic/checks.json")["passed"], "synthetic preflight missing")
        execute(root, dry, report)
    except BaseException as exc:
        traceback.print_exc()
        report("P4_FAILED", error=repr(exc), failed_step=state.get("status"))
        raise


if __name__ == "__main__":
    main()
