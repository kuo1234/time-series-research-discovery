"""One-shot Kuo Phase 2 worker. --synthetic runs in a separate temporary tree."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

CORE = Path.home() / "core2612"
ROOT = CORE / "S7_P2_RUN_20261212"
PILOT = CORE / "S7/out/S7_A3_G1_PILOT025_20261210"
FORMAL = PILOT / "a4_unlock_prep_4a71501"
LEDGER = CORE / "S4_LEDGER/stage4_ledger.jsonl"
FRACTION = 0.15
CODE = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(CODE / "stage4/harness"), str(CODE / "stage6/agents/S6_W2R")]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def phase1(directory):
    registry = directory / "formal-run"
    done = registry / "formal_run_completion.json"
    abort = registry / "formal_run_aborted.json"
    result = directory / "formal-output/s7_a4_result.json"
    while not done.exists():
        if abort.exists():
            raise RuntimeError(abort.read_text())
        alive = False
        for pid in (1069322, 1069325):
            try:
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
            except FileNotFoundError:
                continue
            alive |= directory.name.encode() in cmd
        if not alive:
            require(done.exists(), "Phase 1 exited without completion: see formal_run_stdout.log")
            break
        time.sleep(10)
    require(not abort.exists(), "Phase 1 aborted")
    marker = read(done)
    require(marker["status"] == "completed" and not marker.get("error"), str(marker))
    require(marker["run_id"] == read(registry / "formal_run_fingerprint.json")["run_id"],
            "wrong Phase 1 run")
    obj = read(result)
    require(obj["schema"] == "s7-a4-phase1-result-v1", "wrong Phase 1 result")
    return obj, marker["result_json_sha256"]


def fixture(root, data, np):
    import synth_store
    import test_s7_p2_synthetic as tests

    rows = tests.synthetic_records()
    p1 = tests.make_phase1_result(rows)
    rows.append(dict(rows[0], id="synthetic-zero", group_id="zero"))
    p1["cohort"].update(n_pool=len(rows), n_zero_event_removed=1,
                        zero_event_removed_ids=["synthetic-zero"], excluded=[], n_excluded=0)
    for name in ("formal-run", "formal-output", "tokens", "series"):
        (root / name).mkdir()
    path = root / "formal-output/s7_a4_result.json"
    write(path, p1)
    write(root / "formal-run/formal_run_fingerprint.json", {"run_id": "smoke"})
    write(root / "formal-run/formal_run_completion.json", {
        "status": "completed", "run_id": "smoke", "result_json_sha256": data.file_sha256(path)})
    rng = np.random.default_rng(20261208)
    labels = {}
    for i, row in enumerate(rows):
        sid = row["id"]
        stem = data.id_file_stem(sid)
        y = np.zeros(360, dtype=np.uint8)
        if sid != "synthetic-zero":
            y[140+i:170+i] = 1
        labels[sid] = y
        np.savez(root / "series" / (stem + ".npz"), label=y, x=rng.normal(size=360))
        token = rng.normal(size=(3, 15, 896)).astype(np.float16)
        start = np.array([0, 60, 120], dtype=np.int64)
        path = root / "tokens" / (stem + ".npy")
        np.save(path, token)
        meta = {k + "_sha256": "a"*64 for k in (
            "raw_series", "normalized_series", "png_bytes", "decoded_image", "image",
            "renderer", "renderer_program", "weights")}
        meta.update(schema=data.TOKEN_SCHEMA, id=sid, token_shape=list(token.shape),
                    token_sha256=data.array_sha256(token), token_file_sha256=data.file_sha256(path),
                    token_dtype="float16", series_length=360, n_png_frames=3,
                    view_starts=start.tolist(), phase1_starts_sha256=data.starts_sha256(start),
                    phase1_starts=dict(view_starts=start.tolist(), sha256=data.starts_sha256(start)),
                    window_order="ascending_view_index_then_phase1_start",
                    window_order_sha256=data.window_order_sha256(start),
                    image_render_provenance=dict(mode="pinned_arm64_render_cache", host="spark-3994",
                        architecture="aarch64", renderer_program_sha256="a"*64,
                        cache_file_sha256="a"*64, cache_receipt_sha256="a"*64))
        write(path.with_suffix(".json"), meta)
    synth_store.LENGTH = 360
    synth_store.build_store(root / "scores", rows, labels)
    return rows


def execute(root, smoke):
    state = {"pid": os.getpid(), "synthetic": smoke, "status": "P2_RUNNING",
             "retries": 0, "incart": "SKIPPED: separate P5 D-B transfer inputs not staged"}

    def update(step, **extra):
        state.update(step=step, updated_at=datetime.now(timezone.utc).isoformat(), **extra)
        write(root / "STATUS.json", state)
        print(state["updated_at"], step, extra, flush=True)

    def interrupted(sig, frame):
        raise InterruptedError(f"signal {sig}")

    signal.signal(signal.SIGTERM, interrupted)
    slot = None
    run_id = f"S7_P2_{os.getpid()}"
    try:
        update("WAIT_PHASE1", phase1_pid=1069322)
        if not smoke:
            result, digest = phase1(FORMAL)
        import numpy as np
        import p2_data as data
        import p2_eval as ev
        import p2_pipeline as pipe
        import s4_metrics
        import torch
        import w2r_resources as resources

        update("INPUTS")
        if smoke:
            pool = fixture(root, data, np)
            result, digest = phase1(root)
            tokens, series, scores = root / "tokens", root / "series", root / "scores"
        else:
            resources.wait_for_launch_memory()
            inputs = CORE / "S7/inputs"
            pool, excluded = data.s7.build_cohort_metadata(
                inputs / "dev_series_v1.csv", inputs / "groups_v1.csv",
                inputs / "p5_training_lineage_exclusion_v1.csv")
            require(len(pool) == 589 and len(excluded) == 11, "unexpected pool")
            tokens = CORE / "S7_P2_A3_tokens_kuo_20261211/tokens"
            series, scores = CORE / "S4_BENCH/data/series", PILOT / "scores"
        kept = {r["id"] for r in result["outer"]["oof"]}
        records = [r for r in pool if r["id"] in kept]
        ids = [r["id"] for r in records]
        require(set(pipe.token_pool_ids(ids, result)) == {r["id"] for r in pool},
                "Phase 1 exclusions differ from pool")
        oof = data.validate_phase1_oof(result, records)
        for fold in range(1, 6):
            data.phase1_outer_selection(result, fold, oof, records)
        require(set(result["final"]["selected"]) == {"R", "T", "H"}, "bad final choice")
        store = data.a4.PointScoreStore(scores, records, verify_all_scores=False, verify_fusion=False)
        require(set(store.valid_ids) == kept, "missing Phase 1 scores")
        tok = {}
        labels, raw = {}, {}
        zero = set(result["cohort"]["zero_event_removed_ids"])
        for row in pool:
            sid = row["id"]
            tok[sid] = data.load_column_token(tokens, sid)
            require(tok[sid]["length"] == row["T"], f"token length {sid}")
            rec = s4_metrics.load_record(series, sid)
            y = rec["label"].reshape(-1)
            require(len(y) == row["T"] and np.isin(y, (0, 1)).all()
                    and (not y.any()) == (sid in zero), f"labels/mask {sid}")
            if sid in kept:
                labels[sid], raw[sid] = y, rec["x"].reshape(-1)
                require(len(raw[sid]) == len(y) == len(store.b0(sid)), f"alignment {sid}")
        update("WAIT_RESOURCES", n_tokens=len(tok), n_retained=len(ids),
               phase1_result=str((root if smoke else FORMAL) / "formal-output/s7_a4_result.json"))
        if not smoke:
            resources.W2R_AGENT = "S7_P2"
            slot, reservation = resources.acquire_shared_gpu_slot(
                LEDGER, run_id=run_id, requested_fraction=FRACTION, preferred_slots=(6, 7, 8, 9))
            torch.cuda.set_per_process_memory_fraction(FRACTION)
            state["slot"] = reservation["reservation_slot"]

        def guard():
            if smoke:
                return
            while True:
                snap = resources.gpu_resource_snapshot(LEDGER)
                require(read(slot / "owner.json")["run_id"] == run_id, "lost slot")
                if (resources.free_available_gib() >= 6 and snap["total_fraction"] <= 0.95 + 1e-9
                        and len(snap["active_pids"]) <= 10):
                    return
                print("waiting for RAM/GPU", snap, flush=True)
                time.sleep(15)

        def train(**kw):
            checkpoint = kw["checkpoint_path"]
            update("FIT", checkpoint=str(checkpoint))
            guard()
            out = pipe.model._train_predict_seed_once(**kw, resource_check=guard)
            require(checkpoint.is_file() and checkpoint.stat().st_size, str(checkpoint))
            return out

        args = dict(records=records, phase1_result=result, point_score_store=store,
                    token_inputs_by_id=tok, labels_by_id=labels, phase1_result_sha256=digest,
                    token_aggregate_receipt=tokens / "aggregate_receipt.json",
                    output_dir=root, train_one=train, allow_synthetic_context=smoke,
                    device="cpu" if smoke else "cuda")
        if smoke:
            args["recipe"] = pipe.model.TrainingRecipe(epochs=1, batch_size=8,
                                                       windows_per_group_per_epoch=2)
        update("NESTED")
        nested = pipe.run_nested_training(**args)
        receipt = nested["receipt"]
        require(len(receipt["training"]) == 45, "expected 45 outer checkpoints")
        path = receipt["score_files"]["P2"]["path"]
        with np.load(path, allow_pickle=False) as predictions:
            require(set(predictions.files) == kept, "bad OOF file IDs")
            for sid in ids:
                require(np.array_equal(predictions[sid], nested["scores_by_mode"]["P2"][sid]),
                        f"bad OOF file {sid}")
        update("EVALUATE", p2_oof_path=path, oof_predictions_path=path,
               oof_dir=str(root / "oof_scores"),
               training_receipt=str(root / "s7_p2_nested_training_receipt.json"))
        seed_scores = {m: {s: {} for s in pipe.SEEDS} for m in pipe.MODES}
        for row in receipt["training"]:
            with np.load(row["seed_score_file"], allow_pickle=False) as z:
                target = seed_scores[row["mode"]][row["seed"]]
                require(not set(z.files).intersection(target), "seed OOF overlap")
                target.update(dict(z))
        evaluation = ev.summarize_oof(
            scores_by_method={**nested["scores_by_mode"], **nested["baseline_scores"]},
            labels_by_id=labels, raw_x_by_id=raw, records=records, s4_metrics=s4_metrics,
            gates_by_mode=nested["gates_by_mode"], expert_names_by_id=nested["expert_names_by_id"],
            seed_scores_by_mode=seed_scores,
            identical_expert_slots_by_id=nested["identical_expert_slots_by_id"])
        require(set(evaluation["required_P2_contrasts"]) ==
                {"P2_minus_B0", "P2_minus_APP", "P2_minus_gate-only"}, "missing contrasts")
        files = ev.write_evaluation_result(evaluation, root / "evaluation")
        update("FINAL", evaluation=files["json"], decision=evaluation["primary_P2_minus_P1"]["decision"])
        del seed_scores, nested
        final = pipe.train_final_models(**args, modes=("P2",))
        models = [r["checkpoint"] for r in final["training"]]
        require(len(models) == 3, "expected three final models")
        for seed, path in zip(pipe.SEEDS, models):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            require(checkpoint["seed"] == seed and checkpoint["mode"] == "P2", "wrong checkpoint")
            pipe.model.make_model("P2", 2).load_state_dict(checkpoint["state_dict"])
        if slot:
            resources.release_shared_gpu_slot(slot, run_id=run_id)
            slot = None
        update("COMPLETE", status="SYNTHETIC_COMPLETE" if smoke else "P2_COMPLETE",
               final_models=models, final_dir=str(root / "final/checkpoints/final"))
    except BaseException as exc:
        update(state["step"], status="P2_FAILED", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        if slot:
            resources.release_shared_gpu_slot(slot, run_id=run_id)


def supervise(root, smoke):
    # A native crash or OOM kill can bypass the worker's exception handler.
    (root / "started").touch(exist_ok=False)
    status = root / "STATUS.json"
    write(status, dict(status="P2_RUNNING", step="STARTING", supervisor_pid=os.getpid()))
    try:
        worker = subprocess.Popen([sys.executable, "-Bu", __file__, "--worker", str(root)])
        signal.signal(signal.SIGTERM, lambda *_: worker.terminate())
        rc = worker.wait()
        state = read(status)
        expected = "SYNTHETIC_COMPLETE" if smoke else "P2_COMPLETE"
        require(rc == 0 and state["status"] == expected, f"worker exited {rc}")
    except BaseException as exc:
        state = read(status)
        if state["status"] != "P2_FAILED":
            state.update(status="P2_FAILED", error=repr(exc))
            write(status, state)
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["--synthetic"]:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            supervise(Path(tmp), True)
    elif sys.argv[1:] == ["--formal"]:
        supervise(ROOT, False)
    elif len(sys.argv) == 3 and sys.argv[1] == "--worker":
        directory = Path(sys.argv[2]).resolve()
        require(read(directory / "STATUS.json") == dict(
            status="P2_RUNNING", step="STARTING", supervisor_pid=os.getppid()), "no supervisor")
        execute(directory, directory != ROOT.resolve())
    else:
        raise SystemExit("use --synthetic or --formal")
