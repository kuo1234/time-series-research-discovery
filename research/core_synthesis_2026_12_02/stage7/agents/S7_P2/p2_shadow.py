"""CPU-only P2 shadow. Run from eval_parallel_shadow/ beside the deployed code."""
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code/stage7/agents/S7_P2"))
import run_p2_unattended as run
import numpy as np
import p2_data as data
import p2_eval as ev
import p2_pipeline as pipe
import s4_metrics
import s7_parallel_metrics as parallel
import torch

RECEIPT = "s7_p2_nested_training_receipt.json"
FINAL = "s7_p2_final_training_receipt.json"
ENGINE = dict(evaluation_engine="parallel_shadow",
              evaluation_reason="parallel evaluation finished before serial EVALUATE")
check = run.require


def memory():
    while parallel.available_gib() < 6:
        time.sleep(10)


def workers(n, maximum):
    # Our own load average must not reduce the next seed pass to one worker.
    memory()
    return min(12, n, maximum, max(1, int(parallel.available_gib() - 6)))


def archive(path, digest):
    path = Path(path)
    check(data.file_sha256(path) == digest, "archive hash")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def restore(root, rows, labels, raw):
    receipt = run.read(root / RECEIPT)
    ids = {r["id"] for r in rows}
    check(sorted(ids) == receipt["cohort_ids"] and len(receipt["training"]) == 45
          and receipt["seeds"] == list(pipe.SEEDS) and receipt["modes"] == list(pipe.MODES)
          and receipt["outer_predictions_are_oof"], "training receipt")
    # Gate summaries iterate insertion order: fold, then sorted test ID.
    order = [s for fold in receipt["folds"] for s in sorted(fold["test_ids"])]
    check(len(order) == len(ids) and set(order) == ids, "fold partition")
    def load(key, name):
        memory()
        entry = receipt[key][name]
        values = archive(entry["path"], entry["sha256"])
        check(set(values) == ids, "archive IDs")
        return {s: values[s] for s in order}
    scores = {m: load("score_files", m) for m in pipe.MODES}
    scores.update({m: load("baseline_score_files", m) for m in ("P1", "B0")})
    gates = {m: load("gate_files", m) for m in pipe.MODES if m != "APP"}
    seeds = {m: {s: {} for s in pipe.SEEDS} for m in pipe.MODES}
    for row in receipt["training"]:
        memory()
        part = archive(row["seed_score_file"], row["seed_score_sha256"])
        target = seeds[row["mode"]][row["seed"]]
        check(set(part) == set(row["test_ids"]) and not target.keys() & part.keys(), "seed IDs")
        target.update(part)
    return dict(records=rows, labels_by_id=labels, raw_x_by_id=raw, s4_metrics=s4_metrics,
                scores_by_method=scores, gates_by_mode=gates, seed_scores_by_mode=seeds,
                expert_names_by_id=receipt["expert_names_by_id"],
                identical_expert_slots_by_id=receipt["identical_expert_slots_by_id"])


def inputs(final=False):
    memory()
    receipt = run.read(ROOT / RECEIPT)
    folder = run.CORE / "S7/inputs"
    pool, excluded = data.s7.build_cohort_metadata(folder / "dev_series_v1.csv",
        folder / "groups_v1.csv", folder / "p5_training_lineage_exclusion_v1.csv")
    ids = set(receipt["cohort_ids"])
    rows = [r for r in pool if r["id"] in ids]
    check(len(rows) == len(ids) == 586 and len(pool) == 589 and len(excluded) == 11
          and receipt["status"] == "PASS_TRAINED", "formal cohort")
    labels, raw = {}, {}
    for row in rows:
        memory()
        sid = row["id"]
        rec = s4_metrics.load_record(run.CORE / "S4_BENCH/data/series", sid)
        labels[sid], raw[sid] = rec["label"].reshape(-1), rec["x"].reshape(-1)
    if not final:
        return restore(ROOT, rows, labels, raw)
    phase, digest = run.phase1(run.FORMAL)
    check(digest == receipt["phase1_result_sha256"] and
          data.file_sha256(run.FORMAL/"formal-output/s7_a4_result.json") == digest and
          set(pipe.token_pool_ids(sorted(ids), phase)) == {r["id"] for r in pool}, "phase identity")
    store = data.a4.PointScoreStore(run.PILOT/"scores", rows, verify_all_scores=False,
                                    verify_fusion=False)
    check(set(store.valid_ids) == ids, "store IDs")
    aggregate = receipt["token_aggregate_receipt"]
    path = Path(aggregate["path"])
    check(data.file_sha256(path) == aggregate["sha256"], "token identity")
    tokens = {}
    for row in pool:
        memory()
        sid = row["id"]
        tokens[sid] = data.load_column_token(path.parent, sid)
        check(tokens[sid]["length"] == row["T"], "token length")
    return dict(records=rows, labels_by_id=labels, phase1_result=phase,
                phase1_result_sha256=digest, point_score_store=store,
                token_inputs_by_id=tokens, token_aggregate_receipt=path)


def evaluate(kwargs, out):
    parallel.worker_count = workers
    parallel.install()
    result = ev.summarize_oof(**kwargs)
    check(set(result["required_P2_contrasts"]) ==
          {"P2_minus_B0", "P2_minus_APP", "P2_minus_gate-only"}, "contrasts")
    return ev.write_evaluation_result(result, out)


def finish(kwargs, stage, destination):
    def train(**kw):
        memory()
        return pipe.model._train_predict_seed_once(**kw, resource_check=memory)
    final = pipe.train_final_models(**kwargs, train_one=train, output_dir=stage,
                                    modes=("P2",), device="cpu")
    check(len(final["training"]) == 3, "final inventory")
    for seed, row in zip(pipe.SEEDS, final["training"]):
        ck = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
        check(ck["seed"] == seed and ck["mode"] == "P2", "final identity")
        pipe.model.make_model("P2", 2).load_state_dict(ck["state_dict"])
        for key in ("checkpoint", "seed_score_file"):
            row[key] = str(destination / Path(row[key]).relative_to(stage))
    final.pop("receipt_sha256", None)
    final.update(ENGINE)
    pipe._write_json(stage/"final"/FINAL, final)


def smoke():
    # Capture the deployed worker's in-memory serial result, then independently
    # rebuild from its files, including all 45 seed archives, and compare bytes.
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        original = pipe.train_final_models
        captured = {}
        def capture(**kw):
            captured.update(kw)
            return original(**kw)
        pipe.train_final_models = capture
        try:
            with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
                run.execute(root, True)
        finally:
            pipe.train_final_models = original
        rows = captured["records"]
        raw = {r["id"]: s4_metrics.load_record(root/"series", r["id"])["x"].reshape(-1)
               for r in rows}
        stage = root/"stage"
        files = evaluate(restore(root, rows, captured["labels_by_id"], raw), stage/"evaluation")
        for key in ("json", "per_id_csv"):
            path = Path(files[key])
            check(path.read_bytes() == (root/"evaluation"/path.name).read_bytes(), "serial mismatch")
        for key in ("train_one", "output_dir", "modes", "device"):
            captured.pop(key)
        finish(captured, stage, root)
        for row in run.read(stage/"final"/FINAL)["training"]:
            ref = Path(row["checkpoint"])
            a, b = [torch.load(p, map_location="cpu", weights_only=True)["state_dict"]
                    for p in (ref, stage/ref.relative_to(root))]
            check(all(torch.equal(a[k], b[k]) for k in a), "synthetic final mismatch")
    run.write(HERE/"smoke.json", dict(identical=True, final_verified=True))


def main(mode):
    check(ROOT == run.ROOT and os.environ["CUDA_VISIBLE_DEVICES"] == ""
          and torch.get_num_threads() == 1 and os.nice(0) == 10, "environment")
    memory()
    if mode == "smoke":
        smoke()
        return
    check(run.read(HERE/"smoke.json")["identical"], "smoke")
    if mode == "shadow":
        digest = data.file_sha256(ROOT/RECEIPT)
        files = evaluate(inputs(), HERE/"evaluation")
        run.write(HERE/"ready.json", dict(files=files, receipt_sha256=digest, pid=os.getpid()))
    elif mode == "final":
        finish(inputs(final=True), HERE/"stage", ROOT)
    else:
        raise ValueError("mode")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except BaseException as exc:
        run.write(HERE/"SHADOW_FAILED", dict(step=sys.argv[1], error=type(exc).__name__,
                  line=exc.__traceback__.tb_lineno))
        raise SystemExit(1)
