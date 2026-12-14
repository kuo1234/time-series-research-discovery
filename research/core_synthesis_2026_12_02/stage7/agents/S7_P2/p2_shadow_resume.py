"""Resume inside the deployed P2 worker, substituting only completed stages."""
import contextlib
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from p2_shadow import (HERE, ROOT, ENGINE, FINAL, RECEIPT, check, data, ev, pipe,
                       run, torch, memory, restore)

RESULT = "s7_p2_oof_evaluation.json"


def resume(source, evaluation, stage, destination, *, smoke=False):
    memory()
    receipt = run.read(source / RECEIPT)
    expected_device = "cpu" if smoke else "cuda"
    if not smoke:
        check(source == destination == ROOT and stage == HERE/"stage"
              and evaluation == HERE/"evaluation" and run.FRACTION == .15
              and os.environ["CUDA_VISIBLE_DEVICES"] == "0", "formal device")
        ready = run.read(HERE/"ready.json")
        check(data.file_sha256(source/RECEIPT) == ready["receipt_sha256"]
              and data.file_sha256(evaluation/RESULT) == ready["files"]["json_sha256"],
              "shadow identity")

    def completed_nested(**args):
        check(args["device"] == expected_device and args["allow_synthetic_context"] == smoke
              and args["phase1_result_sha256"] == receipt["phase1_result_sha256"]
              and sorted(r["id"] for r in args["records"]) == receipt["cohort_ids"]
              and receipt["seeds"] == list(pipe.SEEDS), "nested identity")
        if not smoke:
            check(receipt["recipe"] == pipe.model.DEFAULT_RECIPE.receipt()
                  and "recipe" not in args, "recipe mismatch")
        saved = restore(source, args["records"], args["labels_by_id"], {})
        scores = saved["scores_by_method"]
        return dict(receipt=receipt, scores_by_mode={m: scores[m] for m in pipe.MODES},
                    baseline_scores={m: scores[m] for m in ("P1", "B0")},
                    gates_by_mode=saved["gates_by_mode"],
                    expert_names_by_id=receipt["expert_names_by_id"],
                    identical_expert_slots_by_id=receipt["identical_expert_slots_by_id"])

    def completed_eval(**kwargs):
        check(len(kwargs["records"]) == len(receipt["cohort_ids"]), "evaluation cohort")
        return run.read(evaluation/RESULT)

    # execute owns acquisition/wait, CUDA cap, train callback, verification,
    # release and failure handling. Its progress and writes stay in staging.
    with patch.object(pipe, "run_nested_training", completed_nested), \
            patch.object(ev, "summarize_oof", completed_eval), \
            open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        run.execute(stage, smoke)
    state = run.read(stage/"STATUS.json")
    check(state["status"] == ("SYNTHETIC_COMPLETE" if smoke else "P2_COMPLETE"),
          "incomplete worker")
    for filename in (RESULT, "s7_p2_oof_metrics.csv"):
        check(data.file_sha256(stage/"evaluation"/filename) ==
              data.file_sha256(evaluation/filename), "evaluation output changed")
    final = run.read(stage/"final"/FINAL)
    check(final["seeds"] == list(pipe.SEEDS) and len(final["training"]) == 3,
          "final seed inventory")
    for seed, row in zip(pipe.SEEDS, final["training"]):
        check(row["device"] == expected_device and row["seed"] == seed
              and row["mode"] == "P2" and row["recipe"] == receipt["recipe"],
              "final training mismatch")
        for key in ("checkpoint", "seed_score_file"):
            row[key] = str(destination / Path(row[key]).relative_to(stage))
    final.update(ENGINE)
    pipe._write_json(stage/"final"/FINAL, final)


def smoke_test():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        stage = root/"resume"
        stage.mkdir()
        with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
            run.execute(root, True)
        resume(root, root/"evaluation", stage, root, smoke=True)
        for row in run.read(stage/"final"/FINAL)["training"]:
            path = Path(row["checkpoint"])
            first, second = [torch.load(p, map_location="cpu", weights_only=True)["state_dict"]
                             for p in (path, stage/path.relative_to(root))]
            check(first.keys() == second.keys() and
                  all(torch.equal(first[k], second[k]) for k in first), "model mismatch")
    run.write(HERE/"resume_smoke.json", dict(identical=True, seeds=list(pipe.SEEDS)))


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        smoke_test()
    elif sys.argv[1:] == ["final"]:
        check(run.read(HERE/"resume_smoke.json")["identical"], "resume preflight")
        resume(ROOT, HERE/"evaluation", HERE/"stage", ROOT)
    else:
        raise SystemExit(2)
