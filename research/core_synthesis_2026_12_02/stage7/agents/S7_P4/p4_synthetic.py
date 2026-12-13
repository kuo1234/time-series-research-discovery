"""CPU preflight using the actual P2 split builder and the P4 trainer."""
import json

import numpy as np
import torch

import p4_route as route
from p4_route import data, p2, pipe, require
import test_s7_p2_synthetic as synth


def fixture(*, single=False):
    rows = synth.synthetic_records()
    rng = np.random.default_rng(202712132101)
    tokens = synth.synthetic_token_inputs(rows)
    labels, raw, scores = {}, {}, {}
    for i, row in enumerate(rows):
        s = row["id"]
        tok = tokens[s]
        tok["tokens"] = rng.normal(size=tok["tokens"].shape).astype(np.float16)
        tok["token_sha256"] = data.array_sha256(tok["tokens"])
        raw[s] = rng.normal(size=360)
        labels[s] = np.zeros(360, dtype=np.uint8)
        labels[s][90+i:91+i if single and i % 2 == 0 else 120+i] = 1
        scores[s] = {arm: rng.random(360, dtype=np.float32) for arm in route.FIXED}
    recipe = p2.TrainingRecipe(epochs=1, batch_size=4, windows_per_group_per_epoch=4)
    return rows, tokens, labels, raw, scores, recipe


def prepare(root, *, single=False):
    rows, tokens, labels, _, scores, recipe = fixture(single=single)
    phase1 = synth.make_phase1_result(rows)
    for row in phase1["outer"]["fold_audit"]:
        row["selected"] = dict(R=None, T="T7" if row["fold"] == 3 else None, H=None)
    for row in phase1["outer"]["oof"]:
        row.update(selected_R=None, selected_T="T7" if row["fold"] == 3 else None, selected_H=None)

    class Store:
        def b0(self, sid):
            return scores[sid]["B0"]

        def combination_score(self, sid, selected):
            return scores[sid]["B0__T7_k3"]

    def fake_p2(test_records, seed, train_records, train_labels, inputs_by_id, **kw):
        ids = [r["id"] for r in test_records]
        groups = {r["id"]: r["group_id"] for r in train_records}
        targets = {s: p2.window_targets(y, inputs_by_id[s].starts) for s, y in train_labels.items()}
        pos = p2._positive_weight(list(groups), groups, targets, recipe.pos_weight_cap)
        return ({s: scores[s]["B0"] for s in ids},
                {s: np.full(3, 1/3) for s in ids}, dict(seed=seed, mode="P2", test_ids=ids,
                train_ids=list(groups), positive_weight=pos, steps_per_epoch=len(set(groups.values())),
                epochs=recipe.epochs))

    upstream = root / "upstream"
    receipt = pipe.run_nested_training(
        records=rows, phase1_result=phase1, point_score_store=Store(), token_inputs_by_id=tokens,
        labels_by_id=labels, output_dir=upstream, device="cpu", recipe=recipe, modes=("P2",),
        train_one=fake_p2, allow_synthetic_context=True)["receipt"]
    pipe._write_json(upstream / "STATUS.json", dict(status="P2_COMPLETE", synthetic=True,
        training_receipt=str(upstream / "s7_p2_nested_training_receipt.json"),
        oof_predictions_path=receipt["score_files"]["P2"]["path"]))


def load_fixture(root, status):
    from pathlib import Path
    import s7_a4_data
    rows, tokens, labels, raw, scores, recipe = fixture()
    receipt = json.loads(Path(status["training_receipt"]).read_bytes())
    items = {s: route.series(tokens[s], scores[s]) for s in tokens}
    audit = route.partitions(rows, items, labels, receipt, recipe)
    from itertools import product
    for arm, split in product((route.ARM, route.SERIES), audit):
        k = split["fold"]
        held = split["test_ids"]
        changed = dict(labels)
        for sid in held:
            changed[sid] = np.roll(labels[sid], 71)
        runs = []
        for i, y in enumerate((labels, changed)):
            pred, gates, files = route.fit_split(root / f"permutation_{arm}_{k}_{i}", str(k), rows,
                held, y, items, recipe, torch.device("cpu"), lambda: None, arm)
            runs.append((pred, gates, files))
        for sid in held:
            for index in (0, 1):
                require(np.array_equal(runs[0][index][sid], runs[1][index][sid]),
                        "held-out permutation changed predictions or gates")
        for seed in pipe.SEEDS:
            a, b = [torch.load(run[2][seed], weights_only=True) for run in runs]
            require(a["scaler"] == b["scaler"] and all(
                torch.equal(t, b["state_dict"][key]) for key, t in a["state_dict"].items()),
                "held-out permutation changed model")
    sid = rows[0]["id"]
    poisoned = dict(scores[sid], R2=np.full(360, np.nan))
    summary = dict(delta=.04, ci95_low=.01, ci95_high=.07, n_series=5, n_groups=5)
    primary = dict(overall=summary, strata={k: dict(summary) for k in route.p3_eval.STRATA})
    require(route.classify(primary) == "P4_EFFECTIVE", "effective threshold")
    primary["strata"]["UCR"].update(delta=-.08, ci95_low=-.10, ci95_high=-.06)
    require(route.classify(primary) == "P4_HARMFUL", "harm-first priority")
    primary["strata"]["TSB-SINGLE"]["delta"] = np.nan
    for check in (lambda: route.series(tokens[sid], poisoned),
                  lambda: route.validate_gate(np.full(7, np.nan)),
                  lambda: route.classify(primary)):
        try:
            check()
        except (ValueError, route.p3_eval.P3EvaluationError):
            continue
        raise AssertionError("NaN accepted")
    pipe._write_json(root / "checks.json", dict(passed=True, folds=5, seeds=pipe.SEEDS,
                     heldout_permutation=True, nan_rejected=True, harm_first=True))
    harness = s7_a4_data.load_s4_metrics_module(route.HERE.parents[2] / "stage4/harness").module
    b0 = {s: scores[s]["B0"] for s in scores}
    base = route.p2_eval.official_metrics_by_id(records=rows, scores_by_method={"B0": b0},
        labels_by_id=labels, raw_x_by_id=raw, s4_metrics=harness)["B0"]
    phase1 = synth.make_phase1_result(rows)
    for row in phase1["outer"]["oof"]:
        row["B0_VUS-PR"] = base[row["id"]]["VUS-PR"]
    phase1["single_component_rows"] = [
        {"id": s, "component": arm, "delta_VUS-PR": .001 * i}
        for s in scores for i, arm in enumerate((*route.FIXED[1:5], "T7"))]
    return rows, items, labels, raw, b0, receipt, recipe, harness, phase1
