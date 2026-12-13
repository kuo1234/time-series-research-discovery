"""Independent A2 controller. Main P4 owns its status until P4_COMPLETE."""
import argparse
import os
from pathlib import Path
import signal
import time
import traceback

import numpy as np
import torch

import p4_pt as pt
import p4_route as route
import s7_parallel_metrics
import s7_p2_crosscheck
from run_p4_unattended import (ROOT, P2_STATUS, read, save, require, data, pipe,
                               load_formal, reservation, wait_p2, s7_a4_data, CODE)


def median_one(y):
    edges = np.flatnonzero(np.diff(np.pad(y.astype(np.int8), 1)))
    return bool(len(edges) and np.median(edges[1::2] - edges[::2]) == 1)


def evaluate(rows, scores, gates, labels, raw, harness, guard):
    class Checked:
        @staticmethod
        def evaluate_one(*args):
            guard()
            return harness.evaluate_one(*args)

    metrics = route.p2_eval.official_metrics_by_id(records=rows, scores_by_method=scores,
        labels_by_id=labels, raw_x_by_id=raw, s4_metrics=Checked)
    budget = route.p2_eval.descriptive_candidate_budget(scores_by_method=scores,
        labels_by_id=labels, records=rows)
    for arm, series in metrics.items():
        for sid, values in series.items():
            values["event_recall_p1"] = budget[arm]["per_series"][sid]["event_recall_p1"]
    subset = {r["id"]: r for r in rows if median_one(labels[r["id"]])}
    require(subset, "empty median-one subset")
    comparisons = {}
    for right in (route.ARM, "P2", "B0", pt.COLUMN, pt.LEGACY):
        comparisons[right] = {}
        for metric in ("VUS-PR", "AUC-PR", "event_recall_p1"):
            summary = route.contrast(metrics, rows, right, metric, pt.ARM, pt.SEED)
            delta = {s: metrics[pt.ARM][s][metric] - metrics[right][s][metric] for s in subset}
            summary["median_one"], _ = route.p3_eval._group_bootstrap_summary(
                delta, subset, name="median_one", seed=pt.SEED)
            comparisons[right][metric] = summary
    primary = comparisons[route.ARM]["VUS-PR"]
    primary["decision"] = route.classify(primary)
    return dict(arm=pt.ARM, primary_PT_minus_ROUTE=primary, versus=comparisons,
                tail_flips_to_corrected={k: pt.tail_flips(scores[k], scores[pt.ARM])
                                         for k in (pt.COLUMN, pt.LEGACY)},
                gate_weights=route.gate_summary(rows, gates, labels, route.PT_EXPERTS),
                median_one_ids=sorted(subset), per_id_metrics=metrics, candidate_budget_p1=budget,
                edb_eligible=False, multiple_comparison_adjustment="none; independent P4-A2 comparison",
                claim_scope="exposed DEV; conditional nested estimates")


def synthetic(root):
    import p4_synthetic as synth
    synth.prepare(root, single=True)
    status = read(root / "upstream/STATUS.json")
    rows, tokens, labels, raw, scores, recipe = synth.fixture(single=True)
    items = {s: route.series(tokens[s], scores[s]) for s in tokens}
    receipt = read(status["training_receipt"])
    pred = {}
    for split in route.partitions(rows, items, labels, receipt, recipe):
        name = f"base_{split['fold']}"
        fold, _, _ = route.fit_split(root/name, name, rows, split["test_ids"], labels,
                                     items, recipe, torch.device("cpu"), lambda: None)
        pred.update(fold)
    path = root / "P4-ROUTE.npz"
    pipe._save_score(path, pred)
    save(root / "upstream/P4.json", dict(status="P4_COMPLETE", synthetic=True,
                                         oof_predictions_path=str(path)))
    np.savez(root / "PT.npz", **{s: pt.point_expert(x) for s,x in raw.items()})
    harness = s7_a4_data.load_s4_metrics_module(CODE / "stage4/harness").module
    return status, (rows, items, labels, raw, {s: scores[s]["B0"] for s in scores},
                    receipt, recipe, harness, None)


def execute(root, dry, report):
    count = sum(p.numel() for p in route.Route(pt.ARM).parameters() if p.requires_grad)
    require(count == route.counts()[route.ARM] + 3*64 + 65, "PT parameter mismatch")
    if dry:
        upstream, inputs = synthetic(root)
    else:
        smoke = read(root / "synthetic/STATUS.json")
        require(smoke["synthetic"] and smoke["pt_status"] == "PT_COMPLETE", "missing smoke")
    digest = data.file_sha256(root / "PT.npz")
    if not dry:
        require(digest == read(root / "scores.json")["sha256"], "PT file mismatch")
    report("PT_WAITING_P4", parameters=count, scores_sha256=digest)
    parent = wait_p2(root / "upstream/P4.json" if dry else ROOT / "STATUS.json", "P4")
    require(parent["synthetic"] == dry, "wrong P4 upstream")
    report("PT_CHECK_INPUTS")
    if not dry:
        upstream = read(P2_STATUS)
        require(upstream["status"] == "P2_COMPLETE", "incomplete P2")
        inputs = load_formal(upstream)
    rows, items, labels, raw, b0, receipt, recipe, harness, phase = inputs
    with np.load(root / "PT.npz", allow_pickle=False) as archive:
        ids = set(items) if dry else set(pipe.token_pool_ids(sorted(items), phase))
        require(set(archive.files) == ids and data.file_sha256(root / "PT.npz") == digest,
                "PT archive identity changed")
        for sid, item in items.items():
            values = archive[sid]
            require(np.array_equal(pt.point_expert(raw[sid]), values), f"{sid} PT mismatch")
            pt.augment(item, values)
    splits = route.partitions(rows, items, labels, receipt, recipe)
    save(root / "input_identity.json", dict(folds=splits, seeds=pipe.SEEDS, recipe=recipe.receipt(),
         experts=route.PT_EXPERTS, scores_sha256=digest, parameters=count))
    scores = {"B0": b0, pt.ARM: {}}
    for arm, source in ((route.ARM, parent), ("P2", upstream)):
        with np.load(source["oof_predictions_path"], allow_pickle=False) as z:
            require(set(z.files) == set(items), f"wrong {arm} cohort")
            scores[arm] = dict(z)
    report("PT_P2_CROSSCHECK")
    crosscheck = dict(records=rows, scores_by_method={"P2": scores["P2"], "B0": b0},
                      labels_by_id=labels, raw_x_by_id=raw, s4_metrics=harness)
    reference = (s7_p2_crosscheck.synthetic_reference(root / "upstream_evaluation.json",
                                                     **crosscheck)
                 if dry else upstream["evaluation"])
    report("PT_P2_CROSSCHECK", p2_crosscheck=s7_p2_crosscheck.check(
        **crosscheck, evaluation_path=reference))
    gates, controls = {}, {}
    device = torch.device("cpu" if dry else "cuda")
    with reservation(dry) as guard:
        for split in splits:
            name = f"fold_{split['fold']}"
            report("PT_NESTED", split=name)
            pred, weights, _ = route.fit_split(root/name, name, rows, split["test_ids"],
                                               labels, items, recipe, device, guard, pt.ARM, controls)
            require(not pred.keys() & scores[pt.ARM].keys(), "duplicate PT OOF")
            scores[pt.ARM].update(pred)
            gates.update(weights)
        path = root / f"{pt.ARM}.npz"
        pipe._save_score(path, scores[pt.ARM])
        for arm in (pt.COLUMN, pt.LEGACY):
            scores[arm] = controls[arm]
            pipe._save_score(root / f"{arm}.npz", scores[arm])
        pipe._save_score(root / "gate_weights.npz", gates)
        report("PT_EVALUATING", split=None, oof_predictions_path=str(path))
        result = evaluate(rows, scores, gates, labels, raw, harness, guard)
        result.update(parameters=count, scores_sha256=digest)
        if not dry:
            old = read(parent["evaluation"])["per_id_metrics"]
            for arm in (route.ARM, "P2", "B0"):
                for sid in labels:
                    for key in ("VUS-PR", "AUC-PR"):
                        require(abs(old[arm][sid][key] - result["per_id_metrics"][arm][sid][key])
                                < 1e-12, f"{arm}/{sid} baseline drift")
        path = root / "s7_p4_pt_oof_evaluation.json"
        save(path, result)
        report("PT_FINAL", evaluation=str(path), decision=result["primary_PT_minus_ROUTE"]["decision"])
        _, _, models = route.fit_split(root/"final", "final", rows, [], labels, items,
                                       recipe, device, guard, pt.ARM)
        for seed, file in models.items():
            ck = torch.load(file, weights_only=True, map_location="cpu")
            require(ck["seed"] == seed and ck["arm"] == pt.ARM, "PT checkpoint mismatch")
            route.Route(pt.ARM).load_state_dict(ck["state_dict"])
    report("PT_COMPLETE", final_models=list(models.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    dry = parser.parse_args().synthetic
    s7_parallel_metrics.install()
    root = ROOT / "PT"
    if dry:
        root /= "synthetic"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "controller.pid").open("x") as f:
        print(os.getpid(), file=f)
    state = dict(pid=os.getpid(), synthetic=dry, arm=pt.ARM)

    def report(status, **extra):
        state.update(status=status, pt_status=status, updated_unix=time.time(), **extra)
        save(root / "STATUS.json", state)
        print(time.ctime(), status, extra, flush=True)
        if not dry:
            parent = read(ROOT / "STATUS.json")
            if parent["status"] == "P4_COMPLETE":
                parent.update(pt_status=status, pt_status_path=str(root/"STATUS.json"))
                save(ROOT / "STATUS.json", parent)

    def stop(*_):
        raise InterruptedError("PT terminated")

    signal.signal(signal.SIGTERM, stop)
    try:
        execute(root, dry, report)
    except BaseException as exc:
        traceback.print_exc()
        report("PT_FAILED", failed_step=state.get("status"), error=repr(exc))
        raise


if __name__ == "__main__":
    main()
