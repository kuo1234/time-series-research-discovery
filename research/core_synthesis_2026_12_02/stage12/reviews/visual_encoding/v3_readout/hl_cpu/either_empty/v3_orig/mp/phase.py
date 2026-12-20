"""Post-plan timing diagnostic. Keep the forward smoother and thresholds fixed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import signals as sg
from evaluate import detect
from signals import EXTRA, PILOT, cohort, trial


def controls(v):
    x = v["D000"]
    t = np.arange(len(x))
    # Change time after stitching; clamp at endpoints rather than wrapping.
    return {
        "D000": x,
        "early16": x[np.minimum(t + 16, len(t) - 1)],
        "late16": x[np.maximum(t - 16, 0)],
        "D100": v["D100"],
        "D111": v["D111"],
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ["data", "evaluator", "vectors", "out"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    eu = trial.load_eu(args.evaluator)
    rows = []
    for meta, _, y in cohort.real(args.data, True):
        v = sg.read(args.vectors, meta)
        truth = trial.intervals(y)
        for arm, x in controls(v).items():
            for alpha, bounds, counts, _ in detect(eu, x, truth):
                rows.append([meta["source"], arm, alpha, *counts])
    t = pd.DataFrame(rows, columns=["source", "arm", "alpha", "TP", "FP", "FN"])
    per = trial.score(t.groupby(["source", "arm", "alpha"], as_index=False).sum())
    best = per.groupby(["source", "arm"]).F1.max().rename("F1max")
    fixed = per[per.alpha == 0.1].join(best, on=["source", "arm"])
    summary = fixed[["source", "arm", "TP", "FP", "FN", "F1", "F1max"]].copy()
    for scope, names in [("pilot", PILOT), ("four", EXTRA), ("six", EXTRA + PILOT)]:
        group = summary[summary.source.isin(names)].groupby("arm")
        sub = group[["TP", "FP", "FN"]].sum().join(group[["F1", "F1max"]].mean())
        sub["source"] = scope
        summary = pd.concat([summary, sub.reset_index()], ignore_index=True)
    trial.save(summary, args.out)


if __name__ == "__main__":
    main()
