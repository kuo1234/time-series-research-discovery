"""Independent FP32 check. Take one pair per family and width at T=1440."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab
from signals import cohort, project_file, store, trial


def selected():
    for index, (m, x, y) in enumerate(lab.cases("full")):
        i = (index // 2) % 24
        family = cohort.FAMILIES.index(m["source"])
        if len(x) == 1440 and i // 6 == (family + i % 6) % 4:
            yield m, x, y


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for k in ("model", "evaluator", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    weights = lab.encode.load(args.model, "cpu")
    eu = trial.load_eu(args.evaluator)
    args.out.mkdir(exist_ok=True, parents=True)
    for m, x, _ in selected():
        scores = {}
        for view in ("full", "v3"):
            lab.encode.encode(m, x, view, weights, args.out, 16)
            p = args.out / (m["key"] + "_" + view + ".npy")
            scores.update(project_file(p, m, eu, view == "v3"))
        store(args.out, m, scores)


if __name__ == "__main__":
    main()
