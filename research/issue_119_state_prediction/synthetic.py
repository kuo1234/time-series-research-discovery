"""Paired, controlled mechanisms. These results do not enter the empirical estimates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import COLS, ap, vector
from model import ARMS, SEED, W, features, partition

N = 900
CUT = N // 2


def cases(seed):
    rng = np.random.default_rng(seed)
    phase = 2 * np.pi * np.arange(W) / W
    waves = np.array(
        [
            -3 + 0.3 * np.sin(phase),
            1.1 * np.cos(phase),
            3 + 0.7 * np.sin(phase * 3),
            5 + 1.5 * np.cos(phase * 2),
        ]
    )
    noise = rng.normal(size=(N, W)) * 0.07
    clean = waves[np.arange(N) % 3] + noise
    empty = np.zeros(N, bool)
    at = np.arange(CUT + 12, N - 2, 24)
    changed = empty.copy()
    changed[at] = changed[at + 1] = True
    yield "legal_cycle", clean, empty, ~empty
    ordered = clean.copy()
    ordered[at], ordered[at + 1] = clean[at + 1], clean[at]
    yield "swapped_pair", ordered, changed, changed
    # Vary the replaced pair to avoid coupling success to one particular state.
    rotate = np.arange(CUT + 12, N - 2, 23)
    varied = clean.copy()
    varied[rotate], varied[rotate + 1] = clean[rotate + 1], clean[rotate]
    target = empty.copy()
    target[rotate] = target[rotate + 1] = True
    yield "swap_rotating", varied, target, target
    # Exchangeable null. A swap between independent draws is distribution preserving.
    free = waves[rng.integers(0, 3, N)] + noise
    free[at], free[at + 1] = free[at + 1].copy(), free[at].copy()
    yield "iid_swap_null", free, changed, changed
    repeat = clean.copy()
    repeat[at] = waves[1] + np.where(np.arange(W) == 7, 7.0, 0.0) + noise[at]
    repeat_mask = empty.copy()
    repeat_mask[at] = True
    yield "recurring_spike", repeat, repeat_mask, repeat_mask
    drift = clean.copy()
    drift[CUT:] += np.linspace(0, 0.75, N - CUT)[:, None]
    yield "legal_drift", drift, empty, ~empty
    novel = clean.copy()
    novel[at] = waves[3] + noise[at]
    yield "legal_new_mode", novel, empty, repeat_mask
    # Each state normally lasts five windows. Insert eight extra windows
    # every nine runs after the split, then resume at the next normal state.
    states = []
    mask = []
    for run in range(N // 5):
        extra = 8 if run >= CUT // 5 and (run - CUT // 5) % 9 == 3 else 0
        states.extend([run % 3] * (5 + extra))
        mask.extend([False] * 5 + [True] * extra)
    yield "legal_dwell", waves[(np.arange(N) // 5) % 3] + noise, empty, ~empty
    y = np.array(mask[:N])
    yield "overstay", waves[states[:N]] + noise, y, y


def trial(seed):
    for kind, windows, label, region in cases(seed):
        result = partition(features(windows.ravel()), k=3)
        assert result["cut"] == CUT
        y = label[CUT:]
        region = region[CUT:]
        z = result["score"]
        alarm = z > result["q"]
        aps = vector(ap(y, z))
        rate = vector(alarm[region].mean(0))
        fp = vector(alarm[~y].mean(0))
        for m in COLS:
            yield {
                "seed": seed,
                "case": kind,
                "model": m,
                "total": len(y),
                "positive": y.sum(),
                "region": region.sum(),
                "AP": aps[m],
                "region_alert": rate[m],
                "normal_alert": fp[m],
            }


def main(dest):
    dest.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(row for seed in range(SEED, SEED + 30) for row in trial(seed))
    avg = df.groupby(["case", "model"]).mean().drop(columns="seed")
    avg["ap_sd"] = df.groupby(["case", "model"]).AP.std()
    avg["seeds"] = df.groupby(["case", "model"]).size()
    avg.to_csv(dest / "synthetic.csv", float_format="%.8f")
    for metric in ["AP", "region_alert", "normal_alert"]:
        print(
            metric,
            avg[metric]
            .unstack()[
                ARMS[:6] + ["history_only", "surprise_only", "transition_alone", "shuffle_mean"]
            ]
            .round(4)
            .to_string(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=Path("out119/results"))
    main(p.parse_args().dest)
