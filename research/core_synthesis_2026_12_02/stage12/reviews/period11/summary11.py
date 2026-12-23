"""Owner/reviewer post-commit replay. Only needs NumPy and the synthetic package."""

import argparse
import io
import json
import re
from pathlib import Path

import numpy as np

from design11 import NEG, N, digest, dump, roster, signal, starts
from gpu11 import ROSTER, WEIGHT, fingerprint
from reader11 import REPS, check, predict


def verify(path, sha, pin, verify_inputs=False):
    raw = path.read_bytes()
    check(digest(raw) == sha, "published SHA")
    rows = roster()
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        check(sorted(f.files) == ["curves", "meta", "pred"], "format")
        x, p, m = f["curves"], f["pred"], json.loads(f["meta"].tobytes())
    check(
        re.fullmatch("[a-f0-9]{40}", pin)
        and pin == m["pin"]
        and fingerprint() == m["code"]
        and digest(dump(m["encoder"]))
        == "0407de7bac2c95d9c275e8fe8c5625f7288ecbf168726e9ef0bada48ce358886"
        and m["weights"] == WEIGHT
        and m["sentinel"] == [36, 80, 40]
        and 0 <= m["sentinel_max_abs"] <= 2e-6,
        "provenance",
    )
    check(
        len(rows) == len(x) == len(m["inputs"]) == len(m["seconds"]) == N
        and m["roster"] == digest(dump(rows)) == ROSTER
        and m["views"] == N * 77,
        "roster",
    )
    check(
        m["reps"] == list(REPS)
        and m["parts"] == ["full", "left", "right"]
        and m["lags"] == list(range(28, 601, 4))
        and x.dtype == "<f4"
        and p.dtype == "<f4"
        and m["curve_sha"] == digest(x.tobytes())
        and m["pred_sha"] == digest(p.tobytes()),
        "arrays",
    )
    check(
        m["grids"] == {str(g): starts(g).tolist() for g in {r["grid"] for r in rows}},
        "start tables",
    )
    check(
        len(set(zip(m["inputs"], [r["grid"] for r in rows]))) == N
        and all(re.fullmatch("[a-f0-9]{64}", v) for v in m["inputs"]),
        "input digest list",
    )
    for i, r in enumerate(rows):
        if r["task"] == "A" and r["grid"]:
            check(m["inputs"][i] == m["inputs"][i + 1], "A pairing")
        if verify_inputs:
            check(
                digest(signal(r).astype("<f8").tobytes()) == m["inputs"][i],
                "generator bytes",
            )
    y = predict(x)
    check(
        m["names"] == sorted(y)
        and np.array_equal(p, np.column_stack([y[k] for k in sorted(y)])),
        "prediction replay",
    )
    return rows, y


def hit(p, t, k=10):
    return (p > 0) & (k * np.abs(p - t) <= t)


def count(x):
    return int(np.count_nonzero(x))


def summarize(rows, y):
    task, wave, block = [
        np.array([r[k] for r in rows]) for k in ("task", "wave", "block")
    ]
    t = np.array(
        [
            np.nan
            if r["p"] is None
            else r["p"] / (2 if r["task"] == "B" and r["alpha"] == 0 else 1)
            for r in rows
        ]
    )
    stable = task == "D"
    near = stable & (t <= 48)
    negative = task == "negative"
    check((sum(stable), sum(near), sum(negative)) == (800, 320, 512), "D counts")
    a, b = y["Nmix.QD"], y["N12.QD"]
    good, old = hit(a, t), hit(b, t)
    gain, loss = stable & good & ~old, stable & old & ~good
    delta = good.astype(float) - old
    blocks = np.array([delta[stable & (block == k)].mean() for k in range(32)])
    boot = (
        np.random.default_rng(11072032)
        .choice(blocks, size=(10000, len(blocks)))
        .mean(1)
    )
    bounds = np.quantile(boot, [0.025, 0.975]) * 100

    def errors(p):
        return {w: count(negative & (wave == w) & (p > 0)) for w in NEG}

    passed = count(gain) - count(loss) >= 24 and bounds[0] > 0
    safe = max(errors(a).values()) <= 3 and count(negative & (a > 0)) <= count(
        negative & (b > 0)
    )
    ready = (
        count(good & stable) >= 640 and count(near & good) >= 256 and safe and passed
    )
    result = {
        "primary": {
            "candidate": "Nmix.QD",
            "baseline": "N12.QD",
            "n": 800,
            "gain": count(gain),
            "loss": count(loss),
            "pp": float(100 * blocks.mean()),
            "paired_block_ci95_pp": bounds.tolist(),
            "negative_guard": bool(safe),
            "complement_supported": bool(passed and safe),
            "advance": bool(ready),
            "rescued_abstention": count(gain & (b == 0)),
            "corrected_answer": count(gain & (b > 0)),
            "harmful_change": count(loss),
            "new_wrong_from_reject": count(stable & ~good & (b == 0) & (a > 0)),
        },
        "systems": {},
    }
    # Descriptive paired results, including wrong answers when a prediction is added.
    groups = {}
    for i, r in enumerate(rows):
        label = r["task"]
        if label == "A":
            key = ("A", r["p"], "jitter" if r["grid"] else "fixed")
        elif label == "B":
            key = ("B", r["p"], r["alpha"])
        elif label == "C":
            key = ("C", r["p"], r["sigma"], r["alpha"], r["drift"])
        else:
            key = (label, r["wave"])
        groups.setdefault("/".join(map(str, key)), []).append(i)
    for name, p in sorted(y.items()):
        correct = hit(p, t)
        baseline = y[name[0] + "12." + name.split(".")[1]]
        ref = hit(baseline, t)
        z = {
            "D10": count(stable & correct),
            "D2": count(stable & hit(p, t, 50)),
            "D5": count(stable & hit(p, t, 20)),
            "near10": count(near & correct),
            "D_answered": count(stable & (p > 0)),
            "negative": errors(p),
            "vs_same_reader_12": {
                "only_here": count(stable & correct & ~ref),
                "only_12": count(stable & ref & ~correct),
                "both": count(stable & ref & correct),
                "neither": count(stable & ~ref & ~correct),
            },
            "by_cell": {},
        }
        for cell, ix in groups.items():
            ii = np.array(ix)
            rec = {"n": len(ix), "answered": count(p[ii] > 0)}
            if cell[0] in "ABCD":
                rec.update(
                    hit10=count(correct[ii]),
                    gains_vs12=count(correct[ii] & ~ref[ii]),
                    losses_vs12=count(~correct[ii] & ref[ii]),
                    hit2=count(hit(p[ii], t[ii], 50)),
                    half=count(hit(2 * p[ii], t[ii])),
                    double=count(hit(p[ii], 2 * t[ii])),
                )
            z["by_cell"][cell] = rec
        result["systems"][name] = z
    for prefix in ("X", "N"):
        subset = np.stack([hit(y[f"{prefix}{l}.QD"], t) for l in (3, 6, 9, 12)])
        result[prefix + "_oracle"] = {
            "union": count(stable & subset.any(0)),
            "exclusive_3_6_9_12": [
                count(stable & ok & (subset.sum(0) == 1)) for ok in subset
            ],
        }
    # Fixed QD readout, all representation pairs, and strict unique recovery.
    reps = [r for r in REPS if r + ".QD" in y]
    hits = {r: hit(y[r + ".QD"], t) & stable for r in reps}
    result["pairs_QD"] = {}
    for j, left in enumerate(reps):
        for right in reps[j + 1 :]:
            v, w = hits[left], hits[right]
            result["pairs_QD"][left + "/" + right] = {
                "both": count(v & w),
                "only_left": count(v & ~w),
                "only_right": count(~v & w),
                "neither": count(stable & ~v & ~w),
            }
    raw = [r for r in reps if r.startswith("X")]
    total = np.sum([hits[r] for r in raw], axis=0)
    result["raw_unique_QD"] = {r: count(hits[r] & (total == 1)) for r in raw}
    result["raw_union_QD"] = count(total > 0)
    # Replace each vote with a copy of N12, retaining the same quorum and decoder.
    from reader11 import combine

    result["replace_vote_with_N12"] = {}
    for i in (3, 6, 9):
        subs = np.column_stack([b if i == j else y[f"N{j}.QD"] for j in (3, 6, 9)])
        answer = combine(b, subs)
        v = hit(answer, t) & stable
        result["replace_vote_with_N12"][str(i)] = {
            "hits": count(v),
            "only_full_mix": count(stable & good & ~v),
            "only_replaced_mix": count(v & ~good),
            "negative": errors(answer),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pack", type=Path)
    parser.add_argument("sha")
    parser.add_argument("pin")
    parser.add_argument("--verify-inputs", action="store_true")
    args = parser.parse_args()
    summary = summarize(*verify(args.pack, args.sha, args.pin, args.verify_inputs))
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
