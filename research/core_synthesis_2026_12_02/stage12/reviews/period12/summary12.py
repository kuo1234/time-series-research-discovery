"""Offline scoring only after both published commitments are known."""

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

import frozen10
import numpy as np
from design11 import NEG, WAVES, digest
from gpu11 import WEIGHT
from reader11 import REPS, check

import design12 as design
from contract12 import verify_draw
from reader12 import predict


def verify(pack, pin, lock, sha, strict=False):
    check(digest(pack.read_bytes()) == sha, "published result SHA")
    with np.load(pack, allow_pickle=False) as f:
        check(sorted(f.files) == ["curves", "draw", "meta", "pred"], "format")
        rows = verify_draw(f["draw"].tobytes(), pin, lock)["rows"]
        x, p = f["curves"], f["pred"]
        m = json.loads(f["meta"].tobytes())
    check(
        m["pin"] == pin
        and m["lock"] == lock
        and m["encoder"] == frozen10.FROZEN
        and m["weights"] == WEIGHT
        and m["sentinel"] == [36, 80, 40]
        and 0 <= m["sentinel_max_abs"] <= 2e-6
        and re.fullmatch("[a-f0-9]{64}", m["sentinel_sha"]),
        "provenance",
    )
    check(
        m["parts"] == ["full", "left", "right"]
        and m["reps"] == list(REPS)
        and m["lags"] == list(range(28, 601, 4))
        and m["views"] == design.N * 77
        and len(rows) == len(x) == len(m["inputs"]) == len(m["seconds"]) == design.N
        and x.dtype == p.dtype == "<f4"
        and m["curve_sha"] == digest(x.tobytes())
        and m["pred_sha"] == digest(p.tobytes()),
        "axes or content",
    )
    check(
        len(set(m["inputs"])) == len(rows)
        and all(re.fullmatch("[a-f0-9]{64}", h) for h in m["inputs"]),
        "input fingerprints",
    )
    if strict:
        for i, row in enumerate(rows):
            check(
                digest(design.signal(row).astype("<f8").tobytes()) == m["inputs"][i],
                f"input {i}",
            )
    y = predict(x)
    check(
        m["names"] == sorted(y)
        and np.array_equal(p, np.column_stack([y[k] for k in sorted(y)])),
        "prediction replay",
    )
    return rows, y


def n(mask):
    return int(np.count_nonzero(mask))


def hit(p, t, scale=10):
    return (p > 0) & (scale * np.abs(p - t) <= t)


def summarize(rows, y):
    task, wave, block = [
        np.array([r[key] for r in rows]) for key in ("task", "wave", "block")
    ]
    d = task == "D"
    neg = task == "negative"
    ratio = task == "ratio"
    sharp = task == "sharp"
    alpha = np.array([r.get("alpha", -1) for r in rows])
    half = ratio & (alpha == 0)
    t = np.array(
        [r["p"] if r["task"] in ("D", "ratio", "sharp") else np.nan for r in rows]
    )
    t[half] /= 2
    near = d & (t <= 48)
    check(
        (n(d), n(near), n(neg), n(half), n(sharp)) == (1600, 640, 1024, 128, 256),
        "denominators",
    )
    check(
        np.all(np.bincount(block[d]) == 25) and np.all(np.bincount(block[near]) == 10),
        "blocks",
    )
    ix = np.random.default_rng(12064001).integers(
        0, design.BLOCKS, (10000, design.BLOCKS)
    )
    groups = {
        "near": near,
        "rest": d & ~near,
        "weak_long": d & (wave == "weak") & (t >= 120),
        **{w: d & (wave == w) for w in WAVES},
        "sharp": sharp,
    }
    for lo, hi in design.BANDS:
        groups[f"P_{lo}_{hi}"] = d & (t >= lo) & (t < hi)
    for s in (0.06, 0.24):
        mask = np.array([r.get("sigma") == s for r in rows])
        for w in WAVES:
            groups[f"{w}_{s}"] = d & (wave == w) & mask
    for a in design.ALPHAS:
        groups[f"alpha_{a}"] = ratio & (alpha == a)
        for k in (400, 480):
            groups[f"alpha_{a}_{k}"] = (
                ratio & (alpha == a) & np.array([r.get("band") == k for r in rows])
            )
    for k in (40, 259):
        for jitter in (False, True):
            groups[f"sharp_{k}_{jitter}"] = np.array(
                [r.get("center") == k and r["jitter"] == jitter for r in rows]
            )

    def cell(p, mask):
        return {
            "n": n(mask),
            "hit": n(mask & hit(p, t)),
            "reject": n(mask & (p == 0)),
            "half": n(mask & hit(2 * p, t)),
            "double": n(mask & hit(p, 2 * t)),
        }

    def metric(p):
        err = {k: n((p > 0) & neg & (wave == k)) for k in NEG}
        return {
            "D10": n(d & hit(p, t)),
            "D5": n(d & hit(p, t, 20)),
            "D2": n(d & hit(p, t, 50)),
            "near": n(near & hit(p, t)),
            "D_reject": n(d & (p == 0)),
            "D_wrong": n(d & (p > 0) & ~hit(p, t)),
            "D_half": n(d & hit(2 * p, t)),
            "D_double": n(d & hit(p, 2 * t)),
            "negative": err,
            "false_open": sum(err.values()),
            "answers": {
                k: n((p > 0) & (wave == k))
                for k in ("step", "gradual", "multi", "reset", "resonance")
            },
            "controls": {"true_half": cell(p, half), "sharp": cell(p, sharp)},
            "groups": {key: cell(p, mask) for key, mask in groups.items()},
        }

    metrics = {k: metric(p) for k, p in sorted(y.items())}
    good = {k: hit(p, t) for k, p in y.items()}

    def counts(flag):
        return np.bincount(block[d & flag], minlength=design.BLOCKS)

    def interval(delta):
        return np.quantile(delta[ix].mean(1) * 4, [0.025, 0.975]).tolist()

    def paired(k, j):
        a, b = good[k], good[j]
        new, old = y[k], y[j]
        gain, loss = d & a & ~b, d & b & ~a
        delta = counts(gain) - counts(loss)

        def change(mask):
            return [n(mask & a & ~b), n(mask & b & ~a)]

        return {
            "candidate": k,
            "reference": j,
            "gain": n(gain),
            "loss": n(loss),
            "net": int(delta.sum()),
            "pp": float(delta.mean() * 4),
            "ci95_pp": interval(delta),
            "positive_tied_negative": [n(delta > 0), n(delta == 0), n(delta < 0)],
            "block_deltas": delta.tolist(),
            "from_reject": n(gain & (old == 0)),
            "from_wrong": n(gain & (old > 0)),
            "lost_to_wrong": n(loss & (new > 0)),
            "lost_to_reject": n(loss & (new == 0)),
            "reject_to_wrong": n(d & (old == 0) & (new > 0) & ~a),
            "corrected_half": n(gain & hit(2 * old, t)),
            "new_false_open": n(neg & (new > 0) & (old == 0)),
            "closed_false_open": n(neg & (new == 0) & (old > 0)),
            "gain_loss_by_group": {key: change(mask) for key, mask in groups.items()},
        }

    def passes(k, j):
        v = metrics[k]
        p = paired(k, j)
        rules = {
            "net": p["net"] >= 48,
            "lower": p["ci95_pp"][0] > 0,
            "per_class": max(v["negative"].values()) <= 6,
            "total": v["false_open"] <= metrics[j]["false_open"],
        }
        return {"checks": rules, "pass": all(rules.values()), **p}

    def controls(k):
        v = metrics[k]
        a = v["controls"]["true_half"]
        return {
            "D": v["D10"] >= 1280,
            "near": v["near"] >= 512,
            "true_half": a["hit"] >= 122,
            "false_doubling": a["double"] <= 3,
            "sharp": v["controls"]["sharp"]["hit"] >= 231,
        }

    primary = passes("N6.new", "N12.new")
    primary["controls"] = controls("N6.new")
    primary["advance"] = primary["pass"] and all(primary["controls"].values())
    secondary = passes("odd.N9", "N6.new")
    secondary["controls"] = controls("odd.N9")
    secondary["over_N9"] = metrics["odd.N9"]["D10"] > metrics["N9.new"]["D10"]
    secondary["eligible"] = primary["advance"]
    secondary["supported"] = (
        secondary["eligible"]
        and secondary["pass"]
        and secondary["over_N9"]
        and all(secondary["controls"].values())
    )

    coverage = {}
    for suffix in (".new", ".QD"):
        single = {r: good[r + suffix] & d for r in REPS}
        total = np.sum(list(single.values()), axis=0)
        pair = {}
        for l, r in combinations(REPS, 2):
            a, b = single[l], single[r]
            pair[l + "/" + r] = {
                "both": n(a & b),
                "left_only": n(a & ~b),
                "right_only": n(b & ~a),
                "neither": n(d & ~(a | b)),
            }
        only = {}
        for r, v in single.items():
            extra = v & ~single["N6"]
            only[r] = {
                "unique": n(v & (total == 1)),
                "adds_to_N6": n(extra),
                "N6_rejected": n(extra & (y["N6" + suffix] == 0)),
                "N6_wrong": n(extra & (y["N6" + suffix] > 0)),
                "new_half_corrections": n(extra & hit(2 * y["N6" + suffix], t)),
                "shared_credit": float((1 / total[extra]).sum()),
            }
        active = [r for r in REPS if r.startswith("N")]
        votes = np.sum([single[r] for r in active], axis=0)
        coverage[suffix[1:]] = {
            "pairs": pair,
            "all_union": n(total > 0),
            "individual": only,
            "N_union": n(votes > 0),
            "N_unique": {r: n(single[r] & (votes == 1)) for r in active},
        }

    comparisons = {k: paired(k, "N6.new") for k in y if k != "N6.new"}
    for k, j in [
        ("N6.new", "N6.QD"),
        ("N12.new", "N12.QD"),
        ("N6.QD", "N12.QD"),
        ("odd.N9", "N9.new"),
        ("N6.top", "N6.Q"),
        ("N6.base", "N6.top"),
        ("N6.new", "N6.base"),
    ]:
        comparisons[k + "-" + j] = paired(k, j)
    effect = (
        counts(good["N6.new"])
        - counts(good["N6.QD"])
        - counts(good["N12.new"])
        + counts(good["N12.QD"])
    )
    return {
        "primary": primary,
        "secondary": secondary,
        "systems": metrics,
        "coverage": coverage,
        "comparisons": comparisons,
        "interaction": {"pp": float(effect.mean() * 4), "ci95_pp": interval(effect)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("pin")
    parser.add_argument("lock")
    parser.add_argument("sha")
    parser.add_argument("--verify-inputs", action="store_true")
    args = parser.parse_args()
    result = summarize(
        *verify(args.pack, args.pin, args.lock, args.sha, args.verify_inputs)
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
