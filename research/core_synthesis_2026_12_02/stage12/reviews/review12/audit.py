"""Recompute PERIOD12, compare to the frozen summary, and export audit evidence."""

import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

import diagnostics as diag
import variants as var
from replay import REPS, SUMMARY, audit, digest, read, require

NEG = ["white", "pink", "walk", "AR0.5", "AR0.9", "AR0.99", "slow", "drift"]
AMB = ["step", "gradual", "multi", "reset", "resonance"]
WAVES = ["base", "saw", "pulse", "weak", "low"]


def save(out, name, cols, rows):
    with (out / (name + ".csv")).open("w", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(cols.split())
        for row in rows:
            require(len(row) == len(cols.split()), name)
            w.writerow(row)


class Sample:
    def __init__(self, rows):
        self.block = np.array([r["block"] for r in rows])
        self.w = np.array([r["wave"] for r in rows])
        self.t = np.array([r["p"] for r in rows], float)
        group = np.array([r["task"] for r in rows])
        self.d = group == "D"
        self.near = self.d & (self.t <= 48)
        self.neg = group == "negative"
        self.sharp = group == "sharp"
        self.ratio = group == "ratio"
        self.alpha = np.array([r.get("alpha", np.nan) for r in rows])
        self.h = self.ratio & (self.alpha == 0)
        self.t[self.h] /= 2
        self.nonzero = [self.ratio & (self.alpha == j) for j in (0.05, 0.15, 0.30)]
        self.sigma = np.array([r.get("sigma", np.nan) for r in rows])
        require(np.array_equal(self.block, np.arange(64).repeat(60)), "block order")
        require(
            len({r["grid"] for r in rows}) == 128
            and len({r["noise"] for r in rows}) == 64 * (5 + 16 + 3 + 2 + 4 + 4),
            "keys",
        )
        for j in range(0, len(rows), 60):
            for offset, seq in [
                (0, WAVES),
                (5, WAVES),
                (10, WAVES),
                (15, WAVES),
                (20, WAVES),
                (44, [0.0, 0.05, 0.15, 0.30]),
                (48, [0.0, 0.05, 0.15, 0.30]),
            ]:
                key = "wave" if offset < 25 else "alpha"
                pair = rows[j + offset : j + offset + len(seq)]
                require(
                    [r[key] for r in pair] == seq
                    and len(
                        {
                            tuple(sorted((k, v) for k, v in r.items() if k != key))
                            for r in pair
                        }
                    )
                    == 1,
                    "pairing",
                )
        self.draw = np.random.default_rng(12064001).integers(0, 64, (10000, 64))

    def hit(self, p, t=None, k=10):
        if t is None:
            t = self.t
        return (p > 0) & (abs(p - t) * k <= t)

    def blocks(self, m):
        return np.bincount(self.block[m], minlength=64)

    def compare(self, p, z, mask=None):
        mask = self.d if mask is None else mask
        g = self.hit(p) & mask & ~self.hit(z)
        l = self.hit(z) & mask & ~self.hit(p)
        delta = self.blocks(g) - self.blocks(l)
        lo, hi = np.percentile(delta[self.draw].sum(1) * 100 / mask.sum(), [2.5, 97.5])
        return [
            g.sum(),
            l.sum(),
            delta.sum(),
            round(lo, 5),
            round(hi, 5),
            (g & (z == 0)).sum(),
            (g & (z > 0)).sum(),
            (l & (p == 0)).sum(),
            (l & (p > 0)).sum(),
            (mask & (z == 0) & (p > 0) & ~self.hit(p)).sum(),
            (self.neg & (p > 0) & (z == 0)).sum(),
            (self.neg & (p == 0) & (z > 0)).sum(),
        ]

    def stats(self, p):
        ok = self.hit(p)
        d = self.d
        count = lambda m: (ok & m).sum()
        return dict(
            D10=count(d),
            D5=(d & self.hit(p, k=20)).sum(),
            D2=(d & self.hit(p, k=50)).sum(),
            near=count(self.near),
            D_reject=(d & (p == 0)).sum(),
            D_wrong=(d & ~ok & (p > 0)).sum(),
            D_half=(d & self.hit(2 * p)).sum(),
            D_double=(d & self.hit(p, self.t * 2)).sum(),
            false_open=(self.neg & (p > 0)).sum(),
            H=count(self.h),
            H_double=(self.h & self.hit(p, self.t * 2)).sum(),
            H_reject=(self.h & (p == 0)).sum(),
            B05=count(self.nonzero[0]),
            B15=count(self.nonzero[1]),
            B30=count(self.nonzero[2]),
            sharp=count(self.sharp),
            **{k: count(d & (self.w == k)) for k in WAVES},
            **{k: ((self.w == k) & (p > 0)).sum() for k in NEG + AMB},
        )

    def subgroups(self):
        yield "D", self.d
        yield "near", self.near
        yield "weak_long", self.d & (self.t >= 120) & (self.w == "weak")
        for k in WAVES:
            m = self.d & (self.w == k)
            yield k, m
            for s in [0.06, 0.24]:
                yield f"{k}_{s}", m & (self.sigma == s)
        for l, h in [(32, 40), (40, 48), (49, 120), (120, 300), (300, 600)]:
            m = self.d & (self.t >= l) & (self.t < h)
            yield f"P_{l}_{h}", m
            for k in WAVES:
                yield f"{k}_{l}_{h}", m & (self.w == k)


def locked(out, s, y, a):
    comparison = []
    systems = []
    groups = []
    stats = a.stats
    for k, p in sorted(y.items()):
        m = s["systems"][k]
        check = {
            **m,
            **m["answers"],
            **m["negative"],
            "H": m["controls"]["true_half"]["hit"],
            "H_double": m["controls"]["true_half"]["double"],
            "H_reject": m["controls"]["true_half"]["reject"],
            "sharp": m["controls"]["sharp"]["hit"],
        }
        for key in WAVES + ["B05", "B15", "B30"]:
            name = "alpha_" + str(int(key[1:]) / 100) if key.startswith("B") else key
            check[key] = m["groups"][name]["hit"]
        for field, value in stats(p).items():
            require(check[field] == value, k + "." + field)
        systems.append([k, *stats(p).values()])
    save(out, "locked", "method " + " ".join(stats(p)), systems)
    pairs = [(k, "N6.new") for k in y if k != "N6.new"]
    pairs.extend(
        [
            ("N6.new", "N12.new"),
            ("N6.QD", "N12.QD"),
            ("N6.new", "X6.new"),
            ("N12.new", "X12.new"),
            ("N6.base", "N6.top"),
            ("N6.top", "N6.Q"),
            ("N6.new", "N6.base"),
            ("N12.base", "N12.top"),
            ("N12.top", "N12.Q"),
            ("N12.new", "N12.base"),
        ]
    )
    for k, j in pairs:
        comparison.append([k, j, *a.compare(y[k], y[j])])
        ok, ref = a.hit(y[k]), a.hit(y[j])
        for key, mask in a.subgroups():
            groups.append(
                [
                    k,
                    j,
                    key,
                    mask.sum(),
                    (ok & mask).sum(),
                    (ref & mask).sum(),
                    (ok & mask & ~ref).sum(),
                    (~ok & mask & ref).sum(),
                ]
            )
    save(
        out,
        "contrasts",
        "candidate ref gain loss net lo_pp hi_pp from_reject from_wrong to_reject to_wrong reject_to_wrong added_FP closed_FP",
        comparison,
    )
    save(out, "subgroups", "candidate ref D_group n hit ref_hit gain loss", groups)
    for title, k, j in [
        ("primary", "N6.new", "N12.new"),
        ("secondary", "odd.N9", "N6.new"),
    ]:
        obs = s[title]
        delta = a.blocks(a.d & a.hit(y[k])) - a.blocks(a.d & a.hit(y[j]))
        require(
            delta.tolist() == obs["block_deltas"]
            and a.compare(y[k], y[j])[3:5] == obs["ci95_pp"],
            title,
        )
    require(
        not any(
            [
                s["primary"]["pass"],
                s["primary"]["advance"],
                s["secondary"]["eligible"],
                s["secondary"]["supported"],
            ]
        ),
        "decision",
    )
    pairs = []
    credit = []
    for label in ["QD", "new"]:
        predictions = np.stack([y[r + "." + label] for r in REPS])
        hits = a.hit(predictions) & a.d
        total = hits.sum(0)
        normalized = hits[-4:].sum(0)
        cov = s["coverage"][label]
        require(
            cov["all_union"] == (total > 0).sum()
            and cov["N_union"] == (normalized > 0).sum(),
            label,
        )
        for i, j in combinations(range(16), 2):
            g, h = hits[i], hits[j]
            pairs.append(
                [
                    label,
                    REPS[i],
                    REPS[j],
                    (g & h).sum(),
                    (g & ~h).sum(),
                    (h & ~g).sum(),
                    (a.d & ~g & ~h).sum(),
                ]
            )
        for i, r in enumerate(REPS):
            g = hits[i]
            rescue = g & ~hits[13]
            u = predictions[13]
            credit.append(
                [
                    label,
                    r,
                    g.sum(),
                    (hits[13] & ~g).sum(),
                    rescue.sum(),
                    (rescue & (u == 0)).sum(),
                    (rescue & (u > 0)).sum(),
                    (rescue & a.hit(2 * u)).sum(),
                    round((1 / total[rescue]).sum(), 6),
                    (g & (total == 1)).sum(),
                    (g & (normalized == 1)).sum() if i >= 12 else "",
                ]
            )
    save(out, "pairs", "reader a b both a_only b_only neither", pairs)
    save(
        out,
        "credit",
        "reader view D10 lose_N6 add_N6 from_reject from_wrong from_half shared_credit unique_all unique_N",
        credit,
    )


def detail(out, x, y, a, f, methods):
    p = y["N6.new"]
    b = f["b"]
    paired = []
    for name, r in {**y, **methods}.items():
        for alpha, m in zip([0.05, 0.15, 0.3], a.nonzero):
            # Pair a=0 and the alternative from the same block and band.
            first = a.hit(r)[a.h]
            second = a.hit(r)[m]
            paired.append(
                [
                    name,
                    alpha,
                    (first & second).sum(),
                    (first & ~second).sum(),
                    (~first & second).sum(),
                    (~first & ~second).sum(),
                    np.sum(a.hit(r, 2 * a.t)[a.h] & second),
                ]
            )
    save(
        out,
        "matched",
        "rule alpha both_correct only_H only_alt neither double_H_and_alt_correct",
        paired,
    )
    linear = var.evidence(x[:, 13], b, degree=1)
    quad = var.evidence(x[:, 13], b)
    require(
        np.allclose(quad[:, 0], f["coef"][:, :3].min(1), atol=1e-6), "standardization"
    )
    support = var.witness(x[:, 5], b)
    r = methods["dual"]
    failures = []
    mask = ((a.d | a.h | a.sharp) & (~a.hit(p) | ~a.hit(r))) | (
        a.neg & ((p > 0) | (y["N12.new"] > 0))
    )
    for i in np.flatnonzero(mask):
        rescue = (
            "|".join(k for k in REPS if a.hit(y[k + ".new"])[i])
            if not a.hit(p)[i]
            else ""
        )
        active = 0 < b[i] <= 300
        failures.append(
            [
                i,
                a.block[i],
                a.w[i],
                "" if a.neg[i] else round(a.t[i], 4),
                a.sigma[i],
                f["top"][i],
                round(f["min_r2"][i], 4),
                round(f["strength"][i], 4),
                b[i],
                p[i],
                y["N12.new"][i],
                r[i],
                round(support[i], 4) if b[i] else "",
                *[
                    round(j, 3) if active else ""
                    for j in (*quad[i, :2], *linear[i, :2])
                ],
                rescue,
            ]
        )
    save(
        out,
        "cases",
        "index block wave truth sigma top min_R2 HP b N6 N12 dual X6_support Q1 Q3 L1 L3 other_correct_when_N6_missed",
        failures,
    )
    bands = []
    for alpha, m in zip([0, 0.05, 0.15, 0.3], [a.h, *a.nonzero]):
        for l, h in [(190, 240), (240, 270), (270, 301)]:
            rows = m & (b >= l) & (b < h)
            bands.append(
                [
                    alpha,
                    l,
                    h,
                    rows.sum(),
                    (rows & (p == 2 * b)).sum(),
                    (rows & (r == 2 * b)).sum(),
                    *np.round(np.median(quad[rows, :3], axis=0), 3),
                    *np.round(np.median(linear[rows, :3], axis=0), 3),
                ]
            )
    save(
        out,
        "geometry",
        "alpha lower_b upper_b n N6_double dual_double Q1 Q3 Q1_inflation L1 L3 L1_inflation",
        bands,
    )
    neg = []
    for k, estimate in {**methods, "N6.new": p}.items():
        difference = a.blocks(a.neg & (estimate > 0)) - a.blocks(
            a.neg & (y["N12.new"] > 0)
        )
        boot = difference[a.draw].sum(1)
        neg.append(
            [
                k,
                difference.sum(),
                (difference > 0).sum(),
                (difference < 0).sum(),
                *np.percentile(boot, [2.5, 97.5]),
                round(np.mean(boot <= 0), 5),
            ]
        )
    save(
        out,
        "negative",
        "rule delta positive_blocks negative_blocks lo_count hi_count boot_nonpositive",
        neg,
    )


def explore(out, x, y, a, f):
    p = y["N6.new"]
    methods = var.proposals(x[:, 5], x[:, 13], f)
    require(np.array_equal(p, methods["original"]), "ablation base")
    log, held = diag.tune(x, f, a, y["N12.new"])
    methods["tuned_oof"] = held
    save(
        out,
        "folds",
        "fold view start third cut feasible train_D test_D test_FP test_H_double",
        log,
    )
    detail(out, x, y, a, f, methods)

    def row(k, v):
        return [
            k,
            *a.stats(v).values(),
            np.sum(a.d & a.hit(v) & ~a.hit(p)),
            np.sum(a.d & a.hit(p) & ~a.hit(v)),
        ]

    titles = "rule " + " ".join(a.stats(p)) + " gain_N6 loss_N6"
    save(out, "ablation", titles, [row(k, v) for k, v in methods.items()])
    save(out, "variants", titles, (row(k, v) for k, v in var.sweep(x, f, REPS)))
    save(
        out,
        "carrier",
        "relative_error degree derivatives third_cut median_abs_error_pct H_double B05 B15 B30",
        diag.carrier_test(x[:, 13], f["b"], a),
    )
    save(
        out,
        "crop",
        "first_lag last_lag degree test D10 H_double B05 B15 B30 sharp",
        diag.challenge(x[:, 13], f["b"], a),
    )
    save(
        out,
        "probe",
        "alpha views auc paired_wins hits_at_most_3_FP_retrospective null_mean_auc",
        diag.probes(x, f["b"], a.ratio, a.block),
    )


def main(folder, out):
    rows, x, y, _ = read(folder)
    raw = (folder / "summary12.json").read_bytes()
    require(digest(raw) == SUMMARY, "summary")
    s = json.loads(raw)
    a = Sample(rows)
    parts = audit(x, y)
    out.mkdir(parents=True, exist_ok=True)
    locked(out, s, y, a)
    explore(out, x, y, a, parts["N6"])
    revised = var.proposals(x[:, 5], x[:, 13], parts["N6"])["two_odd"]
    save(
        out,
        "frontier",
        "view budget cut D10 FP near lost",
        diag.frontiers(x, parts, revised, y["N6.new"], a),
    )
    save(
        out,
        "rejects",
        "offer recovered recovered_low new_wrong added_FP extra_ambiguous",
        diag.rejects(parts, y["N6.new"], a),
    )
    print(
        "195840 exact values. Primary pass=False, advance=False. Secondary ineligible."
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
