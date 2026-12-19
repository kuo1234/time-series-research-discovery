"""Paired long-carrier controls, diagnostic probes and block splits (post hoc)."""

import numpy as np

from replay import REPS, coefficients, require
from variants import allow, evidence, safe_flip, witness


def compare(u, v):
    return ((u > v) + 0.5 * (u == v)).mean()


def ridge(x, target, fold):
    score = np.zeros(len(target))
    for k in range(8):
        train = fold != k
        y = target[train]
        raw = x[train]
        z = (x - raw.mean(0)) / np.maximum(raw.std(0), 1e-8)
        z = np.clip(z, -5, 5)
        g = z[train]
        w = np.linalg.solve(g.T @ g + 0.1 * len(y) * np.eye(g.shape[1]), g.T @ y)
        score[~train] = z[~train] @ w
    return score


def probes(x, base, ratio, block):
    """Each audit contrasts a=0 vs one nonzero amplitude, excluding whole blocks."""
    b = base[ratio]
    require(np.all((b > 0) & (b <= 300)), "common N6 carriers")
    signals = x[ratio]
    views = {}
    for r in REPS:
        v = signals[:, REPS.index(r)]
        views[r] = np.hstack([evidence(v, b, degree=d)[:, :2] for d in (1, 2)])
    combos = {r: [r] for r in REPS}
    combos.update(
        X6_N6=["N6", "X6"],
        N6_N9=["N6", "N9"],
        N6_N12=["N6", "N12"],
        normalized=REPS[-4:],
        all=REPS,
    )
    # Same-view controls, adding normalized full-curve coefficients and b.
    c = [coefficients(signals[:, 13], b, trend=k) for k in (1, 2)]
    views["ratios"] = np.hstack([z[:, 4:8] / np.maximum(z[:, 3:4], 0.01) for z in c])
    views["period"] = np.column_stack([b, b * b])
    combos.update(
        ratios=["ratios"], period=["period"], expanded=["N6", "ratios", "period"]
    )
    results = []
    for j, amplitude in enumerate([0.05, 0.15, 0.30], 1):
        use = np.isin(np.arange(len(b)) % 4, [0, j])
        fold = block[ratio][use] // 8
        truth = np.tile([-1.0, 1.0], len(fold) // 2)
        # Exchange only within matched pairs, never across a train/test boundary.
        flips = np.random.default_rng(121299).choice([-1, 1], (32, len(truth) // 2))

        def auc(s):
            return compare(s[1::2, None], s[None, ::2])

        def add(label, s, null=None, amplitude=amplitude):
            high, low = s[1::2], s[::2]
            results.append(
                [
                    amplitude,
                    label,
                    round(auc(s), 5),
                    round(compare(high, low) * 128, 1),
                    sum(high > np.sort(low)[-4]),
                    "" if null is None else round(np.mean(null), 5),
                ]
            )

        add("frozen_score", views["N6"][use, 2])
        for name, reps in combos.items():
            z = np.hstack([views[r][use] for r in reps])
            s = ridge(z, truth, fold)
            control = []
            for f in flips:
                signs = f.repeat(2)
                pred = ridge(z, truth * signs, fold)
                ordered = np.where(
                    signs > 0, pred, pred.reshape(-1, 2)[:, ::-1].ravel()
                )
                control.append(auc(ordered))
            add(name, s, control)
    return results


def tune(x, f, a, ref):
    """Select within 56 blocks, evaluate on eight unseen blocks, cycle 8 times."""
    b = f["b"]
    old = f["coef"][:, :3].min(1)
    linear = evidence(x[:, 13], b, degree=1)
    options = []
    labels = []
    for j in [5, 13]:
        score = witness(x[:, j], b)
        for start in [120, 150, 180, 200]:
            for third in [1, 2, 3]:
                answer = safe_flip(b, old, linear, start, third)
                for cut in [0.25, 0.30, 0.35, 0.40, 0.45]:
                    options.append(np.where(allow(f, score, cut), answer, 0))
                    labels.append([REPS[j], start, third, cut])
    scores = np.stack(options)
    hit = a.hit(scores)
    folds = a.block // 8
    out = np.zeros(len(b))
    log = []
    for k in range(8):
        train = folds != k
        good = (scores[:, train & a.neg] > 0).sum(1) <= np.sum(
            train & a.neg & (ref > 0)
        )
        good &= a.hit(scores, 2 * a.t)[:, train & a.h].sum(1) <= 2
        good &= hit[:, train & a.h].sum(1) >= 107
        good &= hit[:, train & a.sharp].sum(1) >= 203
        good &= hit[:, train & a.near].sum(1) >= 448
        net = hit[:, train & a.d].sum(1)
        require(np.any(good), "no feasible training row")
        i = np.where(good, net, -1).argmax()
        out[~train] = scores[i, ~train]
        log.append(
            [
                k,
                *labels[i],
                good.sum(),
                net[i],
                hit[i, ~train & a.d].sum(),
                np.sum(~train & a.neg & (out > 0)),
                np.sum(~train & a.h & a.hit(out, 2 * a.t)),
            ]
        )
    return log, out


def challenge(v, b, a):
    """Perturb the lag support of the final regression only, keeping b fixed."""
    events = []
    for lo, hi in [
        (32, 600),
        (36, 600),
        (48, 600),
        (64, 600),
        (32, 596),
        (32, 584),
        (32, 568),
        (32, 540),
    ]:
        for degree in (2, 1):
            score = evidence(v, b, degree=degree, limits=(lo, hi))
            for kind, test in [
                ("first", score[:, 0] >= 6),
                ("both", (score[:, 0] >= 6) & (score[:, 1] >= 1)),
            ]:
                flip = (b > 0) & (b <= 300) & test
                p = np.where(flip, b * 2, b)
                events.append(
                    [
                        lo,
                        hi,
                        degree,
                        kind,
                        (a.hit(p) & a.d).sum(),
                        (a.h & flip).sum(),
                        *(np.sum(flip & m) for m in a.nonzero),
                        np.sum(a.sharp & a.hit(p)),
                    ]
                )
    return events


def carrier_test(v, b, a):
    """Oracle perturbation on ratio ONLY. Continuous input, no 300 clipping.

    Deliberately ignore the upper limit here to isolate score stability at the edge.
    """
    rows = []
    oracle = np.where(a.h, a.t, a.t / 2)[a.ratio]
    for error in [None, -0.01, -0.005, -0.001, 0, 0.001, 0.005, 0.01]:
        use = b[a.ratio] if error is None else oracle * (1 + error)
        for degree in [1, 2]:
            for deriv in range(5):
                c = evidence(v[a.ratio], use, degree=degree, deriv=deriv)
                for cut in [None, 1, 2, 3]:
                    yes = c[:, 0] >= 6
                    if cut is not None:
                        yes &= c[:, 1] >= cut
                    rows.append(
                        [
                            "observed" if error is None else error,
                            degree,
                            deriv,
                            "off" if cut is None else cut,
                            round(np.median(np.abs(use / oracle - 1)) * 100, 5),
                            *yes.reshape(-1, 4).sum(0),
                        ]
                    )
    return rows


def frontiers(x, parts, p, reference, a):
    """Exposed-data envelope with a fixed two-odd rule, then vary only support."""
    results = []
    f = parts["N6"]
    for j, r in enumerate(REPS):
        score = witness(x[:, j], f["b"])
        grid = np.arange(10, 81) / 100
        pred = np.stack([np.where(allow(f, score, c), p, 0) for c in grid])
        fp = (pred[:, a.neg] > 0).sum(1)
        d = a.hit(pred)[:, a.d].sum(1)
        for budget in range(5):
            if fp.min() > budget:
                continue
            ix = np.where(fp <= budget, d, -1).argmax()
            results.append(
                [
                    r,
                    budget,
                    grid[ix],
                    d[ix],
                    fp[ix],
                    (a.near & a.hit(pred[ix])).sum(),
                    (a.d & a.hit(reference) & ~a.hit(pred[ix])).sum(),
                ]
            )
    return results


def rejects(parts, reference, a):
    """Probe the unused first mode before eligibility. Never override an answer."""
    rows = []

    def add(label, p):
        yes = (p > 0) & (reference == 0)
        hit = a.hit(p) & a.d & yes
        rows.append(
            [
                label,
                hit.sum(),
                (hit & (a.w == "low")).sum(),
                (yes & a.d & ~hit).sum(),
                (yes & a.neg).sum(),
                (yes & ~(a.neg | a.d | a.sharp | a.ratio)).sum(),
            ]
        )

    for r in REPS:
        add("hp_" + r, parts[r]["proposal"])
        add("mode_" + r, parts[r]["mode"][:, 0])
    for label, reps in [
        ("all", REPS),
        ("N", REPS[-4:]),
        ("mid", ["X6", "X7", "N6", "N9"]),
    ]:
        vals = np.stack([parts[r]["mode"][:, 0] for r in reps])
        add(label + "_median", np.median(vals, axis=0))
        for width in [0.005, 0.01, 0.02, 0.05]:
            votes = (np.abs(vals - vals[:, None, :]) <= width * vals[:, None, :]).sum(1)
            p = vals[votes.argmax(0), np.arange(len(reference))]
            for fraction in [0.5, 0.75, 1]:
                keep = votes.max(0) >= fraction * len(reps)
                add(f"{label}_{width}_{fraction}", np.where(keep, p, 0))
    return rows
