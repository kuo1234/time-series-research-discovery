"""Offline review of released PERIOD10 curves, plus optional PERIOD8/9 diagnostics.

LUDB 1.0.1 derived data, Kalyakulina et al., PhysioNet, ODC-By 1.0,
https://doi.org/10.13026/eegm-h675 . No person-level output.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import statistics
import zipfile
from pathlib import Path

import numpy as np

GRID = np.arange(32, 601)
LAG = np.arange(28, 601, 4)
BLIND = "3eb9a694034b5cfd435cf57e3fc61b3e5c2b0021b2af851ce40a3f9ebc69c63a"
RESULT = "7408dab4a973c17054af00627761691e72137484b5f73513cfaf25631067be5f"
NAMES = ("harmonic", "first.dip", "left28")
PARTS = ("full", "left", "right")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified(path, sha):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == sha, path.name)
    return data


def reference(rr):
    require(all(type(g) is int and g > 0 for g in rr) and sum(rr) < 4800, "RR")
    if len(rr) < 5:
        return "too_few", np.nan
    m = statistics.median(rr)
    d = [abs(g - m) for g in rr]
    if m < 32 or m > 600:
        return "outside", m
    if 20 * statistics.median(d) <= m and 100 * max(d) <= 15 * m:
        return "stable", m
    return "variable", m


def indexed(raw):
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    out = {r["key"]: r for r in rows}
    require(len(out) == len(rows), "duplicate rows")
    return out


def real(folder):
    with zipfile.ZipFile(
        io.BytesIO(verified(folder / "period10-blind.zip", BLIND))
    ) as z:
        pred = indexed(z.read("predictions.csv"))
        with np.load(io.BytesIO(z.read("curves.npz")), allow_pickle=False) as f:
            require(
                len(f.files) == len(pred) == 200 and set(f.files) == set(pred), "keys"
            )
            x = np.stack([f[k] for k in sorted(pred)]).astype(float)
    with zipfile.ZipFile(
        io.BytesIO(verified(folder / "period10-result.zip", RESULT))
    ) as z:
        require(z.read("blind.sha256").decode().strip() == BLIND, "parent")
        rr = json.loads(z.read("rr.json"))
        require(rr.keys() == pred.keys(), "RR keys")
        groups, target = zip(*(reference(rr[k]) for k in sorted(pred)))
    return x, np.array(groups), np.array(target), pred


def from_csv(rows):
    return np.array([[np.fromstring(r[k], sep=" ") for k in PARTS] for r in rows])


def synthetic(folder):
    rows = list(
        csv.DictReader(
            io.StringIO(
                verified(
                    folder / "PERIOD8/curves.csv",
                    "21675147ace57a7a1de8657f6bd08670cde38b812f223c18806f948cb671ea6b",
                ).decode()
            )
        )
    )
    yield (
        "P8",
        from_csv(rows),
        np.array([r["kind"] for r in rows]),
        np.array([float(r["p"]) if r["kind"] == "stable" else np.nan for r in rows]),
        None,
    )
    p = folder / "PERIOD9"
    truth = indexed(
        verified(
            p / "truth.csv",
            "454ec4763f007c2784b91ce5956ab556c5fc5c3e50a8cab1ff44a55af3094bdf",
        )
    )
    pred = indexed(
        verified(
            p / "predictions.csv",
            "b76a28939ecafde4e26d4c4c878d5f41bdfd77bcf8c464c30d71f306d8e3694d",
        )
    )
    curves = indexed(
        gzip.decompress(
            verified(
                p / "curves.csv.gz",
                "f8eec21e9dc479a0fe4ecee721ff46dee740e8e86ae891adb285a956cb1e974a",
            )
        )
    )
    require(
        curves.keys() == pred.keys() == truth.keys() and len(pred) == 848, "P9 keys"
    )
    require(
        all(
            np.array_equal(np.fromstring(r["lag"], sep=" "), LAG)
            for r in curves.values()
        ),
        "P9 lags",
    )
    keys = sorted(pred)
    wave = np.array([truth[k]["wave"] for k in keys])
    known = np.isin(wave, ["base", "pulse", "saw", "low", "weak"])
    target = np.array(
        [float(truth[k]["p"]) if ok else np.nan for k, ok in zip(keys, known)]
    )
    yield "P9", from_csv(curves[k] for k in keys), wave, target, pred


def merit(x):
    """Independent centered QR projection. No imported reader or reference values."""
    y = x[:, :, 1:].reshape(-1, len(LAG) - 1)
    y = y - y.mean(axis=1, keepdims=True)
    y /= np.maximum(1e-12, np.linalg.norm(y, axis=1, keepdims=True))
    a = np.cos((2 * np.pi / GRID[:, None, None]) * np.outer(LAG[1:], np.arange(1, 5)))
    q, r = np.linalg.qr(a - a.mean(axis=1, keepdims=True))
    projections = q.transpose(0, 2, 1) @ y.T
    first = np.linalg.solve(r, projections)[:, 0, :]
    return np.where(first > 0, np.square(projections).sum(axis=1), -np.inf).T


def gated(p, ok):
    full = p[:, 0]
    agree = np.max(abs(p - full[:, None]), axis=1) <= np.maximum(8, full / 10)
    return np.where(ok & agree, full, 0)


def choose(scores, tol=0.05, refine=False):
    eligible = np.isfinite(scores) & (scores >= scores.max(axis=1, keepdims=True) - tol)
    left = np.argmax(eligible, axis=1)
    j = left.copy()
    if refine:
        # Keep the first connected component of eligible integer periods.
        # Return its best fit, first in a tie. Do not jump across a gap.
        for row, start in enumerate(left):
            stop = start + 1
            while stop < len(GRID) and eligible[row, stop]:
                stop += 1
            j[row] += np.argmax(scores[row, start:stop])
    p = GRID[j].reshape(-1, 3)
    ok = (scores[np.arange(len(j)), j].reshape(-1, 3) >= 0.5).all(axis=1)
    return gated(p, ok), p, ok


def peak(x, first):
    y = x[:, :, 1:]
    right = np.pad(y[:, :, 1:], ((0, 0), (0, 0), (0, 1)), constant_values=-np.inf)
    floor = 0.25 if first else y.max(axis=2, keepdims=True) - 0.05
    candidates = (y >= floor) & (y >= x[:, :, :-1]) & (y >= right)
    j = candidates.argmax(axis=2)
    p = LAG[j + 1]
    ok = candidates.any(axis=2) & (
        np.take_along_axis(y, j[:, :, None], axis=2)[:, :, 0] >= 0.25
    )
    if first:
        ok &= (y < 0).any(axis=2)
    return gated(p, ok.all(axis=1)), p, ok.all(axis=1)


def predict(x, pred):
    require(x.shape[1:] == (3, 144) and np.isfinite(x).all(), "curves")
    scores = merit(x)
    details = {
        "harmonic": choose(scores),
        "first.dip": peak(x, True),
        "left28": peak(x, False),
        "best": choose(scores, 0),
        "edge.01": choose(scores, 0.01),
        "edge.025": choose(scores, 0.025),
        "edge.10": choose(scores, 0.10),
        "component": choose(scores, refine=True),
    }
    if pred:
        for name in NAMES:
            require(
                np.array_equal(
                    details[name][0], [int(pred[k][name]) for k in sorted(pred)]
                ),
                name + " mismatch",
            )
        print("Matched all predictions", len(pred) * 3)
    arms = {name: d[0] for name, d in details.items()}
    arms["fixed400"] = np.full(len(x), 400)
    # Additional post-hoc readout. Keep the frozen accept/reject bit exactly.
    arms["same_gate"] = np.where(arms["harmonic"] > 0, details["component"][1][:, 0], 0)
    return arms, details


def hit(p, m, scale=10):
    return (p > 0) & (scale * abs(p - m) <= m)


def paired(a, b):
    delta = a.astype(int) - b.astype(int)
    rng = np.random.default_rng(1002017)
    samples = rng.choice(delta, (10000, len(delta)))
    lo, hi = np.percentile(samples.mean(1) * 100, [2.5, 97.5])
    return f"+{sum(delta > 0)}/-{sum(delta < 0)} {delta.mean() * 100:+.3f} [{lo:+.3f},{hi:+.3f}] pp"


def summary(group, arms, m, mask):
    print(
        group,
        int(mask.sum()),
        "answered hit10 hit5 hit2 median_signed%_answered median_abs%_answered",
    )
    for name, p in arms.items():
        yes = mask & (p > 0)
        e = 100 * (p[yes] - m[yes]) / m[yes]
        print(
            name,
            int(yes.sum()),
            *(int((mask & hit(p, m, s)).sum()) for s in (10, 20, 50)),
            f"{np.median(e):+.3f} {np.median(abs(e)):.3f}" if len(e) else "NA NA",
        )


def extras(x, arms):
    """Three explicitly post-hoc ways to reuse the same full ViT lag curve."""
    p, d = arms["harmonic"], arms["first.dip"]
    arms["dip_else_h"] = np.where(d > 0, d, p)
    arms["h_else_dip"] = np.where(p > 0, p, d)
    snapped = p.copy()
    for i, anchor in enumerate(p):
        if not anchor:
            continue
        y = x[i, 0]
        is_peak = (y[1:] >= 0.25) & (y[1:] >= y[:-1]) & (y[1:] >= np.r_[y[2:], -np.inf])
        candidates = LAG[1:][is_peak & (abs(LAG[1:] - anchor) <= max(8, anchor / 10))]
        if len(candidates):
            snapped[i] = candidates[np.argmin(abs(candidates - anchor))]
    arms["near_peak"] = snapped


def ceiling(arms, target, mask):
    # Uses truth to choose the best already-returned answer, for an upper bound only.
    for scale in (10, 50):
        h, d, left = [mask & hit(arms[name], target, scale) for name in NAMES]
        print(
            "oracle",
            100 // scale,
            "N both H_only D_only H_or_D any_three",
            sum(mask),
            sum(h & d),
            sum(h & ~d),
            sum(d & ~h),
            sum(h | d),
            sum(h | d | left),
        )


def audit_real(folder):
    x, group, target, pred = real(folder)
    arms, detail = predict(x, pred)
    extras(x, arms)
    for g in ("stable", "variable", "outside", "too_few"):
        mask = group == g
        print(g, "N", int(mask.sum()))
        for name in NAMES:
            p, _, ok = detail[name]
            print(
                name,
                "answered, stage1_fail, disagree",
                int(sum(mask & (p > 0))),
                int(sum(mask & ~ok)),
                int(sum(mask & ok & (p == 0))),
            )
        if g in ("stable", "variable"):
            summary(g, arms, target, mask)
            ceiling(arms, target, mask)
    stable = group == "stable"
    m = target[stable]
    z = {k: v[stable] for k, v in arms.items()}
    h, d = z["harmonic"], z["first.dip"]
    print(
        "stable range", m.min(), m.max(), "all answered", int(sum(arms["harmonic"] > 0))
    )
    rng = np.random.default_rng(1002018)
    null = np.array([hit(rng.permutation(h), m).sum() for _ in range(10000)])
    print(
        "perm mean, max, p",
        null.mean(),
        null.max(),
        (1 + sum(null >= hit(h, m).sum())) / 10001,
    )
    print("max constant hit10", max(hit(k, m).sum() for k in GRID))
    for scale in (10, 20, 50):
        for name in ("first.dip", "left28", "fixed400"):
            print(
                100 // scale,
                "harmonic vs",
                name,
                paired(hit(h, m, scale), hit(z[name], m, scale)),
            )
        for name in ("same_gate", "component", "near_peak", "dip_else_h"):
            print(
                100 // scale,
                name,
                "vs harmonic",
                paired(hit(z[name], m, scale), hit(h, m, scale)),
            )
    both = (d > 0) & (h > 0)
    print("both answered", int(sum(both)))
    for name in ("harmonic", "first.dip", "same_gate", "near_peak"):
        p = z[name]
        e = 100 * (p[both] - m[both]) / m[both]
        print(
            name,
            "both hit2, median abs%, median signed%, median drift in periods after 10 cycles",
            hit(p[both], m[both], 50).sum(),
            f"{np.median(abs(e)):.3f}",
            f"{np.median(e):+.3f}",
            f"{np.median(abs(e)) / 10:.3f}",
        )
    for name in ("harmonic", "first.dip"):
        yes = hit(z[name], m)
        err = z[name][yes] - m[yes]
        print(
            name,
            "signed hit quantiles%, median points, shorter/equal/longer",
            np.round(np.quantile(100 * err / m[yes], [0.1, 0.5, 0.9]), 4),
            np.median(err),
            sum(err < 0),
            sum(err == 0),
            sum(err > 0),
        )
    p = detail["component"][1][stable, 0]
    g = detail["best"][1][stable, 0]
    delta = (p - h)[h > 0]
    print(
        "harmonic answered: refined right, median step, same as global max",
        sum(delta > 0),
        np.median(delta),
        sum((h > 0) & (p == g)),
    )
    print(
        "both, abs closer dip/harmonic/tie",
        *(
            int(np.sum(both & cond))
            for cond in (
                abs(d - m) < abs(h - m),
                abs(d - m) > abs(h - m),
                abs(d - m) == abs(h - m),
            )
        ),
    )
    print(
        "first.dip grid oracle max nearest lag error%",
        round(
            float(np.max(100 * np.min(abs(LAG[None, 1:] - m[:, None]), axis=1) / m)), 3
        ),
    )


def audit_synthetic(folder):
    for name, x, wave, m, pred in synthetic(folder):
        print(name)
        arms, detail = predict(x, pred)
        extras(x, arms)
        stable = np.isfinite(m)
        summary("stable", arms, m, stable)
        ceiling(arms, m, stable)
        ceiling(arms, m, m <= 48)
        for bound in (True, False):
            group = stable & ((m >= 304) == bound)
            print(
                "synthetic >=304" if bound else "synthetic <304",
                "N hit10 hit2",
                group.sum(),
                *(sum(group & hit(arms["harmonic"], m, s)) for s in (10, 50)),
            )
        neg = np.isin(
            wave, ["white", "pink", "AR0.5", "AR0.9", "AR0.99", "walk", "drift", "slow"]
        )
        print(
            "edge n",
            sum(m <= 48),
            "negative n",
            sum(neg),
            "changing/ambiguous n",
            sum(~neg & ~stable),
        )
        print("edge10 edge2 negatives worst_negative_count changing_answered")
        for k, p in arms.items():
            print(
                k,
                *(int(sum((m <= 48) & hit(p, m, scale))) for scale in (10, 50)),
                int(sum(neg & (p > 0))),
                max(sum((p > 0) & (wave == w)) for w in np.unique(wave[neg])),
                int(sum(~neg & ~stable & (p > 0))),
            )
        if name == "P9":
            for g in np.unique(wave[stable]):
                mask = wave == g
                p, _, ok = detail["harmonic"]
                print(
                    g,
                    "harmonic hit10/stage1_fail/disagree/wrong; first.dip/near_peak hit10",
                    sum(mask & hit(p, m)),
                    sum(mask & ~ok),
                    sum(mask & ok & (p == 0)),
                    sum(mask & (p > 0) & ~hit(p, m)),
                    *(sum(mask & hit(arms[k], m)) for k in ("first.dip", "near_peak")),
                )


def ideal():
    periods = np.array([40, 100, 200, 300, 400, 500, 560, 600])
    y = np.cos(2 * np.pi * LAG[None, :] / periods[:, None])
    scores = merit(np.repeat(y[:, None, :], 3, axis=1))
    print("Ideal cosine, truth / harmonic / component")
    for item in zip(periods, choose(scores)[0], choose(scores, refine=True)[0]):
        print(*item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("packs", type=Path)
    parser.add_argument("--s12-r", type=Path)
    args = parser.parse_args()
    audit_real(args.packs)
    ideal()
    if args.s12_r:
        audit_synthetic(args.s12_r)
