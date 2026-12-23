"""No encoder or numeric detector. Only the cosine similarity curves from ViT."""

from collections import Counter

import numpy as np
from scipy.signal import detrend

from common import ROOT, R, read, run

H = np.arange(28, 601, 4)
P = np.arange(32, 601)
PARTS = ("full", "left", "right")


def normalize(x, linear):
    u = detrend(x, axis=-1) if linear else x - x.mean(-1, keepdims=True)
    return u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)


def agree(h, good):
    return np.where(
        good.all(1) & (abs(h - h[:, [0]]) <= np.maximum(8, h[:, [0]] * 0.1)).all(1),
        h[:, 0],
        0,
    )


def methods(curves):
    x = curves.reshape(-1, len(H))
    v = x[:, 1:]
    trough = v.min(1) < 0

    def add(name, h, good):
        h = h.reshape(-1, 3)
        yield name, agree(h, good.reshape(-1, 3))
        yield name + ".dip", agree(h, (good & trough).reshape(-1, 3))

    for name in ("original", "left28", "veto", "relative", "first", "multiples"):
        peak = (v >= np.column_stack([v[:, 1:], np.full(len(v), -np.inf)])) & (
            v >= x[:, :-1]
        )
        if name in ("original", "veto"):
            peak[:, 0] = v[:, 0] >= v[:, 1]
        best = v.max(1, keepdims=True)
        if name == "first":
            peak &= v >= 0.25
        elif name == "relative":
            peak &= (v >= 0.8 * best) & (v >= 0.25)
        elif name == "multiples":
            peak &= v >= 0.25
            scores = v.copy()
            for i, p in enumerate(H[1:]):
                seq = [v[:, i]]
                for j in (2, 3):
                    if p * j <= 600:
                        seq.append(x[:, abs(H - p * j) <= 4].max(1))
                scores[:, i] = np.mean(seq, axis=0)
            scores[~peak] = -np.inf
            peak &= scores >= scores.max(1, keepdims=True) - 0.05
        else:
            peak &= v >= best - 0.05
        ix = peak.argmax(1)
        good = peak.any(1) & (v[np.arange(len(v)), ix] >= 0.25)
        if name == "veto":
            good &= (ix > 0) | (x[:, 0] <= x[:, 1])
        yield from add(name, H[1:][ix], good)
    # Nonnegative cosine evidence at candidate periods, no use of the truth.
    angle = 2 * np.pi * H[None, 1:] / P[:, None]
    for linear in (False, True):
        unit = normalize(v, linear)
        f, g = [
            np.maximum(0, unit @ normalize(np.cos(angle * j), linear).T) for j in (1, 2)
        ]
        for name, w in [("cos", 0), ("half", 0.5), ("both", 1.0)]:
            fit = f * f + w * g * g
            yield from add(
                name + (".linear" if linear else ""),
                P[fit.argmax(1)],
                fit.max(1) >= 0.25,
            )
        # Magnitude-only spectral comparator. Dropping phase can accept drift.
        sine = unit @ normalize(np.sin(angle), linear).T
        real = unit @ normalize(np.cos(angle), linear).T
        amp = sine * sine + real * real
        yield from add(
            "spectrum" + (".linear" if linear else ""),
            P[amp.argmax(1)],
            amp.max(1) >= 0.25,
        )
    corr = np.stack(
        [
            (normalize(v[:, :-j], False) * normalize(v[:, j:], False)).sum(1)
            for j in range(8, 76)
        ],
        1,
    )
    pk = (
        (corr >= np.roll(corr, 1, axis=1))
        & (corr >= np.roll(corr, -1, axis=1))
        & (corr >= np.maximum(0.5, corr.max(1, keepdims=True) - 0.05))
    )
    yield from add("recur<=300", 32 + pk.argmax(1) * 4, pk.any(1))
    # Post hoc. Fit orthogonal projections on simultaneous harmonics (including DC).
    centered = normalize(v, False)
    theta = np.cos(angle[:, :, None] * np.arange(1, 5))
    for h in (2, 4):
        atoms = theta[:, :, :h] - theta[:, :, :h].mean(1, keepdims=True)
        coeff = np.linalg.pinv(atoms)
        projection = coeff.reshape(-1, v.shape[1]) @ centered.T
        projection = projection.reshape(len(P), h, len(x))
        raw = atoms.transpose(0, 2, 1).reshape(-1, v.shape[1]) @ centered.T
        quality = (projection * raw.reshape(len(P), h, len(x))).sum(1).T
        # Always require a positively signed fundamental.
        valid = projection[:, 0, :].T > 0
        merit = np.where(valid, quality, -np.inf)
        for tol in (0, 0.05):
            pick = (merit >= merit.max(1, keepdims=True) - tol).argmax(1)
            yield from add(
                f"ls{h}-{tol}", P[pick], merit[np.arange(len(v)), pick] >= 0.5
            )
    c = normalize(v, False) @ normalize(np.cos(angle), False).T
    fundamental = P[c.argmax(1)]
    for allowed in (2, 4):
        # Resolve harmonic ambiguity by reading actual similarity at multiples.
        hyp = fundamental[:, None] * np.arange(1, allowed + 1)
        closest = np.minimum(142, np.rint((hyp - 32) / 4).astype(int))
        near = np.maximum.reduce(
            [
                np.take_along_axis(v, np.clip(closest + j, 0, 142), axis=1)
                for j in (-1, 0, 1)
            ]
        )
        near[hyp > 600] = -np.inf
        j = (near >= near.max(1, keepdims=True) - 0.05).argmax(1)
        pick = hyp[np.arange(len(v)), j]
        yield from add(
            f"refine{allowed}", pick, (c.max(1) >= 0.5) & (near.max(1) >= 0.25)
        )


def summarize(rows, curves, label):
    kind = np.array([r["kind"] for r in rows])
    truth = np.array([float(r["p"] or 0) for r in rows])
    stable = kind == "stable"
    edge = stable & (truth <= 48)
    negatives = list(dict.fromkeys(kind[~(stable | (kind == "speed"))]))
    print(
        label,
        "stable and edge denominators",
        stable.sum(),
        edge.sum(),
        "| correct, edge, speed active, negatives",
        *negatives,
    )
    preds = dict(methods(curves))
    for key, h in preds.items():
        yes = (abs(h - truth) <= 0.1 * truth) & stable
        if label == "new" or key in (
            "original",
            "left28",
            "relative",
            "cos",
            "cos.dip",
            "half.dip",
            "both.dip",
            "half.linear.dip",
            "ls4-0",
            "ls4-0.05",
            "refine4",
        ):
            print(
                key,
                yes.sum(),
                (yes & edge).sum(),
                (h[kind == "speed"] > 0).sum(),
                *[(h[kind == ng] > 0).sum() for ng in negatives],
            )
    if label != "new":
        return
    for key in [
        "original",
        "left28",
        "relative",
        "cos.dip",
        "half.dip",
        "both.dip",
        "half.linear.dip",
        "ls4-0.05",
        "refine4",
    ]:
        h = preds[key]
        good = abs(h - truth) <= 0.1 * truth
        print(
            key,
            "wrong true->estimated",
            sorted(
                Counter(
                    (int(a), int(b))
                    for a, b in zip(
                        truth[stable & ~good], h[stable & ~good], strict=True
                    )
                ).items()
            ),
        )
        for field in ("sigma", "harmonic"):
            print(
                key,
                field,
                *[
                    f"{v}={sum(good[j] for j, r in enumerate(rows) if stable[j] and r[field] == v)}"
                    for v in sorted({r[field] for r in rows if r["kind"] == "stable"})
                ],
            )
    for key in ["left28", "cos.dip", "half.dip"]:
        h = preds[key]
        print(
            key,
            "paired to original gained lost",
            *[
                int((good & ~bad).sum())
                for good, bad in [
                    (
                        stable & (abs(a - truth) <= 0.1 * truth),
                        stable & (abs(b - truth) <= 0.1 * truth),
                    )
                    for a, b in ((h, preds["original"]), (preds["original"], h))
                ]
            ],
        )
    print(
        "slow all parts positive",
        ((curves[kind == "slow"][:, :, 1:].min((1, 2))) > 0).sum(),
    )
    print(
        "walk 28>32 in 3/3",
        (curves[kind == "walk"][:, :, 0] > curves[kind == "walk"][:, :, 1])
        .all(1)
        .sum(),
    )


def main():
    rows = read(R / "PERIOD8/curves.csv")
    x = np.array([[np.fromstring(r[k], sep=" ") for k in PARTS] for r in rows])
    assert x.shape == (376, 3, 144)
    summarize(rows, x, "new")
    folder = ROOT / "S12_X/P1B_P2A"
    old = read(folder / "validation7.csv")
    data = {
        (r["key"], r["part"]): np.fromstring(r["curve"], sep=" ")[5:]
        for r in read(folder / "curves8.csv")
    }
    for seed in sorted({r["seed"] for r in old}):
        s = [r for r in old if r["seed"] == seed]
        summarize(s, np.array([[data[r["key"], k] for k in PARTS] for r in s]), seed)


if __name__ == "__main__":
    run(main, __file__, files=False)
