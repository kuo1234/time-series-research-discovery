"""Post-hoc stability and counterexamples, with a standalone candidate."""

import numpy as np

from common import R, read, run
from harmonic import estimate, merit, select
from period import PARTS, methods


def main():
    rows = read(R / "PERIOD8/curves.csv")
    x = np.array([[np.fromstring(r[k], sep=" ") for k in PARTS] for r in rows])
    z = x[:, :, 1:]
    truth = np.array([float(r["p"] or 0) for r in rows])
    pos = np.array([r["kind"] == "stable" for r in rows])
    speed = np.array([r["kind"] == "speed" for r in rows])
    neg = ~pos & ~speed
    print(
        "Rule | right at 10%, 5%, 2%, exact | reject stable | speed on | false open | signed median, mean absolute relative err % among accepted stable"
    )

    def score(name, y):
        err = (y[pos] - truth[pos]) / truth[pos]
        fired = err[y[pos] > 0]
        print(
            name,
            *[(abs(err) <= k).sum() for k in (0.1, 0.05, 0.02, 0)],
            (y[pos] == 0).sum(),
            (y[speed] > 0).sum(),
            (y[neg] > 0).sum(),
            f"{100 * np.median(fired):.3f} {100 * np.mean(abs(fired)):.3f}",
        )

    y = select(*merit(z))
    assert np.array_equal(y, dict(methods(x))["ls4-0.05"])
    assert np.array_equal(y, [estimate(a) or 0 for a in x])
    assert (
        estimate(np.ones((3, 143))) is None
        and estimate(np.full((3, 144), np.nan)) is None
    )
    score("frozen", y)
    print(
        "Stable rejects",
        [
            (r["p"], r["sigma"], r["harmonic"])
            for r, b in zip(rows, pos & (y == 0), strict=True)
            if b
        ],
    )
    for h in (1, 2, 3, 4, 5, 6):
        grid, d = merit(z, h=h)
        for tol in (0, 0.01, 0.025, 0.05, 0.1):
            score(f"h{h}/tol{tol}", select(grid, d, tol))
    score("step4", select(*merit(z, step=4)))
    for last in (300, 400, 500):
        score(
            "lag" + str(last),
            select(*merit(z[:, :, : 1 + (last - 32) // 4], last=last)),
        )
    for shift in (1, 2, 4):
        score("offset" + str(shift * 4), select(*merit(np.roll(z, shift, axis=2))))
    for sigma in (0.01, 0.05, 0.1):
        score(
            "noise" + str(sigma),
            select(*merit(z + np.random.default_rng(123).normal(size=z.shape) * sigma)),
        )
    # Analytic curves are tests of the readout, not ViT outputs.
    lag = np.arange(32, 601, 4)

    def cos(p):
        return np.cos(2 * np.pi * lag / p)

    for name, a in [
        ("single40", cos(40)),
        ("weak80", 0.98 * cos(40) + 0.02 * cos(80)),
        ("mixture", 0.65 * cos(80) + 0.35 * cos(137)),
        ("damped", np.exp(-lag / 110) * cos(80)),
        ("pure540", cos(540)),
        ("offset80", np.cos(2 * np.pi * (lag + 20) / 80)),
        ("tiny", 0.8 + 1e-5 * cos(80)),
        ("noisy_constant", 0.8 + np.random.default_rng(0).normal(0, 0.001, len(lag))),
    ]:
        print("analytic", name, estimate(np.tile(a, (3, 1))))
    # No ground truth needed to expose how a near-constant curve can open.
    for amp in (0.1, 0.01, 1e-5):
        score("compress" + str(amp), select(*merit(0.8 + amp * z)))


if __name__ == "__main__":
    run(main, __file__, files=False)
