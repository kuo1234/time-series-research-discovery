"""Artificial stress fixtures. No signals from any actual recording or encoder.

A latent scene generates event intervals and score-like maps. Selection is a
separate stage and only receives the public View below. Half-open intervals.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class View:
    visual: np.ndarray
    old: tuple
    locks: tuple
    boxes: tuple


def scene(cfg, i):
    n = cfg["length"]
    rng = np.random.default_rng([cfg["seed"], i])
    t = np.arange(n)
    labels, boxes, old, locks = [], [], [], []
    # Correlated, noisy maps rather than a raw time series.
    maps = .07*rng.normal(size=(3, n)) + .065*rng.normal(size=n)
    maps += np.repeat(rng.normal(0, .055, (3, n//4)), 4, axis=1)

    def event(start, stop):
        labels.append((int(start), int(stop)))

    def peak(x, weight, width=1, jitter=1, shape=(1., 1., 1.)):
        shifts = rng.integers(-jitter, jitter+1, 3)
        for j, factor in enumerate(shape):
            maps[j] += weight*factor*rng.uniform(.88, 1.12)*np.exp(
                -.5*((t-x-shifts[j])/(width*(1.5 if j == 0 else 1)))**2)

    def box(a, b, main, *extra):
        boxes.append((a, b))
        locks.append(main)
        old.extend([main, *extra])

    # A short interior gap, a possible unique short donor, or no spare point.
    a = 94 + int(rng.integers(-5, 6))
    box(a-20, a+52, a, *([a+21, a+48] if i not in (1, 5, 8) else [a+48]))
    if i in (6, 9):
        event(a-60, a+1)
        event(a+21, a+22)
        peak(a+21, .40 if i == 6 else 1.4, .65, 0)
    else:
        event(a-18, a+54)
        maps[:, a-18:a+54] += .46
    peak(a, 1.35, 4)
    peak(a+48, .8, 3)

    # Two separated boxes. At distance 116 neither inner anchor can be
    # deleted alone. A sufficiently centered new point can protect both.
    b = 310 + int(rng.integers(-2, 3))
    sep = [116, 116, 128, 113, 116, 114, 126, 118, 120, 132][i]
    box(b-32, b+39, b, b+31)
    box(b+sep-37, b+sep+28, b+sep, b+sep-31)
    event(b-30, b+34)
    event(b+sep-33, b+sep+29)
    for x in (b, b+sep):
        peak(x, 1.3, 7)
    for x in (b+31, b+sep-31):
        peak(x, .28, 2)
    mid = b + sep//2
    if i in (0, 1, 3, 5, 7, 8):
        event(mid, mid+1+(i % 3))
    peak(mid, 1.85 if i in (0, 3, 5, 8) else .63, .7, 0)

    # Dense peaks inside an original box; capacities vary independently.
    c = 620 + int(rng.integers(-6, 7))
    add = [1, 0, 2, 1, 2, 0, 1, 2, 0, 1][i]
    box(c-10, c+60, c, *[c+17, c+34][:add], c+54)
    event(c-7, c+56)
    maps[:, c-7:c+56] += .48
    peak(c, 1.1, 3)
    peak(c+54, .82, 3)
    # A long boundary next to uncovered short events, including a singleton.
    box(817, 883, 859, 834)
    event(815, 884)
    peak(859, 1.2, 9)
    event(886, 887)
    event(890, 895)
    peak(886, 2.7 if i == 3 else 1.05, .8, 0 if i == 3 else 1)
    peak(892, 1.3, 1)
    # Two high-ranked points in different cells but the SAME long event.
    event(1054, 1154)
    maps[:, 1054:1154] += .65
    for x in (1066, 1147):
        peak(x, 3.9 if i == 4 else 1.28, 1.3, 0)
    # Dense singletons compete for the same cell. Plateaus test tie handling.
    for j, (l, h) in enumerate(((1270, 1271), (1275, 1276), (1283, 1286), (1300, 1301))):
        event(l, h)
        amp = 2.65 if i == 1 else rng.uniform(.65, 2.15)
        peak(l, amp, .75, int(i != 1), (.32 if i == 5 else 1., 1., .25 if i == 7 else 1.))
    event(1420, 1442)
    maps[:, 1420:1442] = 2.5 if i == 2 else 1.0
    # Old P0 short and extra long-free points. In some scenes there is a
    # unique 2-5 point hit, testing the cost of sacrificing a donor.
    box(1510, 1585, 1530, 1548, 1572)
    event(1529, 1534)
    if i in (2, 3, 6, 8):
        event(1547, 1550)
    peak(1530, 1.55, 3)
    peak(1548, .48 if i in (2, 6) else .95, .85, 0)
    # Deliberately imperfect evidence: false peaks and channel-specific clutter.
    for x in (215, 740, 992, 1664, 1733):
        shape = (1., .15, .15) if i in (5, 7) else rng.uniform(.25, 1., 3)
        peak(x, 3.3 if i == 8 else rng.uniform(.5, 1.9), 1.3, 1, shape)
    if i == 9:
        maps += .28*rng.normal(size=maps.shape)
    return View(maps, tuple(sorted(old)), tuple(sorted(locks)), tuple(boxes)), sorted(labels)


def perturb(view, kind):
    v = view.visual.copy()
    if kind == "shift":
        v[1], v[2] = np.roll(v[1], 2), np.roll(v[2], -2)
    elif kind == "flat":
        v = np.repeat(v.reshape(3, -1, 4).mean(axis=-1), 4, axis=1)
    elif kind == "decorrelate":
        v[2] = np.roll(v[2], 317)
    elif kind != "base":
        raise ValueError(kind)
    return View(v, view.old, view.locks, view.boxes)
