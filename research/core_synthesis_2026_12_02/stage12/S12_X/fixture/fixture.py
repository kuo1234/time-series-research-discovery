"""NumPy-only API: case, normal = pair("swap", period=240, phase=17, seed=1).

Sample.x/y: raw float64 / bool, length cycles*period. p0: nominal period in
samples. boundaries: observed cycle starts incl. end if exact; only adjacent
pairs are complete cycles. phase: samples cropped from the beginning. event
is [lo,hi) or None. event_cycle counts from zero BEFORE cropping. noise is
absolute Gaussian sigma. jitter is benign, rotation is phase-only. For a
benign rotation use the same x and ignore y. All controls share time noise.
"""
from typing import NamedTuple
import numpy as np

KINDS = ("swap", "seam", "rotation", "alternate", "missing", "duplicate",
         "stretch", "compress", "spike", "amp", "drift", "jitter", "recovery")


class Sample(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    p0: int
    boundaries: np.ndarray
    event: tuple[int, int] | None


def parts(p):
    # Equal B,C even for odd p. Allocate remainder to A,D.
    q = p // 4
    return [q + (p % 4)//2, q, q, p - 3*q - (p % 4)//2]


def segment(k, n, seam=False):
    u = np.clip((np.arange(n)/n - .1)/.8, 0, 1)
    v = np.sin(np.pi*u)**2
    v[u == 1] = 0
    b = v * (1 + .85*np.sin(2*np.pi*u))
    z = (v, b, np.roll(b[::-1], 1), -v)[k]
    if seam:
        # ABCD ramps connect; ACBD breaks three junctions.
        levels = [0, 1, -1, .5, 0]
        z = z + levels[k] + (levels[k+1]-levels[k])*np.arange(n)/n
    return z


def generate(kind="swap", *, period=240, cycles=14, phase=0, amplitude=1.,
             noise=.03, seed=0, event_cycle=None, control=False):
    """See module docstring. Alternate event must be even (A replaced by B)."""
    p = int(period)
    e = (cycles//4)*2 if event_cycle is None else int(event_cycle)
    if (kind not in KINDS or p != period or p < 16 or not 0 <= phase < p
            or not 2 <= e <= cycles-3 or (kind == "alternate" and e % 2)
            or noise < 0 or amplitude <= 0):
        raise ValueError("invalid kind, period, phase, event cycle, noise or amplitude")
    rng = np.random.default_rng(seed)
    t = cycles*p
    edges, blocks, event = [-phase], [], None
    while edges[-1] < t:
        i = len(blocks)
        active = kind if i == e and not control else None
        n = p
        if kind == "jitter":
            n += int(rng.integers(-max(1,p//40), max(1,p//40)+1))
        if active in ("stretch", "compress"):
            n += (1 if active == "stretch" else -1)*round(p*.25)
        lengths = parts(n)
        order = {"swap":"ACBD", "seam":"ACBD", "rotation":"BCDA",
                 "missing":"ABD", "duplicate":"ABCCD"}.get(active, "ABCD")
        if kind == "alternate" and (i % 2 or active):
            order = "DCBA"
        z = np.concatenate([segment(k, lengths[k], kind == "seam")
                            for k in map("ABCD".index, order)])
        a, b = 0, len(z)
        if active in ("swap", "seam"):
            a, b = lengths[0], n-lengths[-1]
        elif active == "spike":
            a, b = n//2, n//2+1
            z[a] += 2
        elif active == "amp":
            z *= 1.5
        elif active == "drift":
            z += .7*np.sin(np.pi*np.arange(n)/n)**2
        elif active == "recovery":
            a, b = lengths[0], sum(lengths[:2])
            z[a:b] *= -1
        if active and active != "jitter":
            event = edges[-1]+a, edges[-1]+b
        blocks.append(z)
        edges.append(edges[-1]+len(z))
    x = amplitude*np.concatenate(blocks)[phase:phase+t]
    x += np.random.default_rng(seed).normal(0, noise, t)
    y = np.zeros(t, bool)
    if event:
        y[slice(*event)] = True
    return Sample(x, y, p, np.array([s for s in edges if 0 <= s <= t]), event)


def pair(kind="swap", **kwargs):
    """Return (challenge, matched normal); jitter is normal in both."""
    return generate(kind, **kwargs), generate(kind, control=True, **kwargs)
