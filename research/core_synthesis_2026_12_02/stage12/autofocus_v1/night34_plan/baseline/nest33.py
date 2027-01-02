"""One optional, strictly interior pulse in a long state, per phase.
The child is marginalized into its parent before the outer partition is solved.
"""
import numpy as np

from experts33 import check, decode

NEST_ARMS = ('NEST','SHIFT_CHILD')


def windows(x, width):
    """All valid box sums, without subtracting two long, nearly equal prefixes."""
    check(0 < width <= len(x), 'box width')
    blocks = np.pad(x, (0, -len(x) % width)).reshape(-1, width)
    sums = np.cumsum(blocks[:, ::-1], axis=1)[:, ::-1].copy()
    sums[:-1, 1:] += np.cumsum(blocks[1:, :-1], axis=1)
    return sums.ravel()[:len(x)-width+1]


def nested(m, edges, arm='NEST'):
    """Return outer type marginals and the joint mass P(parent AND child at i)."""
    check(arm in NEST_ARMS, 'nested arm')
    pulse, = [np.exp(w) for k,d,w in edges if k == 0 and d == 1]
    check(pulse.shape == (m,) and np.isfinite(pulse).all(), 'pulse lattice')
    if arm == 'SHIFT_CHILD':
        # Only the proposed child is displaced. Top-level edges stay registered.
        pulse = np.roll(pulse, m//2)
    effective = []
    denom = {}
    for k,d,w in edges:
        if k == 1 and d >= 4:
            # d-2 equally likely interior sites. No reward just for being longer.
            size = d-2
            z = 1. + windows(pulse[1:-1], size)/size
            denom[d] = size*z
            w = w + np.log(z)
        effective.append((k,d,w))

    child = np.zeros(m)
    def collect(k, d, marginal):
        if k == 1 and d >= 4:
            # A parent starting at s can explain a pulse at s+1 ... s+d-2.
            coeff = marginal/denom[d]
            adjacent = windows(np.pad(coeff, d-3), d-2)
            child[1:-1] += pulse[1:-1]*adjacent

    outer = decode(m, effective, on_edge=collect)
    check(np.all(child >= 0.) and np.all(child <= outer[1]+1e-8), 'child outside state')
    return outer, np.minimum(child, outer[1])
