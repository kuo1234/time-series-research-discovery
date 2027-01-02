"""DONOR02: independent vetoes for one frozen GAIN exchange."""

import numpy as np


_ARMS = ('PIX', 'L4', 'L8', 'L12')


def _window(data):
    if not isinstance(data, dict) or data.keys() != set(_ARMS):
        raise ValueError('expected exactly PIX, L4, L8, L12')
    rows = [data[k] for k in _ARMS]
    if any(not isinstance(x, np.ndarray) or x.shape != (5,) or x.dtype.kind not in 'iuf'
           for x in rows):
        raise ValueError('each arm must be a real numeric ndarray of shape (5,)')
    window = np.stack(rows).astype(np.float64, copy=False)
    if not np.isfinite(window).all():
        raise ValueError('responses must be finite')
    return window


def _prominence(window):
    # Twice the centered midrank. Copies of the center contribute zero.
    center = window[:, 2:3]
    return (center > window).sum(axis=1) - (center < window).sum(axis=1)


def decide(old: dict[str, np.ndarray], new: dict[str, np.ndarray]) -> dict[str, bool]:
    """True permits this exact exchange; False retains the donor. No relocation."""
    a, b = _window(old), _window(new)
    gain = (b[:, 2] > a[:, 2]) & (_prominence(b) >= _prominence(a))
    votes = gain[1:]
    ink_ok = False
    if a[0, 2] > 0 and b[0, 2] > 0:
        # Compare new distance / new ink against old distance / old ink.
        # Scale both sides of each comparison alike to bound the products.
        centers = np.stack((a[:, 2], b[:, 2]))
        scale = np.abs(centers).max(axis=0)
        with np.errstate(under='ignore'):
            x, y = centers / np.where(scale > 0, scale, 1.0)
            efficient = y[1:] * x[0] > x[1:] * y[0]
        ink_ok = bool(np.count_nonzero(votes & efficient) >= 2)
    return {
        'PIX': bool(gain[0]),
        'CONSENSUS': bool(np.count_nonzero(votes) >= 2),
        'INK': ink_ok,
    }
