"""Label-free, fixed-quota rankings of frozen NIGHT03 GAIN exchanges."""

import numpy as np

if __package__:
    from .donor import _prominence, _window
else:
    from donor import _prominence, _window


def _relative_change(old, new):
    # Scale first so even opposite float64 extremes cannot overflow.
    scale = np.maximum(np.abs(old), np.abs(new))
    scale = np.where(scale == 0, 1.0, scale)
    with np.errstate(under='ignore'):
        x, y = old / scale, new / scale
        denom = np.abs(x) + np.abs(y)
        return np.divide(y - x, denom, out=np.zeros_like(x), where=denom > 0)


def rank_pairs(
    pairs: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
) -> dict[str, list[int]]:
    """Return complete index orders; take the same prefix length in each arm."""
    if not isinstance(pairs, list) or len(pairs) > 4:
        raise ValueError('expected a list of at most four GAIN pairs')

    groups = {'PIX': slice(0, 1), 'NET': slice(1, 4)}
    keys = {name: [] for name in groups}
    for i, (old, new) in enumerate(pairs):
        a, b = _window(old), _window(new)
        gain = (b[:, 2] > a[:, 2]) & (_prominence(b) >= _prominence(a))
        change = _relative_change(a[:, 2], b[:, 2])
        for name, rows in groups.items():
            keys[name].append((-gain[rows].mean(), -np.median(change[rows]), i))

    orders = {name: [i for _, _, i in sorted(scores)] for name, scores in keys.items()}
    orders['FIRST'] = list(range(len(pairs)))
    return orders
