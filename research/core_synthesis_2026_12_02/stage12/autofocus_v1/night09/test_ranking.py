"""Run with python test_ranking.py (NumPy only)."""
import numpy as np
from ranking import predict


def flat(n=512):
    x = {k: np.zeros(n) for k in ('d', 'fine', 'local', 'c', 'c2', 'deep', 'ink')}
    return dict(x, boxes=np.empty((0, 2), int))


def checked(x):
    y = predict(x)
    assert set(y) == {'C1', 'C2', 'C3'}
    for v in y.values():
        assert v.dtype == np.float64 and v.shape == x['d'].shape and np.isfinite(v).all()
    assert np.all(y['C3'] >= x['d'])
    return y


def test_controls():
    for n in (0, 1, 512):
        x = flat(n)
        for a in x.values():
            a.fill(3)
        y = checked(x)
        assert not y['C1'].any() and not y['C2'].any()
        np.testing.assert_array_equal(y['C3'], x['d'])

    x = flat()
    span, p = slice(100, 200), 350
    for k in ('c', 'c2', 'deep'):
        x[k][span] = 1
    base = checked(x)
    for v in base.values():
        assert np.all(v[span] == v.max()) and v.max() > v[p]
    for k in ('fine', 'local'):
        x[k][p] = 1
    x['ink'][p] = -10
    negative = checked(x)
    x['ink'][p] = 10
    both = checked(x)
    for k, v in both.items():
        assert np.all(v >= base[k]) and v[p] > negative[k][p] > v[0]
    assert both['C1'][100] > both['C1'][p]
    assert both['C2'][p] > both['C2'][100]
    x['d'][0] = 5
    x['boxes'] = np.array([[0, 1], [100, 200]])
    x['c2'] = x['c']  # W240 fallback
    for a in x.values():
        a.flags.writeable = False
    y = checked(x)
    assert y['C3'][0] >= 5 and y['C3'][100] > y['C3'][1]
    np.testing.assert_allclose(y['C3'], x['d'] + x['d'].std() * both['C2'])
    for k in ('C1', 'C2'):
        np.testing.assert_array_equal(y[k], both[k])


def test_validation():
    for key, bad in [('fine', np.zeros(3)), ('local', np.zeros((4, 1))),
                     ('c2', np.zeros(4, np.float32)), ('ink', np.full(4, np.nan)),
                     ('d', np.full(4, np.inf)), ('boxes', np.zeros(2, int)),
                     ('boxes', np.array([[0., 2.]])), ('boxes', np.array([[1, 1]])),
                     ('boxes', np.array([[-1, 2]])), ('boxes', np.array([[0, 5]]))]:
        with np.testing.assert_raises(ValueError):
            predict(dict(flat(4), **{key: bad}))
    x = flat(4)
    for a in x.values():
        if a.ndim == 1:
            a[:2] = [-np.finfo(float).max, np.finfo(float).max]
    checked(x)


if __name__ == '__main__':
    test_controls()
    test_validation()
    print('ranking controls and validation passed')
