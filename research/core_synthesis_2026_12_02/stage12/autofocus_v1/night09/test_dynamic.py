"""Run directly with python test_dynamic.py."""
import numpy as np
from dynamic import propose


LONG = ('c', 'c2', 'deep')
SHORT = ('d', 'fine', 'local', 'ink')
ARMS = ('B1', 'B2', 'B3', 'B4')


def blank(n=500, value=0.):
    return {k: np.full(n, value, dtype=float) for k in LONG + SHORT}


def test_flat_and_invalid():
    for n in (0, 4, 5, 60, 61, 500):
        for value in (0., 42., -1.):
            assert propose(blank(n, value)) == {k: ([], []) for k in ARMS}
    for bad in (np.full(500, np.nan), np.full(500, np.inf), np.zeros(499),
                np.zeros((500, 1)), np.zeros(500, dtype=np.float32)):
        try:
            propose(dict(blank(), deep=bad))
        except ValueError:
            continue
        raise AssertionError('bad score accepted')


def test_ties_and_edges():
    x = blank()
    for v in x.values():
        v[[0, 2, 20, 23, 497, 499]] = 3.
        v[80:84] = 4.
    want = {k: ([], [81, 2, 20, 497]) for k in ARMS}
    assert propose(x) == want
    assert propose(dict(x, boxes=np.array([[0, 500]]))) == want


def test_long_first():
    x = blank()
    for k in LONG:
        x[k][:61] = x[k][200:281] = 1.
    before = propose(x)
    for k in SHORT:
        x[k][[30, 248, 405]] = 10.
    for arm, (longs, shorts) in propose(x).items():
        assert longs == before[arm][0] == [30, 240]
        assert shorts == [248, 405]
        assert all(type(p) is int for p in longs + shorts)


def test_arms():
    x = blank()
    x['deep'][100:161] = x['ink'][50] = 2.
    x['ink'][70] = -10.
    result = propose(x)
    assert result['B1'] == ([130], [50])
    assert result['B2'] == result['B4'] == ([], [])
    # Three agreeing experts: 12, 4, 3.6. Third price exceeds 3.6.
    x = blank()
    for k in SHORT[:3]:
        x[k][[200, 100, 300]] = [12., 4., 3.6]
    result = propose(x)
    assert result['B2'] == ([], [200, 100, 300])
    assert result['B3'] == ([], [200, 100])
    assert result['B4'] == ([], [200])
    # Moderate consensus can qualify B2 without opening B4 anywhere.
    for k in SHORT[:3]:
        x[k][:] = np.arange(500) % 3 - 1.
        x[k][100] = 6.
    result = propose(x)
    assert result['B2'] == ([], [100]) and result['B4'] == ([], [])


if __name__ == '__main__':
    test_flat_and_invalid()
    test_ties_and_edges()
    test_long_first()
    test_arms()
    print('dynamic tests passed')
