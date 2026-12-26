import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
"""Run directly with python3 -B test_motif.py. Synthetic arrays only."""

import numpy as np

if __package__:
    from .motif import scores
else:
    from motif import scores


def fixture():
    st = np.r_[np.arange(17) * 60, 997]  # final row overlaps [997, 1020)
    dual = np.zeros((len(st), 60))
    ref4 = np.full((len(st), 15, 8), -1, dtype=np.int32)
    return dual, ref4, ref4.copy(), st


def test_shape_and_control():
    x, a, b, st = fixture()
    j = 37  # shifted center = 5, preserving phase 1 across wrap
    x[0, j-2:j+3] = [0, 1, 4, 2, 0]
    a[0, j//4] = np.arange(1, 9)
    b[0, j//4] = np.arange(9, 17)
    for r in range(1, 17):
        c = j + (-1 if r % 2 else 1)
        x[r] = 10
        x[r, c-2:c+3] += 3 * x[0, j-2:j+3]
        x[r, 5] = 6
    x[1, j-3:j+4] = 0  # one corrupt neighbor must not dominate
    result = scores(x, a, b, st, [j])
    np.testing.assert_allclose(result['MOTIF'], 0, atol=1e-14)
    assert result['REVERSE'][0] > 0
    assert result['EDGE'][0] == 4
    # Only the second layer changes; opposite curvature is not a match.
    x[9:17, j-3:j+4] *= -1
    half = scores(x, a, b, st, [j])
    assert half['MOTIF'][0] > 0
    x[1:9, j-3:j+4] *= -1
    both = scores(x, a, b, st, [j])
    np.testing.assert_allclose(both['MOTIF'], 2 * half['MOTIF'])
    np.testing.assert_array_equal(both['REVERSE'], result['REVERSE'])


def test_tail_and_edge():
    x, a, b, st = fixture()
    x[16, 50] = 7
    x[17, 13] = 99  # same timestamp as row 16, offset 50; not the owner
    x[17, 59] = 11
    x[17, 51:57] = [0, 1, 2, 4, 5, 6]
    x[17, 57:59] = 100  # excluded from the EDGE baseline
    a[17, 14] = b[17, 14] = np.arange(8)
    a[16, 12] = b[16, 12] = np.arange(8)
    points = [1056, 1010, 1056, 1057, -1, 0]
    result = scores(x, a, b, st, points)
    assert set(result) == {'MOTIF', 'REVERSE', 'EDGE'}
    for y in result.values():
        assert y.shape == (len(points),) and np.isfinite(y).all()
        assert y[0] == y[2] and not y[3:].any()
    np.testing.assert_array_equal(result['EDGE'], [8, 7, 8, 0, 0, 0])
    assert np.all(result['MOTIF'][:3] > 0)
    assert all(v.shape == (0,) for v in scores(x, a, b, st, []).values())


def test_invalid_references():
    x, a, b, st = fixture()
    x[17, 30] = 3
    a[17, 7] = b[17, 7] = np.arange(8)
    for bad in (-1, -2, len(st), 1, 17, 16):  # missing, OOB, duplicate, self, overlap
        b[17, 7, 0] = bad
        y = scores(x, a, b, st, [1027])
        assert y['MOTIF'][0] == y['REVERSE'][0] == 0 and y['EDGE'][0] == 3
    b[17, 7, 0] = 0
    x[0, 58] = np.nan  # invalid control profile suppresses both reference arms
    y = scores(x, a, b, st, [1027])
    assert y['MOTIF'][0] == y['REVERSE'][0] == 0
    x[17, 30] = np.inf
    assert all(v[0] == 0 for v in scores(x, a, b, st, [1027]).values())


if __name__ == '__main__':
    test_shape_and_control()
    test_tail_and_edge()
    test_invalid_references()
    print('motif tests passed')
