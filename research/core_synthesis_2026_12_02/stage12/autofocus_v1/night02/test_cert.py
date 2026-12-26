"""Exact loss certificates on 0-based point sets. Run directly for tests."""

from operator import index
import unittest


def _prepare(n, old, new):
    n = index(n)
    if n < 0:
        raise ValueError('n must be nonnegative')
    old, new = set(map(index, old)), set(map(index, new))
    if any(not 0 <= p < n for p in old | new):
        raise ValueError('point outside [0, n)')

    # Each removed point and the new-free gap [left, stop) containing it.
    stops = iter(sorted(new))
    left, stop = 0, next(stops, n)
    gaps = []
    for p in sorted(old - new):
        while stop < p:
            left, stop = stop + 1, next(stops, n)
        gaps.append((p, left, stop))
    return n, gaps


def _pack(gaps, length):
    count = ready = 0
    for p, left, stop in gaps:
        start = max(ready, left, p - length + 1)
        if start <= min(p, stop - length):
            count += 1
            ready = start + length + 1  # one normal point after [start, start+length)
    return count


def bound(n, old, new, length) -> int:
    """Maximum number of separated length-L events hit by old but not new."""
    length = index(length)
    if length < 1:
        raise ValueError('length must be positive')
    _, gaps = _prepare(n, old, new)
    return _pack(gaps, length)


def profile(n, old, new):
    """Return (first_length, last_length, bound) plateaus, inclusive, over 1..n."""
    n, gaps = _prepare(n, old, new)
    runs = []
    first = 1
    while first <= n:
        value = _pack(gaps, first)
        if not value:
            runs.append((first, n, 0))
            break
        lo, hi = first, n + 1  # equal value, strictly smaller value
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if _pack(gaps, mid) == value:
                lo = mid
            else:
                hi = mid
        runs.append((first, lo, value))
        first = hi
    return runs


def _runs(n, mask):
    """Independent oracle input: maximal runs of ones in a binary labeling."""
    start = None
    for i in range(n + 1):
        if mask & (1 << i):
            if start is None:
                start = i
        elif start is not None:
            yield i - start, (1 << i) - (1 << start)
            start = None


class TestCertificate(unittest.TestCase):
    def test_exhaustive(self):
        for n in range(1, 8):
            points = [tuple(i for i in range(n) if m & (1 << i))
                      for m in range(1 << n)]
            labels = [tuple(_runs(n, m)) for m in range(1 << n)]
            for a, old in enumerate(points):
                for b, new in enumerate(points):
                    if len(old) != len(new):
                        continue
                    exact, mixed = [0] * n, [0] * n
                    for events in labels:
                        counts = [0] * n
                        for length, bits in events:
                            if bits & a and not (bits & b):
                                counts[length - 1] += 1
                        total = 0
                        for i in reversed(range(n)):
                            total += counts[i]
                            exact[i] = max(exact[i], counts[i])
                            mixed[i] = max(mixed[i], total)
                    case = (n, old, new)
                    actual = [bound(*case, length) for length in range(1, n + 1)]
                    self.assertEqual(actual, exact, case)
                    self.assertEqual(actual, mixed, case)
                    expanded = [(i, v) for lo, hi, v in profile(*case)
                                for i in range(lo, hi + 1)]
                    self.assertEqual(expanded, list(enumerate(exact, 1)), case)

    def test_same_new_gap(self):
        new = {0, 9, 10, 11}
        self.assertEqual(bound(12, {0, 1, 3, 9}, new, 3), 1)
        self.assertEqual(bound(12, {0, 1, 8, 9}, new, 3), 2)

    def test_edges(self):
        self.assertEqual(bound(0, [], [], 1), 0)
        self.assertEqual(bound(3, [0], [2], 4), 0)
        self.assertEqual(bound(4, [3, 0, 0], [1, 2], 1), 2)
        self.assertEqual(bound(4, [0, 3], [], 2), 1)  # adjacent is not separated
        self.assertRaises(ValueError, bound, 3, [0], [1], 0)
        self.assertRaises(ValueError, bound, 3, [-1], [1], 1)
        self.assertRaises(ValueError, bound, 3, [1], [3], 1)

    def test_large(self):
        n = 900_000
        old, new = range(0, n, 2000), range(1000, n, 2000)
        self.assertEqual(profile(n, old, new),
                         [(1, 1000, 450), (1001, 1999, 449), (2000, n, 0)])


if __name__ == '__main__':
    unittest.main()
