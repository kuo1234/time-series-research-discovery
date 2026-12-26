"""Synthetic tests; no series data or inference code required."""

import unittest
from itertools import combinations_with_replacement

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cost_model import estimate


def first_cover(n):
    """Enumerate full windows and the optional tail in chronological order."""
    starts = list(range(0, n - 59, 60))
    if starts[-1] + 60 < n:
        starts.append(n - 60)
    owner = {}
    for start in starts:
        for p in range(start, start + 60):
            owner.setdefault(p, start)
    return owner


class CostModelTest(unittest.TestCase):
    def test_empty(self):
        result = estimate(240, [], [])
        self.assertEqual(result, dict(queries=0, views=0, chunk_views=0,
                                      center_queries=0, center_views=0))
        self.assertTrue(all(type(value) is int for value in result.values()))

    def test_all_tail_remainders_and_center_pairs(self):
        for n in range(240, 300):
            owner = first_cover(n)
            # Include the last full stride and the entire uncovered suffix.
            positions = range(180, n)
            neighborhoods = {
                p: {min(n - 1, max(0, p + offset)) for offset in range(-2, 3)}
                for p in positions
            }
            for a, b in combinations_with_replacement(positions, 2):
                queries = neighborhoods[a] | neighborhoods[b]
                views = len({owner[q] for q in queries})
                expected = dict(queries=len(queries), views=views, chunk_views=views,
                                center_queries=len({a, b}),
                                center_views=len({owner[a], owner[b]}))
                self.assertEqual(estimate(n, [a], [b]), expected, (n, a, b))

    def test_adjacent_across_stride_and_repeated_centers(self):
        self.assertEqual(estimate(240, [59, 60], [60, 59]),
                         dict(queries=6, views=2, chunk_views=2,
                              center_queries=2, center_views=2))

    def test_clamp_at_both_ends(self):
        self.assertEqual(estimate(241, [0, 1], [239, 240]),
                         dict(queries=8, views=3, chunk_views=3,
                              center_queries=4, center_views=3))

    def test_global_order_before_chunking(self):
        self.assertEqual(estimate(240, [130, 10], [145, 30]),
                         dict(queries=20, views=2, chunk_views=2,
                              center_queries=4, center_views=2))

    def test_overlap_before_chunking_and_partial_last_chunk(self):
        # 8..13 and 28..32: the eleventh query reuses the same original.
        self.assertEqual(estimate(240, [10, 11], [11, 30]),
                         dict(queries=11, views=1, chunk_views=2,
                              center_queries=3, center_views=1))

    def test_four_chunks_one_original(self):
        self.assertEqual(estimate(240, [2, 7, 12, 17], [22, 27, 32, 37]),
                         dict(queries=40, views=1, chunk_views=4,
                              center_queries=8, center_views=1))

    def test_invalid_input(self):
        for args in [(239, [], []), (240, [], [1]), (240, [1]*5, [2]*5),
                     (240, [-1], [0]), (240, [0], [240])]:
            with self.assertRaises(ValueError):
                estimate(*args)
        for args in [(240.0, [], []), (240, (1,), [2]), (240, [1], [2.0]),
                     (240, [False], [2])]:
            with self.assertRaises(TypeError):
                estimate(*args)


if __name__ == '__main__':
    unittest.main()
