"""Checks for the additions in taxonomy_full.py (run after check.py)."""
import numpy as np
from profile_cpu import measure
from taxonomy_full import classify, measure_level, sliding_max
from freeze import LEVELS

rng = np.random.default_rng(5)
for n, K in [(1, 1), (10, 3), (97, 10), (64, 64), (500, 37)]:
    w = rng.normal(size=n)
    brute = np.lib.stride_tricks.sliding_window_view(w, K).max(1)
    assert np.array_equal(sliding_max(w, K), brute)

# Unknown handling: never silently "not novel".
base = {f'{k}_{v}': 0.0 for k in LEVELS for v in ('z', 'raw')}
assert classify(base) == 'NONE'
assert classify({**base, 'short_z': None}) == 'UNKNOWN'
assert classify({**base, 'short_z': 100.0, 'cycle_z': None}) == 'SHORT'
assert classify({**base, 'short_z': None, 'cycle_z': 100.0}) == 'UNKNOWN'
assert classify({**base, 'long_raw': None}) == 'UNKNOWN'
assert classify({**base, 'long_raw': None, 'short_raw': 100.0}) == 'AMP'

# Same percentiles as the pilot's measure(); pseudo-event percentile <= single-window one.
x = rng.normal(size=3000)
y = np.zeros(3000, int)
y[1200:1260] = 1
y[2500:2501] = 1
x[1200:1260] += 3
ev = [(1200, 1260), (2500, 2501)]
for m in (8, 40, 121):
    ref = measure(x, y, m, ev, 1000, True)
    out, mp_hit, reason = measure_level(x, y, m, ev, 1000, True)
    assert mp_hit == ref['mp_hit'] and reason == ''
    for e in range(2):
        for v in ('z', 'raw'):
            assert out[e][v] == ref[v][e] and out[e][v + '_max'] == ref[v + '_max'][e]
            assert out[e][v + '_pseudo'] <= out[e][v] + 1e-9
            assert out[e]['K'] == ev[e][1] - max(0, ev[e][0] - m + 1)
out, mp_hit, reason = measure_level(x[:50], y[:50], 121, [(20, 21)], 10, True)
assert reason == 'series_shorter_than_m' and out == [{}] and mp_hit is None
print('check_full OK')
