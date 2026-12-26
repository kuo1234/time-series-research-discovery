"""Exact fixed-acceptance comparison over equally weighted local subsets."""

from collections import Counter
from math import prod


_FIELDS = ('hit_s', 'hit_i', 'hit_l', 'lost_s', 'lost_l', 'normal', 'normal_up')


def _outcome(row):
    if not isinstance(row, dict) or any(type(row.get(k)) is not int for k in _FIELDS):
        raise ValueError('each outcome must contain the seven integer metrics')
    return tuple(row[k] for k in _FIELDS)


def compare(support, observed):
    """Count file-level combinations, retaining duplicate outcomes as distinct choices."""
    if len(support) != len(observed) or any(not group for group in support):
        raise ValueError('expected one nonempty support per observed file')

    n = prod(map(len, support))
    sums = dict.fromkeys(_FIELDS, 0)
    target = [0, 0, 0]
    histogram = Counter({0: 1})
    safe = Counter({(0, 0, 0): 1})
    for index, (group, actual) in enumerate(zip(support, observed)):
        rows = Counter(map(_outcome, group))
        obs = _outcome(actual)
        if obs not in rows:
            raise ValueError(f'observed outcome outside support at file {index}')
        for j in range(3):
            target[j] += obs[j]

        # Each local choice appears once for every combination of the other files.
        repeats = n // len(group)
        local_short = Counter()
        local_safe = Counter()
        for row, count in rows.items():
            for key, value in zip(_FIELDS, row):
                sums[key] += repeats * count * value
            s, i, l, lost_s, lost_l, _, normal_up = row
            local_short[s] += count
            if lost_s == lost_l == normal_up == 0:
                local_safe[s, i, l] += count

        # Keep the unconditional marginal separate from the safe joint distribution.
        next_hist = Counter()
        for total, ways in histogram.items():
            for s, count in local_short.items():
                next_hist[total + s] += ways * count
        histogram = next_hist

        next_safe = Counter()
        for (a, b, c), ways in safe.items():
            for (s, i, l), count in local_safe.items():
                next_safe[a + s, b + i, c + l] += ways * count
        safe = next_safe

    return {
        'n': n,
        'safe': sum(safe.values()),
        'as_good': sum(ways for (s, i, l), ways in safe.items()
                       if s >= target[0] and i >= target[1] and l >= target[2]),
        'mean': {key: total / n for key, total in sums.items()},
        'histogram': {str(s): histogram[s] for s in sorted(histogram)},
    }
