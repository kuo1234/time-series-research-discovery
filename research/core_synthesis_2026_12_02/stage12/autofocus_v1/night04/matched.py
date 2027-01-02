"""Exact uniform baseline conditional on each file's sent quota."""

from collections import Counter
from itertools import product

_HIGHER = ('short', 'single', 'long')
_LOWER = ('normal', 'normal5')
_CORE = _HIGHER + _LOWER
_FIELDS = ('sent', 'short', 'single', 'long', 'normal', 'empty', 'normal5')


def _counts(row):
    values = {key: row.get(key) for key in _FIELDS}
    if any(type(value) is not int or value < 0 for value in values.values()):
        raise ValueError('all seven counts must be nonnegative integers')
    return values


def summarize(pairs: list[tuple[list[dict], dict]]) -> dict:
    """Enumerate equally likely subset assignments, retaining multiplicities."""
    if len(pairs) > 10:
        raise ValueError('at most ten files per group')

    pools = []
    target = Counter()
    informative = 0
    for choices, observed in pairs:
        if len(choices) not in (1, 2):
            raise ValueError('expected one or two choices per file')
        rows = [_counts(choice) for choice in choices]
        actual = _counts(observed)
        if actual not in rows or any(row['sent'] != actual['sent'] for row in rows):
            raise ValueError('observed must be among choices with the same sent quota')
        target.update(actual)
        if any(rows[0][key] != rows[-1][key] for key in _CORE):
            informative += 1
        pools.append(rows)

    # Aggregate only after drawing one subset per file, never deduplicate choices.
    frequencies = Counter(
        tuple(sum(row[key] for row in assignment) for key in _FIELDS)
        for assignment in product(*pools)
    )
    n = sum(frequencies.values())
    sums = Counter()
    as_good = 0
    distribution = []
    for values, count in sorted(frequencies.items()):
        totals = dict(zip(_FIELDS, values))
        distribution.append({**totals, 'count': count})
        for key, value in totals.items():
            sums[key] += value * count
        if (all(totals[k] >= target[k] for k in _HIGHER)
                and all(totals[k] <= target[k] for k in _LOWER)):
            as_good += count

    return {
        'n': n,
        'mean': {key: sums[key] / n for key in _FIELDS},
        'as_good': as_good,
        'informative_files': informative,
        'distribution': distribution,
    }
