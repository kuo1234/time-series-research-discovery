"""Post-opening bounds for a deletion-only veto. Never used to select a gate."""

_FIELDS = ('sent', 'short', 'single', 'long', 'normal', 'empty', 'normal5')


def _counts(row):
    if not isinstance(row, dict):
        raise ValueError('expected a subset score dictionary')
    counts = {key: row.get(key) for key in _FIELDS}
    if any(type(v) is not int or v < 0 for v in counts.values()):
        raise ValueError('all seven counts must be nonnegative integers')
    return counts


def _max_short(pools, cap):
    # Exact sent count -> best short count for the files processed so far.
    best = {0: 0}
    for rows in pools:
        following = {}
        for used, hits in best.items():
            for row in rows:
                cost = used + row['sent']
                if cost <= cap:
                    following[cost] = max(following.get(cost, -1), hits + row['short'])
        best = following
    return max(best.values(), default=None)


def audit(options: list[list[dict]], active: list[dict]) -> dict:
    """Return group bounds from all scored subsets and the observed gate rows."""
    if (not isinstance(options, list) or not isinstance(active, list)
            or len(options) != len(active) or len(options) > 16):
        raise ValueError('expected aligned lists of at most 16 files')

    pools, keep_long = [], []
    minima = dict(normal=0, sent=0, normal5=0)
    cap = per_file = 0
    for choices, observed in zip(options, active):
        if not isinstance(choices, list) or not 1 <= len(choices) <= 4:
            raise ValueError('expected one to four subset scores per file')
        rows = [_counts(row) for row in choices]
        sizes = sorted(row['sent'] for row in rows)
        if sizes not in ([0], [0, 1], [0, 1, 1, 2]):
            raise ValueError('expected every subset of zero, one or two windows')
        full = max(rows, key=lambda row: row['sent'])
        for row in rows:
            if row['sent'] == 0 and any(row.values()):
                raise ValueError('empty subset must score zero')
            if any(row[k] > full[k] for k in _FIELDS):
                raise ValueError('subset counts cannot exceed the original counts')
        actual = _counts(observed)
        if actual not in rows:
            raise ValueError('gate score must be one of this file’s subset scores')

        pools.append(rows)
        long_ok = [row for row in rows if row['long'] == full['long']]
        keep_long.append(long_ok)
        all_ok = [row for row in long_ok if row['short'] == full['short']]
        for key in minima:
            minima[key] += min(row[key] for row in all_ok)
        cap += actual['sent']
        per_file += max(row['short'] for row in rows if row['sent'] == actual['sent'])

    constrained = _max_short(keep_long, cap)
    return {
        'min_normal_keep_all': minima['normal'],
        'min_sent_keep_all': minima['sent'],
        'min_normal5_keep_all': minima['normal5'],
        'sent_cap': cap,
        'max_short_total': _max_short(pools, cap),
        'max_short_total_keep_long': constrained,
        'keep_long_feasible': constrained is not None,
        'max_short_per_file': per_file,
    }
