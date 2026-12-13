"""Prefix diagnostics. Each observation is a distinct ordered column ID."""

import itertools
from bisect import bisect_left, bisect_right


def edge_rows(windows, times, compatible=None):
    rows = []
    for i, (lo, hi) in enumerate(windows):
        ids = range(bisect_left(times, lo), bisect_right(times, hi))
        rows.append([j for j in ids if compatible is None or compatible(i, j)])
    return rows


def prefixes(rows):
    """Number served by matching, EDF with earliest free reply, and ordered alignment.
    The caller sorts requests by deadline. Do not commit partial matching decisions
    before a deadline. Augmenting paths can reassign earlier compatible responses.
    """
    owner, used, ordered = {}, set(), []

    def augment(i, seen):
        for j in rows[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i, row in enumerate(rows):
        augment(i, set())
        for j in row:
            if j not in used:
                used.add(j)
                break
        # Longest common subsequence under the same feasible-edge mask.
        # Descending order prevents counting one request twice. Deletions
        # of requests have unit cost and skipped observations cost zero.
        for j in reversed(row):
            k = bisect_left(ordered, j)
            if k == len(ordered):
                ordered.append(j)
            else:
                ordered[k] = j
        yield len(owner), len(used), len(ordered)


def audit(windows, times, rows):
    """All inputs sorted. Return first failures and disjoint summaries.
    'strict' requires every row due so far to have at least one option.
    'extra' counts missing even after stripping individually empty rows.
    """
    assert len(rows) == len(windows)
    assert all(a[1] <= b[1] for a, b in itertools.pairwise(windows))
    first, empty, overlap, holes, shared = {}, 0, 0, 0, 0
    last, seen = -1, set()
    for i, (match, edf, ordered) in enumerate(prefixes(rows)):
        lo, hi = windows[i]
        row = rows[i]
        empty += int(not row)
        overlap += int(lo <= last)
        last = hi
        holes += int(bool(row) and row[-1] - row[0] + 1 > len(row))
        shared += int(any(j in seen for j in row))
        seen.update(row)
        due = i + 1
        # Tuple predicates are evaluated before first is updated. Include this deadline.
        count_now = bisect_right(times, hi) < due
        for name, cond in (
            ("timeout", not row),
            ("count", count_now),
            ("match", match < due),
            ("edf", edf < due),
            ("edit", ordered < due),
            ("extra", match < due - empty),
            ("strict", not empty and match < due),
            ("hidden", not empty and match < due and not count_now and "count" not in first),
            ("greedy_gap", edf < match),
            ("order_gap", ordered < match),
        ):
            if cond:
                first.setdefault(name, hi)
    return {
        "n": len(rows),
        "overlap": overlap,
        "shared": shared,
        "holes": holes,
        "empty": empty,
        "deficit": (len(rows) - match if rows else 0),
        "first": first,
    }
