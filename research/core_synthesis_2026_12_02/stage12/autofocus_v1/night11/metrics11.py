"""NIGHT11: score sealed masks and centers for one file, with no I/O."""
from collections.abc import Mapping

import numpy as np


def _runs(mask):
    bounds = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return bounds[::2], bounds[1::2]


def _matches(first, stop):
    """Each event overlaps boxes [first, stop); take the earliest unused one."""
    next_box = matched = 0
    for begin, end in zip(first, stop):
        candidate = max(next_box, begin)
        if candidate < end:
            matched += 1
            next_box = candidate + 1
    return matched


def evaluate(y, masks, peaks, ref='M2'):
    """Return flat Python int counts per arm, relative to ref in the same file.

    Each True run is a box with one zero-based peak, supplied in box order.
    Coverage and peak_* groups count distinct events; peak_hits counts centers.
    Across files, take the maximum of max_lost_long and sum the other fields.
    """
    y = np.asarray(y)
    if y.ndim != 1 or y.dtype.kind not in 'buif' or not ((y == 0) | (y == 1)).all():
        raise ValueError('expected binary 1-D labels')
    if (not isinstance(masks, Mapping) or not isinstance(peaks, Mapping)
            or masks.keys() != peaks.keys() or ref not in masks):
        raise ValueError('masks and peaks must have matching arms including ref')

    truth = y.astype(bool, copy=False)
    lo, hi = _runs(truth)
    lengths = hi - lo
    groups = dict(single=lengths == 1, short=lengths <= 60, long=lengths >= 61)
    truth_points = int(lengths.sum())
    rows, covered = {}, {}
    for arm, values in masks.items():
        mask = np.asarray(values)
        centers = np.asarray(peaks[arm])
        if mask.shape != truth.shape or mask.dtype != bool:
            raise ValueError(f'expected aligned 1-D bool mask for {arm}')
        left, right = _runs(mask)
        if (centers.shape != left.shape or centers.dtype.kind not in 'iu'
                or np.any(centers < left) or np.any(centers >= right)):
            raise ValueError(f'expected one integer peak inside each box in order for {arm}')

        first = right.searchsorted(lo, side='right')
        stop = left.searchsorted(hi)
        hits = covered[arm] = stop > first
        matched = _matches(first, stop)
        hit_boxes = int((lo.searchsorted(right) > hi.searchsorted(left, side='right')).sum())
        points = int((right - left).sum())
        tp_points = int(np.count_nonzero(mask & truth))
        peak_hits = int(np.count_nonzero(truth[centers]))
        exact = centers.searchsorted(hi) > centers.searchsorted(lo)
        boxes = len(left)
        row = dict(boxes=boxes, hit_boxes=hit_boxes, empty=boxes - hit_boxes,
                   points=points, normal=points - tp_points, tp_points=tp_points,
                   truth_points=truth_points, tp11=matched, fp11=boxes - matched,
                   fn11=len(lo) - matched, edges=int((stop - first).sum()),
                   missed=int((~hits).sum()), peak_hits=peak_hits, peak_normal=boxes - peak_hits)
        for name, group in groups.items():
            row[name] = int((hits & group).sum())
            row['truth_' + name] = int(group.sum())
            row['peak_' + name] = int((exact & group).sum())
        rows[arm] = row

    old = covered[ref]
    ref_mask = np.asarray(masks[ref])
    for arm, row in rows.items():
        gained = covered[arm] & ~old
        lost = old & ~covered[arm]
        for name, group in groups.items():
            row['gain_' + name] = int((gained & group).sum())
            row['lost_' + name] = int((lost & group).sum())
        dropped = lost & groups['long']
        sizes = lengths[dropped]
        row['lost_long_points'] = int(sizes.sum())
        row['max_lost_long'] = int(sizes.max(initial=0))
        row['lost_files_long'] = int(sizes.size > 0)
        row['lost_long_covered'] = sum(int(ref_mask[a:b].sum())
                                       for a, b in zip(lo[dropped], hi[dropped]))
    return rows
