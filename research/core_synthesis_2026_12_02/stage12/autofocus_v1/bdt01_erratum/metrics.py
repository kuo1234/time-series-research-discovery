"""Post-opening, file-local event replay. No data discovery or prediction code.

Only run() writes files. Public rows have fixed keys/categories; private replay
uses the input file ordinal and zero-based chronological event IDs (-1 normal).
The caller verifies the seals, original E6 identities, alarm boxes and scores.
"""
import csv
import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np


ARMS = ('ZB', 'ZD', 'B2', 'T2', 'P', 'P-B', 'P-T', 'P1', 'L4', 'L12',
        'CONV', 'NEG', 'POS', 'NEG_INK', 'NO_VETO', 'STRICT', 'LOOSE', 'SHAPE')
CONTROLS = ('R-MOVE', 'R-POS', 'R-ALT')
REPS = 100
ALL = ARMS + tuple(f'{a}:{r}' for a in CONTROLS for r in range(REPS))
B, D, P = map(ARMS.index, ('ZB', 'ZD', 'P'))
REASONS = ('PRIMARY', 'SINGLE', 'INVALID_EVIDENCE', 'D_SUPPORTED', 'WEAK',
           'AMBIGUOUS', 'BACK_B', 'OTHER')
BINS = ('1', '2-5', '6-60', '>60')
NA = 'NA'
SEED = 4218402
DRAWS = 10000
# Files, sources, short/long denominators, boxes with slots, K, B hits, D hits,
# B->D short gains/losses, D normal/duplicate. Empty alarms need caller metadata.
EXPECTED = {
    'U350': (350, 23, 13640, 2668, 1902, 5551, 396, 619, 449, 619, 57, 4, 3619, 864),
    'U279': (279, 21, 13582, 2620, 1690, 5116, 367, 572, 419, 572, 56, 4, 3326, 799),
}


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _yes(ok):
    return 'YES' if ok else 'NO'


def _ratio(x, n):
    return x / n if n else NA


def _integers(data, shape):
    a = np.asarray(data)
    if not a.size and 0 in shape and a.shape == (0,):
        return np.empty(shape, dtype=np.int64)
    _check(a.shape == shape and (not a.size or a.dtype.kind in 'iu'), 'integer array shape/type')
    return a.astype(np.int64, copy=False)


def _labels(events, x):
    """Independent point-label and interval replay, batched over all arms.

    Materialize the binary-run labels only at queried integer positions by
    merging two sorted streams. No allocation proportional to series length.
    The other path counts ends at or before each point and checks left inclusion.
    """
    unique, inv = np.unique(x.ravel(), return_inverse=True)
    label = np.full(len(unique), -1, dtype=int)
    j = 0
    for eid, (lo, hi) in enumerate(events):
        while j < len(unique) and unique[j] < lo:
            j += 1
        while j < len(unique) and unique[j] < hi:
            label[j] = eid
            j += 1
    ids = label[inv].reshape(x.shape)
    pos = np.searchsorted(events[:, 1], x, side='right')
    start = np.append(events[:, 0], np.iinfo(np.int64).max)
    other = np.where((pos < len(events)) & (start[pos] <= x), pos, -1)
    _check(np.array_equal(ids, other), 'point and interval replay disagree')
    return ids


def _hits(ids, n, mask=True):
    # -1 indexes the extra column, never the final real event.
    seen = np.zeros((len(ids), n + 1), dtype=bool)
    seen[np.arange(len(ids))[:, None], np.where(mask, ids, -1)] = True
    return seen[:, :n]


def _count(mask):
    return np.count_nonzero(mask, axis=1)


def _random_checks(x, b, d, nt, valid, info, moved, back, other):
    """Verify per-file budgets, including each R-MOVE exchange stratum."""
    rm, rp, ra = [slice(i, i + REPS) for i in range(len(ARMS), len(ALL), REPS)]
    _check(np.all(moved[rp] == moved[P]) and np.all(back[rp] == back[P]), 'R-POS budget')
    _check(np.all(moved[ra] == moved[P]), 'R-ALT budget')
    eligible = valid & ((b != d) | (nt > 0))
    _check(not moved[rm][:, ~eligible].any(), 'R-MOVE ineligible slot')
    groups = defaultdict(list)
    for i in np.flatnonzero(eligible):
        groups[b[i] != d[i], nt[i]].append(i)
    frozen = frozen_pos = frozen_alt = 0
    for idx in groups.values():
        for action in (back, other):
            _check(np.all(_count(action[rm][:, idx]) == action[P, idx].sum()),
                   'R-MOVE stratum action budget')
        frozen += int(all(np.all(a[P, idx] == a[P, idx[0]]) for a in (back, other)))
        frozen_pos += int(not (other[P, idx] & (nt[idx] >= 2)).any())
        frozen_alt += int(not (moved[P, idx] & (nt[idx] + (b[idx] != d[idx]) >= 2)).any())
    for i in np.flatnonzero(other[rm].any(axis=0)):
        _check(np.all(x[rm, i][other[rm, i]] == info[i]['top_t']), 'R-MOVE T rank')
    locked = np.zeros(len(ALL), dtype=int)
    locked[rm], locked[rp], locked[ra] = frozen, frozen_pos, frozen_alt
    # For POS/ALT each moved slot is a draw unit, not a permutation stratum.
    units = np.zeros(len(ALL), dtype=int)
    fixed = units.copy()
    units[rm], fixed[rm] = len(groups), frozen
    units[rp], fixed[rp] = other[P].sum(), (other[P] & (nt == 1)).sum()
    units[ra], fixed[ra] = moved[P].sum(), (moved[P] & (nt + (b != d) == 1)).sum()
    return dict(strata=len(groups), unpermutable=locked, draw_units=units, fixed_units=fixed, changed_vs_P=_count(x != x[P]),
                changed_slots_vs_P=_count(moved != moved[P]))


def _actions(x, slots, info):
    box, j, b, d, _, _, lo, hi = slots.T
    _check(np.all((lo <= x) & (x < hi)) and np.array_equal(x[B], b)
           and np.array_equal(x[D], d), 'illegal point or baseline mismatch')
    ordered = np.argsort(lo)
    _check(np.all(hi[ordered[:-1]] <= lo[ordered[1:]]) and np.all(lo >= 0)
           and np.all((hi - lo <= 4) & (b - lo <= 2) & (hi - b <= 3))
           and np.all(hi[j == 0] - lo[j == 0] == 1), 'slot domain')
    _check(len(set(zip(box, j))) == len(slots) and len(info) == len(slots), 'slot alignment')
    valid = np.array([v['valid'] for v in info], dtype=bool)
    reasons = [v['reason'] for v in info]
    nt = hi - lo - 1 - (b != d)
    moved = x != d
    back = moved & (x == b)
    other = moved & ~back
    _check(not np.any(moved[P] & ~valid), 'invalid P move')
    _check(all(x[P, i] == info[i]['top'] for i in np.flatnonzero(moved[P])), 'P rank mismatch')
    _check(not other[ARMS.index('B2')].any() and not back[ARMS.index('T2')].any(), 'B2/T2 action')
    for arm, remove in [('P-B', back[P]), ('P-T', other[P])]:
        _check(np.array_equal(x[ARMS.index(arm)], np.where(remove, d, x[P])), 'P removal reranked')
    for i, reason in enumerate(reasons):
        _check(reason in REASONS and (reason == 'BACK_B') == back[P, i]
               and (reason == 'OTHER') == other[P, i], 'P reason mismatch')
    stats = _random_checks(x, b, d, nt, valid, info, moved, back, other)
    dist = np.abs(x - d)
    stats.update(slots=len(j), primary=int((j == 0).sum()), movable=int((hi - lo > 1).sum()),
                 valid_movable=int((valid & (hi - lo > 1)).sum()), b_eq_d=int((b == d).sum()),
                 b_ne_d=int((b != d).sum()), KEEP_D=_count(~moved), BACK_B=_count(back),
                 OTHER=_count(other), moved=_count(moved), distance=dist.sum(axis=1),
                 other_multi_T=_count(other & (nt >= 2)))
    for k in range(4):
        stats[f'T{k}'] = int((nt == k).sum())
        if k:
            stats[f'distance_{k}'] = _count(dist == k)
    for k in (-2, -1, 1, 2):
        stats[f'other_offset_{k:+d}'] = _count(other & (x - b == k))
    for reason in REASONS:
        stats['reason_' + reason] = reasons.count(reason)
    boxes, inverse, sizes = np.unique(box, return_inverse=True, return_counts=True)
    _check(np.all(sizes <= 4), 'box budget')
    by_box = np.zeros((len(x), len(boxes)), dtype=int)
    np.add.at(by_box, (np.arange(len(x))[:, None], inverse), moved)
    stats['boxes'] = len(boxes)
    for k in range(5):
        stats[f'boxes_moved_{k}'] = _count(by_box == k)
    return stats, moved, back, other


def _events(stats, events, ids, witness, moved, back, other):
    length = events[:, 1] - events[:, 0]
    short = length <= 60
    hit = _hits(ids, len(events))
    union = hit[B] | hit[D]
    recovered = short & hit[B] & ~hit[D]
    novel = short & ~union
    additions = short & hit & ~hit[D]
    via_b, via_t = (_hits(ids, len(events), mask) for mask in (back, other))
    _check(np.array_equal(additions, (via_b | via_t) & short & ~hit[D]), 'unattributed gain')
    _check(not (via_b & novel).any(), 'B/D-only novel event')
    _check(np.array_equal(hit[B] & ~short, hit[D] & ~short), 'B/D long identities')
    normal = _count(ids < 0)
    duplicate = ids.shape[1] - normal - _count(hit)
    # Independent repeated-point count by adjacent equal positive event IDs.
    sorted_ids = np.sort(ids, axis=1)
    repeats = _count((sorted_ids[:, 1:] >= 0) & (np.diff(sorted_ids, axis=1) == 0))
    _check(np.array_equal(duplicate, repeats), 'per-file slot conservation')
    stats.update(short_total=int(short.sum()), long_total=int((~short).sum()),
                 short_hit=_count(hit & short), long_hit=_count(hit & ~short),
                 normal=normal, duplicate=duplicate, B_only_total=int(recovered.sum()),
                 B_only_single=int((recovered & (length == 1)).sum()),
                 B_only_2_5=int((recovered & (length >= 2) & (length <= 5)).sum()),
                 recovered_B_single=_count(hit & recovered & (length == 1)),
                 recovered_B_2_5=_count(hit & recovered & (length >= 2) & (length <= 5)),
                 recovered_B=_count(hit & recovered), novel=_count(hit & novel),
                 new_vs_D=_count(additions), lost_D_only=_count(~hit & short & hit[D] & ~hit[B]))
    for name, target in [('recovered_B', recovered), ('novel', novel), ('new', short & ~hit[D])]:
        stats[name + '_back_only'] = _count(target & via_b & ~via_t)
        stats[name + '_other_only'] = _count(target & via_t & ~via_b)
        stats[name + '_both'] = _count(target & via_t & via_b)
    targets = np.zeros(len(events), dtype=bool)
    if witness is not None:
        z = _hits(witness[None, :], len(events))[0]
        _check(np.all(z[union]), 'witness protection')
        targets = z & novel
    stats['reference12_total'] = int(targets.sum())
    stats['reference12_found'] = _count(hit & targets)
    for base, before in [('B', hit[B]), ('D', hit[D]), ('UNION', union),
                         ('P', hit[P]), ('L4', hit[ARMS.index('L4')])]:
        for kind, mask in [('short', short), ('long', ~short)]:
            old = mask & before
            stats[f'before_{base}_{kind}'] = int(old.sum())
            stats[f'lost_{base}_{kind}'] = _count(old & ~hit)
            stats[f'new_{base}_{kind}'] = _count(mask & ~before & hit)
    # Event-level loss explanations are not slot counts. Include every D
    # witness slot and distinguish events picked up by another slot.
    old = ids[D] >= 0
    switched = old & moved
    same = ids == ids[D]
    stats.update(old_hit_slots_moved=_count(switched), old_same=_count(switched & same),
                 old_normal=_count(switched & (ids < 0)), old_different=_count(switched & ~same & (ids >= 0)))
    d_ids = np.broadcast_to(ids[D], ids.shape)
    displaced = _hits(d_ids, len(events), switched & ~same)
    stayed = _hits(d_ids, len(events), same)
    from_b = _hits(d_ids, len(events), back)
    from_t = _hits(d_ids, len(events), other)
    single = np.bincount(ids[D, old], minlength=len(events)) == 1
    loss = hit[D] & ~hit
    stats.update(lost_back_only=_count(loss & from_b & ~from_t),
                 lost_other_only=_count(loss & from_t & ~from_b), lost_both=_count(loss & from_b & from_t),
                 lost_single_slot=_count(loss & single), old_retained_elsewhere=_count(displaced & hit),
                 old_replaced=_count(hit[D] & hit & ~stayed))
    for arm in ('P-B', 'P-T', 'B2', 'T2'):
        stats['lost_saved_by_' + arm] = _count(loss & hit[ARMS.index(arm)])
    for label, mask in zip(BINS, (length == 1, (length >= 2) & (length <= 5),
                                  (length >= 6) & short, ~short)):
        stats[label + '_total'] = int(mask.sum())
        stats[label + '_before'] = int((hit[D] & mask).sum())
        stats[label + '_after'] = _count(hit & mask)
        stats[label + '_lost'] = _count(loss & mask)
        stats[label + '_moved'] = _count(switched & np.append(mask, False)[ids[D]])
    pairs = short[:-1] & short[1:] & (events[1:, 0] - events[:-1, 1] < 240)
    left, right = hit[:, :-1][:, pairs], hit[:, 1:][:, pairs]
    both, one = left & right, left ^ right
    stats.update(dense_total=int(pairs.sum()), dense_before=int(both[D].sum()), dense_after=_count(both),
                 dense_lost=_count(both[D] & ~both), dense_lost_one=_count(both[D] & one),
                 dense_recovered_one=_count(one[D] & both), dense_gained=_count(~both[D] & both))
    return targets


def _score(record, ordinal=0, replay=None):
    events = _integers(record['events'], (len(record['events']), 2))
    events = events[events[:, 0].argsort()]
    _check(np.all(events[:, 0] >= 0) and np.all(events[:, 0] < events[:, 1]) and
           np.all(events[:-1, 1] < events[1:, 0]), 'expected maximal binary runs')
    n = len(record['slots'])
    slots = _integers(record['slots'], (n, 8))
    x = _integers([record['points'][a] for a in ALL], (len(ALL), n))
    stats, moved, back, other = _actions(x, slots, record['info'])
    witness = record['witness']
    z = None
    if witness is not None:
        z = np.empty(n, dtype=int)
        z[slots[:, 6].argsort()] = np.sort(_integers(witness, (n,)))
        _check(np.all((slots[:, 6] <= z) & (z < slots[:, 7])), 'witness domain')
    labels = _labels(events, x if z is None else np.vstack((x, z)))
    ids = labels[:len(x)]
    if z is not None:
        _check(not np.any((ids[D] >= 0) & (z != x[D])), 'witness old hit moved')
    targets = _events(stats, events, ids, None if z is None else labels[-1], moved, back, other)
    stats['witness_moves'] = 0 if z is None else int((z != x[D]).sum())
    if replay is not None:
        json.dump(dict(ordinal=ordinal, events=events.tolist(),
                       slot_eids=dict(zip(ALL, ids.tolist())),
                       witness_eids=None if z is None else labels[-1].tolist(),
                       target_eids=None if z is None else np.flatnonzero(targets).tolist()), replay)
        replay.write('\n')
    return stats


def _sources(panel, files, tables):
    """Paired, equal-probability cluster draws; each copy brings all its files."""
    names = sorted({f[0] for f in files})
    index = {name: i for i, name in enumerate(names)}
    src = np.array([index[f[0]] for f in files], dtype=int)
    total = np.array([f[1] for f in files], dtype=int)
    short = np.array([f[2] for f in files], dtype=int)
    n = len(names)
    den = np.zeros(n, dtype=np.int64)
    np.add.at(den, src, total)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.integers(n, size=(DRAWS, n))
    sampled_den = den[draws].sum(axis=1)
    ok = sampled_den != 0
    for baseline in ('ZD', 'B2', 'T2'):
        key = dict(panel=panel, arm='P', baseline=baseline)
        diff = short[:, P] - short[:, ARMS.index(baseline)]
        groups = np.zeros(n, dtype=np.int64)
        np.add.at(groups, src, diff)
        net = int(diff.sum())
        loo = net - groups
        tables['source_summary'].append(dict(key, files=len(files), sources=n, net=net,
            files_up=int((diff > 0).sum()), files_down=int((diff < 0).sum()),
            files_equal=int((diff == 0).sum()), sources_up=int((groups > 0).sum()),
            sources_down=int((groups < 0).sum()), sources_equal=int((groups == 0).sum()),
            loo_min=int(loo.min()), loo_max=int(loo.max()), residual=net - int(groups.sum())))
        pp = 100 * groups[draws[ok]].sum(axis=1) / sampled_den[ok]
        low, high = np.quantile(pp, [.025, .975]) if len(pp) else (NA, NA)
        tables['uncertainty'].append(dict(key, method='paired_source_PCG64', seed=SEED,
            sources=n, draws=DRAWS, zero_denominator=int((~ok).sum()), short_total=int(den.sum()),
            delta_pp=_ratio(100 * net, int(den.sum())), q025_pp=low, q975_pp=high,
            reason='OK' if len(pp) else 'NO_SHORT_EVENTS'))


def _verify(panel, t, files, known):
    actual = (len(files), len({f[0] for f in files}), t['short_total'], t['long_total'],
              t['boxes'], t['slots'], t['short_hit'][B], t['long_hit'][B],
              t['short_hit'][D], t['long_hit'][D], t['new_B_short'][D], t['lost_B_short'][D],
              t['normal'][D], t['duplicate'][D])
    _check(actual == EXPECTED[panel], f'{panel} baseline mismatch: {tuple(map(int, actual))}')
    _check((t['B_only_single'], t['B_only_2_5']) == (1, 3), 'B-only length audit')
    if known:
        _check(t['reference12_total'] == 12 and t['witness_moves'] == 16, 'witness totals')
    protected = (t['lost_UNION_short'] + t['lost_UNION_long']) == 0
    limit = 1084 if panel == 'U350' else 1007
    _check(not np.any(protected & (t['short_hit'] + t['long_hit'] > limit)), 'capacity exceeded')


def _row(totals, i):
    return {k: int(v[i]) if isinstance(v, np.ndarray) else int(v) for k, v in totals.items()}


def _pick(row, names):
    return {k: row[k] for k in names.split()}


ACTUAL = ('short_total long_total short_hit long_hit slots normal duplicate moved '
          'lost_B_short lost_B_long lost_D_short lost_D_long lost_D_only '
          'recovered_B novel new_vs_D new_D_long')
ACTIONS = ('boxes slots primary movable valid_movable b_eq_d b_ne_d T0 T1 T2 T3 KEEP_D BACK_B '
           'OTHER other_multi_T moved distance distance_1 distance_2 distance_3 '
           'other_offset_-2 other_offset_-1 other_offset_+1 other_offset_+2 '
           'boxes_moved_0 boxes_moved_1 boxes_moved_2 boxes_moved_3 boxes_moved_4')
PROTECTION = ('slots normal duplicate moved old_hit_slots_moved old_same old_normal old_different '
              'old_retained_elsewhere old_replaced lost_D_short lost_D_long lost_D_only '
              'lost_UNION_short lost_UNION_long lost_back_only lost_other_only lost_both '
              'lost_single_slot lost_saved_by_P-B lost_saved_by_P-T lost_saved_by_B2 lost_saved_by_T2')
ATTRIBUTION = ('recovered_B_back_only recovered_B_other_only recovered_B_both '
               'novel_back_only novel_other_only novel_both new_back_only new_other_only new_both')


def _grade(row, d, known, panel):
    keep_d = not (row['lost_D_short'] or row['lost_D_long'])
    union = keep_d and not (row['lost_B_short'] or row['lost_B_long']) and row['recovered_B'] == 4
    at_cap = (union and row['novel'] == 12 and row['new_vs_D'] == 16
              and row['short_hit'] == (465 if panel == 'U350' else 435))
    minimum = (at_cap and row['moved'] == 16 and row['old_hit_slots_moved'] == 0
               and d['normal'] - row['normal'] == 16 and row['duplicate'] == d['duplicate'])
    found = row['reference12_found']
    return dict(keep_D=_yes(keep_d), keep_union=_yes(union), capacity=_yes(at_cap),
                same_12=_yes(at_cap and found == 12) if known else 'UNKNOWN',
                minimum_moves=_yes(minimum), change='CHANGED' if row['moved'] else 'NO_CHANGE')


def _comparison(r, base, length):
    before = r[f'before_{base}_{length}']
    lost = r[f'lost_{base}_{length}']
    new = r[f'new_{base}_{length}']
    return dict(before=before, kept=before - lost, lost=lost, new=new,
                after=r[length + '_hit'], net=new - lost)


def _arm_tables(panel, t, files, known, tables, symdiff):
    d = _row(t, D)
    for i, arm in enumerate(ARMS):
        key = dict(panel=panel, arm=arm)
        r = _row(t, i)
        tables['actual'].append(dict(key, files=len(files), **_pick(r, ACTUAL),
            net_vs_D=r['new_vs_D'] - r['lost_D_short'], net_long_vs_D=r['new_D_long'] - r['lost_D_long'],
            short_rate=_ratio(r['short_hit'], r['short_total']), long_rate=_ratio(r['long_hit'], r['long_total'])))
        for length in ('short', 'long'):
            for base in ('B', 'D', 'UNION'):
                tables['retention'].append(dict(key, baseline=base, length_bin=length,
                    total=r[length + '_total'], **_comparison(r, base, length)))
            for base, name in [('D', 'ZD'), ('P', 'P'), ('L4', 'L4')]:
                attrs = (_pick(r, ATTRIBUTION) if length == 'short' else
                         {k: NA for k in ATTRIBUTION.split()})
                tables['ablation'].append(dict(key, baseline=name, length_bin=length,
                    **_comparison(r, base, length), **attrs,
                    attribution_scope='SHORT_VS_D' if length == 'short' else 'NOT_APPLICABLE'))
        found = r['reference12_found']
        tables['targets'].append(dict(key, B_only_total=r['B_only_total'], B_only_found=r['recovered_B'],
            B_only_single=r['B_only_single'], B_only_2_5=r['B_only_2_5'],
            B_only_found_single=r['recovered_B_single'], B_only_found_2_5=r['recovered_B_2_5'],
            novel_total=r['novel'],
            reference12_available=_yes(known), reference12_total=12 if known else NA,
            reference12_found=found if known else NA, reference12_missing=12 - found if known else NA,
            other_novel=r['novel'] - found if known else NA, added_set_symdiff=int(symdiff[i]),
            old_hit_slots_moved=r['old_hit_slots_moved'], reason='OK' if known else 'TARGET_ID_UNKNOWN',
            **_grade(r, d, known, panel)))
        reasons = {'reason_' + k: r['reason_' + k] if arm == 'P' else NA for k in REASONS}
        tables['actions'].append(dict(key, **_pick(r, ACTIONS), **reasons,
            reason_scope='P' if arm == 'P' else 'NOT_APPLICABLE', **_pick(r, ATTRIBUTION),
            back_yield=_ratio(r['recovered_B_back_only'] + r['recovered_B_both'], r['BACK_B']),
            other_yield=_ratio(r['novel_other_only'] + r['novel_both'], r['OTHER']),
            loss_per_move=_ratio(r['lost_D_short'] + r['lost_D_long'], r['moved']),
            ratio_policy='NA_IF_ZERO_DENOMINATOR'))
        tables['protection'].append(dict(key, **_pick(r, PROTECTION), old_long_slots_moved=r['>60_moved']))
        for label in BINS + ('dense',):
            total, before, after, lost = (r[label + '_' + k] for k in ('total', 'before', 'after', 'lost'))
            dense = label == 'dense'
            tables['strata'].append(dict(key, length_bin=label, total=total, before=before,
                kept=before-lost, lost=lost, new=after-before+lost, after=after, rate=_ratio(after, total),
                old_hit_slots_moved=NA if dense else r[label + '_moved'],
                dense_lost_one=r['dense_lost_one'] if dense else NA,
                dense_recovered_one=r['dense_recovered_one'] if dense else NA,
                reason='OK' if total else 'ZERO_DENOMINATOR'))


def _subset(totals, tables, symdiff):
    full, sub = totals['U350'], totals['U279']
    for i, arm in enumerate(ARMS):
        a, b = _row(full, i), _row(sub, i)
        rows = [r for r in tables['targets'] if r['arm'] == arm]
        both = {k: ('UNKNOWN' if any(r[k] == 'UNKNOWN' for r in rows)
                    else _yes(all(r[k] == 'YES' for r in rows)))
                for k in ('keep_D', 'keep_union', 'capacity', 'same_12', 'minimum_moves')}
        _check(both['capacity'] != 'YES' or symdiff[i] == 0, 'subset identity mismatch')
        comp = {f'complement_{k}': a[k] - b[k] for k in
                'short_total long_total short_hit long_hit slots moved recovered_B novel new_vs_D lost_D_short lost_D_long'.split()}
        tables['subset'].append(dict(panel='U350-U279', arm=arm, same_predictions='YES',
            complement_files=EXPECTED['U350'][0] - EXPECTED['U279'][0], **comp,
            added_set_symdiff=int(symdiff[i]), **both,
            reason='TARGET_ID_UNKNOWN' if both['same_12'] == 'UNKNOWN' else 'OK'))


def _random_table(panel, t, rows):
    for i, arm in enumerate(CONTROLS):
        start = len(ARMS) + i * REPS
        sl = slice(start, start + REPS)
        zero = t['lost_D_short'][sl] + t['lost_D_long'][sl] == 0
        union = t['lost_UNION_short'][sl] + t['lost_UNION_long'][sl] == 0
        reached = t['new_vs_D'][sl] >= t['new_vs_D'][P]
        changed = t['changed_vs_P'][sl]
        summary = dict(reps=REPS, identical_reps=int((changed == 0).sum()),
                       zero_loss_reps=int(zero.sum()), union_reps=int(union.sum()),
                       union_ge_P_reps=int((union & reached).sum()),
                       status='CONTRAST' if changed.any() else 'NO_CONTRAST')
        for name in ('short_hit', 'long_hit', 'lost_D_short', 'lost_D_long', 'recovered_B',
                     'novel', 'new_vs_D', 'net_vs_D', 'changed_vs_P', 'distance'):
            v = t[name][sl] if name != 'net_vs_D' else t['new_vs_D'][sl] - t['lost_D_short'][sl]
            for q, val in zip(('q025', 'median', 'q975'), np.quantile(v, [.025, .5, .975])):
                summary[name + '_' + q] = val
        for rep in range(REPS):
            r = _row(t, start + rep)
            rows.append(dict(panel=panel, arm=arm, rep=rep, **_pick(r, ACTUAL),
                net_vs_D=r['new_vs_D'] - r['lost_D_short'],
                **_pick(r, 'lost_UNION_short lost_UNION_long KEEP_D BACK_B OTHER other_multi_T '
                         'distance boxes_moved_0 boxes_moved_1 boxes_moved_2 boxes_moved_3 boxes_moved_4 '
                         'strata unpermutable draw_units fixed_units changed_vs_P changed_slots_vs_P old_hit_slots_moved'),
                matched_moves=_yes(r['moved'] == t['moved'][P]),
                matched_types=_yes(r['BACK_B'] == t['BACK_B'][P] and r['OTHER'] == t['OTHER'][P]),
                zero_loss=_yes(zero[rep]), keep_union=_yes(union[rep]), **summary))


def _tables(records, replay):
    _check(len(records) == EXPECTED['U350'][0], 'incomplete roster')
    _check(all(isinstance(r['subset'], (bool, np.bool_)) and isinstance(r['source'], str)
               and r['source'] for r in records), 'subset/source metadata')
    known = all(r['witness'] is not None for r in records)
    files = {panel: [] for panel in EXPECTED}
    totals = {panel: defaultdict(int) for panel in EXPECTED}
    # File membership is disjoint in event-key space. Added-set symmetric
    # difference is exactly the additions in the omitted files, not net gain.
    symdiff = np.zeros(len(ALL), dtype=int)
    for ordinal, record in enumerate(records):
        s = _score(record, ordinal, replay)
        if not record['subset']:
            symdiff += s['new_vs_D']
        for panel in (('U350', 'U279') if record['subset'] else ('U350',)):
            files[panel].append((record['source'], s['short_total'], s['short_hit'][:len(ARMS)]))
            for k, v in s.items():
                totals[panel][k] += v
    for panel in EXPECTED:
        _verify(panel, totals[panel], files[panel], known)
    for k, v in totals['U279'].items():
        _check(np.all(v <= totals['U350'][k]), 'non-additive subset')
    _check(np.array_equal(symdiff, totals['U350']['new_vs_D'] - totals['U279']['new_vs_D']),
           'complement disagreement')
    tables = defaultdict(list)
    for panel, t in totals.items():
        _arm_tables(panel, t, files[panel], known, tables, symdiff)
        _sources(panel, files[panel], tables)
        _random_table(panel, t, tables['random_controls'])
    _subset(totals, tables, symdiff)
    return tables


def run(records, out, private=None):
    """Write eleven aggregate CSVs in out; optionally private/event_replay.jsonl.

    Both directories must already exist. Raises ValueError on an audit failure
    (no public tables written). Returns a mapping of table names to row counts.
    """
    out = Path(out).resolve()
    if private is not None:
        private = Path(private).resolve()
        _check(out != private and out not in private.parents, 'private replay under public output')
    with (nullcontext() if private is None else (private / 'event_replay.jsonl').open('x', encoding='utf-8')) as stream:
        tables = _tables(records, stream)
    for name, rows in tables.items():
        with (out / (name + '.csv')).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    return {k: len(rows) for k, rows in tables.items()}
