"""BDT01 blind selector. No I/O, global RNG, tuning or cross-file state.

select(data, ordinal) returns rows in (box_index, j) order. Only cost varies
between identical calls. info is a private trace, not a public export.
ranking includes D; top and top_t exclude D and {B,D}, respectively. Scores
and z rows are in increasing W order, z columns in HALF_GROUPS order.
"""

from collections import Counter, defaultdict
from contextlib import contextmanager
from operator import index
from time import perf_counter, process_time
from typing import NamedTuple

import numpy as np


EPS = 1e-12
HALF_GROUPS = ('ref4_even', 'ref4_odd', 'ref12_even', 'ref12_odd')
LAYERS = {'L4': 'ref4', 'L12': 'ref12', 'CONV': 'refconv', 'NEG': 'neg'}
RANDOM_ARMS = ('R-MOVE', 'R-POS', 'R-ALT')
REPS = 100


class Slot(NamedTuple):
    box: int
    j: int
    b: int
    d: int
    idx: int
    col: int
    lo: int
    hi: int

    @property
    def w(self):
        return range(self.lo, self.hi)

    @property
    def alt(self):
        return [x for x in self.w if x != self.d]

    @property
    def third(self):
        return [x for x in self.w if x not in (self.b, self.d)]


def _inputs(data):
    if set(data) != {'s60', 'dual', 'slots', *LAYERS.values()}:
        raise ValueError('unexpected or missing blind input field')
    starts, dual, rows = data['s60'], data['dual'], data['slots']
    if starts.ndim != 1 or starts.dtype.kind not in 'iu' or np.any(starts < 0):
        raise ValueError('invalid s60')
    n = len(starts)
    if dual.shape not in ((n, 60), (n, 15, 4)) or dual.dtype.kind not in 'fiu':
        raise ValueError('invalid dual')
    for name in LAYERS.values():
        a = data[name]
        if a.shape != (n, 15, 8) or a.dtype.kind not in 'iu':
            raise ValueError('invalid reference structure: ' + name)
    if rows.ndim != 2 or rows.shape[1] != 8 or rows.dtype != np.int64:
        raise ValueError('invalid slots structure')
    slots = sorted(Slot(*row) for row in rows.tolist())
    counts = Counter()
    for s in slots:
        if s.box < 0 or s.j != counts[s.box] or s.j >= 4:
            raise ValueError('missing, duplicate or excess slot')
        counts[s.box] += 1
        if not (0 <= s.idx < n and 0 <= s.col < 15):
            raise ValueError('invalid query index')
        c = int(starts[s.idx]) + 4 * s.col
        if (s.b not in s.w or s.d not in s.w or
                s.lo < max(c, s.b - 2) or s.hi > min(c + 4, s.b + 3) or
                (s.j == 0 and s.hi != s.lo + 1)):
            raise ValueError('illegal slot geometry')
    by_time = sorted(slots, key=lambda s: s.b)
    if any(a.hi > b.lo for a, b in zip(by_time, by_time[1:])):
        raise ValueError('intersecting slot domains')
    return slots, starts, dual.reshape(n, 15, 4)


def _replay_d(s, c, v):
    # Compare native cache values, not float64 P scores. B wins flat ties.
    if len(s.w) == 1 or not np.isfinite(v).all():
        return s.b
    peak = max(v[x - c] for x in s.w)
    return min((x for x in s.w if v[x - c] == peak), key=lambda x: (abs(x - s.b), x))


def _check_refs(ids, starts, i):
    if any(r < -1 or r >= len(starts) for r in ids):
        raise ValueError('reference index out of range')
    if -1 in ids:
        return 'MISSING'
    if len(set(ids)) != 8:
        return 'DUPLICATE'
    if i in ids:
        return 'SELF'
    if any(abs(int(starts[r]) - int(starts[i])) < 60 for r in ids):
        return 'OVERLAP'
    return None


def _halves(query, refs, phases, shape=False):
    """Return candidate-by-half signed residuals, or a precise failure code."""
    v = np.maximum(np.asarray(query, dtype=np.float64), 0.)
    r = np.maximum(np.asarray(refs, dtype=np.float64), 0.)
    if not np.isfinite(query).all():
        return None, 'QUERY_NONFINITE'
    if not np.isfinite(refs).all():
        return None, 'REF_NONFINITE'
    total = v.sum()
    sums = r.sum(axis=1, keepdims=True)
    if total <= EPS:
        return None, 'QUERY_ZERO'
    if np.any(sums <= EPS):
        return None, 'REF_ZERO'
    if not np.isfinite(total) or not np.isfinite(sums).all():
        return None, 'SUM_NONFINITE'
    q = v[phases] / (total + EPS)
    if shape:
        # Sum the other three directly; total minus peak can lose small loads.
        others = np.array([[j for j in range(4) if j != k] for k in phases])
        rest = v[others].sum(axis=-1)
        ref_rest = r[:, others].sum(axis=-1)
        if np.any(rest <= EPS):
            return None, 'QUERY_REST_ZERO'
        if np.any(ref_rest <= EPS):
            return None, 'REF_REST_ZERO'
        expected = (rest / (ref_rest + EPS)) * r[:, phases] / (total + EPS)
    else:
        expected = r[:, phases] / (sums + EPS)
    groups = np.stack((expected[::2], expected[1::2]))
    med = np.median(groups, axis=1)
    mad = np.median(np.abs(groups - med[:, None, :]), axis=1)
    z = (q - med) / np.maximum(1.4826 * mad, .025)
    if not np.isfinite(z).all():
        return None, 'SCORE_NONFINITE'
    return z.T, None


def _scores(z):
    signs = np.all(z > 0, axis=1).astype(int) - np.all(z < 0, axis=1).astype(int)
    return np.where(signs != 0, np.min(np.abs(z), axis=1), 0.).tolist(), signs.tolist()


def _rank(s, e):
    return sorted(s.w, key=lambda x: (-e[x - s.lo], x != s.b, abs(x - s.d), abs(x - s.b), x))


def _choose(s, e, v_d, ranking, eligible, theta=2.5, margin=1., protect=1.5):
    """Keep challenger and runner even if the veto fires before thresholds."""
    top = next((x for x in ranking if x in eligible), None)
    if top is None:
        return s.d, 'NO_ELIGIBLE', None, None, None
    runner = next(x for x in ranking if x != top and (x == s.d or x in eligible))
    score = e[top - s.lo]
    gap = score - e[runner - s.lo]
    if v_d >= protect:
        reason = 'D_SUPPORTED'
    elif score < theta:
        reason = 'WEAK'
    elif gap < margin:
        reason = 'AMBIGUOUS'
    else:
        return top, 'BACK_B' if top == s.b else 'OTHER', top, runner, gap
    return s.d, reason, top, runner, gap


def _trace(s):
    return dict(box=s.box, j=s.j, valid=False, reason='PRIMARY' if not s.j else 'SINGLE',
                invalid=[], overlap=None, ranking=[], top=None, top_t=None, runner=None,
                top_e=None, runner_e=None, margin=None, v_d=None, e=[], z=[], signs=[],
                action='KEEP_D', offset=None, layer_invalid={}, shape_invalid=[], arm_reason={})


def _one_per_box(slots, p, info):
    winners = {}
    for i, (s, x, row) in enumerate(zip(slots, p, info)):
        if x != s.d:
            key = (-row['margin'], -row['top_e'], abs(x - s.d), s.j)
            if s.box not in winners or key < winners[s.box][0]:
                winners[s.box] = (key, i)
    out = [s.d for s in slots]
    for _, i in winners.values():
        out[i] = p[i]
    return out


def _action(s, x):
    return 'KEEP_D' if x == s.d else 'BACK_B' if x == s.b else 'OTHER'


def _strata(slots, info):
    groups = defaultdict(list)
    for i, (s, row) in enumerate(zip(slots, info)):
        if row['valid']:
            groups[s.b != s.d, len(s.third)].append(i)
    return [groups[k] for k in sorted(groups)]


def _randomize(slots, info, p, groups, arm_id, rep, ordinal):
    rng = np.random.Generator(np.random.PCG64([4218402, arm_id, rep, ordinal]))
    out = p.copy()
    locked = multi_t = 0
    for group in groups:
        actions = [info[i]['action'] for i in group]
        if arm_id == 1:
            locked += int(len(set(actions)) == 1)
            rng.shuffle(actions)
        else:
            locked += int(not any(p[i] != slots[i].d and
                                  (len(slots[i].alt) > 1 if arm_id == 3 else
                                   info[i]['action'] == 'OTHER' and len(slots[i].third) > 1)
                                  for i in group))
        for i, action in zip(group, actions):
            s = slots[i]
            if info[i]['action'] == 'OTHER' and len(s.third) >= 2:
                multi_t += 1
            if arm_id == 1:
                out[i] = s.d if action == 'KEEP_D' else s.b if action == 'BACK_B' else info[i]['top_t']
            elif arm_id == 2 and action == 'OTHER':
                out[i] = int(rng.choice(s.third))
            elif arm_id == 3 and action != 'KEEP_D':
                out[i] = int(rng.choice(s.alt))
    counts = Counter(_action(s, x) for s, x in zip(slots, out))
    if arm_id in (1, 2) and counts != Counter(row['action'] for row in info):
        raise AssertionError('random action counts changed')
    if arm_id != 1 and any((x == s.d) != (y == s.d) for s, x, y in zip(slots, p, out)):
        raise AssertionError('random move mask changed')
    changed = sum(x != y for x, y in zip(p, out))
    boxes = Counter(s.box for s, x in zip(slots, out) if x != s.d)
    stats = dict(changed=changed, same=not changed, strata=len(groups), unpermutable=locked,
                 multi_t=multi_t, status='NO_CONTRAST' if locked == len(groups) else 'OK',
                 back_b=counts['BACK_B'], other=counts['OTHER'], moved=sum(boxes.values()),
                 distance=sum(abs(x - s.d) for s, x in zip(slots, out)),
                 by_box={str(k): v for k, v in boxes.items()})
    return out, stats


@contextmanager
def _timer(cost, arm):
    start, cpu = perf_counter(), process_time()
    yield
    cost[arm] = dict(wall=perf_counter() - start, cpu=process_time() - cpu)


def select(data, ordinal):
    """Select all arms for one blind file. Costs are incremental seconds.

    inclusive_wall / inclusive_cpu add measured prerequisite stages, not I/O,
    input validation or the common output audit. Shared stages count only once
    in wall / cpu. Do not sum inclusive costs across arms.

    P reuses L4/L12 half-group computations. B2/T2 and threshold/sign arms
    reuse P's pre-veto scores. P-B/P-T/P1 and random arms reuse P decisions.
    Invalid cache structures and impossible geometry fail closed. A missing
    neighbour (-1), duplicate, self or temporal overlap voids that layer only.
    """
    ordinal = index(ordinal)
    if ordinal < 0:
        raise ValueError('negative ordinal')
    slots, starts, dual = _inputs(data)
    points, cost, random = {}, {}, {}
    with _timer(cost, 'ZB'):
        points['ZB'] = [s.b for s in slots]
    with _timer(cost, 'ZD'):
        origins = [int(starts[s.idx]) + 4 * s.col for s in slots]
        points['ZD'] = [_replay_d(s, c, dual[s.idx, s.col]) for s, c in zip(slots, origins)]
        if points['ZD'] != [s.d for s in slots]:
            raise ValueError('D replay mismatch')
    d = points['ZD']
    info = [_trace(s) for s in slots]
    movable = [i for i, s in enumerate(slots) if len(s.w) > 1]
    halves = {}
    shared = {}
    for arm, name in LAYERS.items():
        with _timer(cost, arm):
            out = d.copy()
            score_inputs = []
            for i in movable:
                s, row = slots[i], info[i]
                ids = data[name][s.idx, s.col].tolist()
                error = _check_refs(ids, starts, s.idx)
                if not error:
                    phases = [x - origins[i] for x in s.w]
                    z, error = _halves(dual[s.idx, s.col], dual[ids, s.col], phases)
                if error:
                    row['layer_invalid'][name] = error
                    row['arm_reason'][arm] = 'INVALID_EVIDENCE'
                    continue
                if arm in ('L4', 'L12'):
                    halves[i, arm] = z
                score_inputs.append((i, z))
        shared[arm] = cost[arm]
        with _timer(cost, arm):
            for i, z in score_inputs:
                s, row = slots[i], info[i]
                e, _ = _scores(z)
                v = float(np.max(np.abs(z[s.d - s.lo])))
                out[i], row['arm_reason'][arm], *_ = _choose(s, e, v, _rank(s, e), s.alt)
            points[arm] = out
        for metric in ('wall', 'cpu'):
            cost[arm][metric] += shared[arm][metric]

    with _timer(cost, 'P'):
        p = d.copy()
        for i in movable:
            s, row = slots[i], info[i]
            a, b = (data[name][s.idx, s.col].tolist() for name in ('ref4', 'ref12'))
            row['overlap'] = len((set(a) & set(b)) - {-1})
            row['invalid'] = [name + ':' + row['layer_invalid'][name]
                              for name in ('ref4', 'ref12') if name in row['layer_invalid']]
            if row['invalid']:
                row['reason'] = 'INVALID_EVIDENCE'
                continue
            z = np.concatenate((halves[i, 'L4'], halves[i, 'L12']), axis=1)
            e, signs = _scores(z)
            v = float(np.max(np.abs(z[s.d - s.lo])))
            ranking = _rank(s, e)
            p[i], reason, top, runner, gap = _choose(s, e, v, ranking, s.alt)
            row.update(valid=True, z=z.tolist(), e=e, signs=signs, ranking=ranking,
                       top=top, top_t=next((x for x in ranking if x in s.third), None),
                       runner=runner, top_e=e[top - s.lo], runner_e=e[runner - s.lo],
                       v_d=v, margin=gap, reason=reason, action=_action(s, p[i]),
                       offset=p[i] - s.b if reason == 'OTHER' else None)
        points['P'] = p

    settings = {'B2': (), 'T2': (), 'POS': (), 'NEG_INK': (), 'NO_VETO': (2.5, 1., np.inf),
                'STRICT': (3.5, 1.5, 1.), 'LOOSE': (1.5, .5, 2.5)}
    for arm, params in settings.items():
        with _timer(cost, arm):
            out = d.copy()
            for i in movable:
                s, row = slots[i], info[i]
                if not row['valid']:
                    row['arm_reason'][arm] = 'INVALID_EVIDENCE'
                    continue
                eligible = s.alt
                if arm == 'B2':
                    eligible = [s.b] if s.b != s.d else []
                elif arm == 'T2':
                    eligible = s.third
                elif arm in ('POS', 'NEG_INK'):
                    sign = 1 if arm == 'POS' else -1
                    eligible = [x for x in eligible if row['signs'][x - s.lo] == sign]
                out[i], row['arm_reason'][arm], *_ = _choose(
                    s, row['e'], row['v_d'], row['ranking'], eligible, *params)
            points[arm] = out

    with _timer(cost, 'SHAPE'):
        out = d.copy()
        for i in movable:
            s, row = slots[i], info[i]
            errors = row['invalid'].copy()
            if not errors:
                parts = []
                for name in ('ref4', 'ref12'):
                    ids = data[name][s.idx, s.col]
                    phases = [x - origins[i] for x in s.w]
                    part, error = _halves(dual[s.idx, s.col], dual[ids, s.col], phases, shape=True)
                    if error:
                        errors.append(name + ':' + error)
                    else:
                        parts.append(part)
            if errors:
                row['shape_invalid'] = errors
                row['arm_reason']['SHAPE'] = 'INVALID_EVIDENCE'
                continue
            z = np.concatenate(parts, axis=1)
            e, _ = _scores(z)
            v = float(np.max(np.abs(z[s.d - s.lo])))
            out[i], row['arm_reason']['SHAPE'], *_ = _choose(s, e, v, _rank(s, e), s.alt)
        points['SHAPE'] = out
    for arm, removed in (('P-B', 'BACK_B'), ('P-T', 'OTHER')):
        with _timer(cost, arm):
            points[arm] = [s.d if row['action'] == removed else x
                           for s, row, x in zip(slots, info, p)]
    with _timer(cost, 'P1'):
        points['P1'] = _one_per_box(slots, p, info)

    groups = _strata(slots, info)
    for arm_id, name in enumerate(RANDOM_ARMS, 1):
        for rep in range(REPS):
            arm = f'{name}:{rep}'
            with _timer(cost, arm):
                points[arm], random[arm] = _randomize(slots, info, p, groups, arm_id, rep, ordinal)
    for arm, xs in points.items():
        if len(xs) != len(slots) or any(x not in s.w for x, s in zip(xs, slots)):
            raise AssertionError('illegal output: ' + arm)
    for metric in ('wall', 'cpu'):
        base = shared['L4'][metric] + shared['L12'][metric] + cost['P'][metric]
        for arm, timing in cost.items():
            if arm in LAYERS or arm in ('ZB', 'ZD', 'SHAPE'):
                inclusive = timing[metric]
            elif arm == 'P':
                inclusive = base
            else:
                inclusive = base + timing[metric]
            timing['inclusive_' + metric] = inclusive
    return dict(points=points, info=info, cost=cost, random=random, half_groups=list(HALF_GROUPS))
