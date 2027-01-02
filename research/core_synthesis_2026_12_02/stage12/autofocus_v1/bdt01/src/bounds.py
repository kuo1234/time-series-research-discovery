"""Post-opening only: exact slot bounds, cuts and replay. Standard library only."""
import csv
import json
from bisect import bisect_right
from collections import Counter, defaultdict, deque


CHAIN = ('O0', 'O1', 'O2', 'O3', 'O4', 'P')
STAGES = CHAIN + ('BD_ONLY', 'D_NORMAL_ONLY')
PROTECTIONS = ('D', 'BD', 'BD12')
GROUPS = ('B_only', 'reference12', 'D_short', 'D_long')
UNKNOWN = 'TARGET_ID_UNKNOWN'
NA = 'NA'


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _augment(root, neighbors, matched):
    """One alternating path. Reassignment never unsaturates an old event."""
    queue = deque([root])
    parent = {root: None}
    while queue:
        event = queue.popleft()
        for i in neighbors[event]:
            if i not in matched:
                while True:
                    matched[i] = event
                    if event == root:
                        return
                    event, i = parent[event]
            old = matched[i]
            if old not in parent:
                parent[old] = event, i
                queue.append(old)


def _verify_cut(edges, goal, matched, left, right):
    """Check unit flow and a separating cut in s -> events -> slots -> t."""
    _check(len(set(matched.values())) == len(matched) and
           all(0 <= i < len(edges) and e in goal and e in edges[i]
               for i, e in matched.items()), 'invalid matching')
    _check(left <= goal and right == {i for i, es in enumerate(edges) if left.intersection(es)},
           'cut neighborhood mismatch')
    # No crossing event-slot arc. The remaining cut arcs touch s or t.
    capacity = len(goal - left) + len(right)
    _check(capacity == len(matched), 'flow/cut mismatch')
    return dict(flow=sorted(matched.items()), cut=capacity,
                source_events=sorted(left), source_slots=sorted(right))


def _cut(edges, goal, neighbors, matched):
    # Start at every unsatisfied event. The closure also gives a Hall witness.
    left = goal.difference(matched.values())
    right = set()
    queue = deque(sorted(left))
    while queue:
        for i in neighbors[queue.popleft()]:
            if i in right:
                continue
            right.add(i)
            _check(i in matched, 'augmenting path remains')
            e = matched[i]
            if e not in left:
                left.add(e)
                queue.append(e)
    return _verify_cut(edges, goal, matched, left, right)


def _solve(domains, owner, d, short, must):
    """First certify required rank. Only a full required match can be extended.

    Extra long events are not objectives. The second cut includes exactly the
    required longs and all shorts, so subtract those longs from its capacity.
    """
    edges = []
    neighbors = defaultdict(list)
    for i, domain in enumerate(domains):
        # Retain the original coordinate whenever it witnesses the same edge.
        row = {owner[p]: p for p in sorted(domain, reverse=True) if owner[p] is not None}
        if d[i] in domain and owner[d[i]] is not None:
            row[owner[d[i]]] = d[i]
        for event in row:
            neighbors[event].append(i)
        edges.append(row)
    matched = {}
    for e in sorted(must):
        # In D_NORMAL_ONLY this uses a locked slot for every D event.
        neighbors[e].sort(key=lambda i: owner[d[i]] != e)
        _augment(e, neighbors, matched)
    required = _cut(edges, must, neighbors, matched)
    deficit = len(must) - required['cut']
    isolated = sorted(e for e in must if not neighbors[e])
    conflict = deficit - len(isolated)
    optimum = upper = None
    goal = must
    if not deficit:
        goal = must | short
        for e in sorted(short - must):
            _augment(e, neighbors, matched)
        optimum = _cut(edges, goal, neighbors, matched)
        upper = optimum['cut'] - len(must - short)
    # Even a deficient required match gets a full physical replay, never an
    # optimum claim. P is a singleton domain, so D may not be a legal filler.
    points = [edges[i][matched[i]] if i in matched else
              (d[i] if d[i] in domain else min(domain))
              for i, domain in enumerate(domains)]
    hits = _replay(points, domains, owner)
    _check(hits & goal == set(matched.values()), 'replay disagrees with flow')
    _check(len(must - hits) == deficit and (deficit or len(hits & short) == upper),
           'required rank or short bound mismatch')
    return dict(required=required, optimum=optimum, must=sorted(must),
                deficit=deficit, isolated=isolated, conflict=conflict,
                upper=upper, points=points, hits=sorted(hits),
                moves=sum(x != y for x, y in zip(points, d, strict=True)))


def _replay(points, domains, owner):
    _check(len(points) == len(domains) == len(set(points)), 'missing or duplicate point')
    _check(all(type(p) is int and p in domain for p, domain in zip(points, domains)),
           'point outside slot')
    return {owner[p] for p in points} - {None}


def _geometry(events, slots):
    starts = []
    last = -1
    for a, b in events:
        _check(type(a) is int and type(b) is int and last < a < b, 'non-maximal events')
        starts.append(a)
        last = b
    order = sorted(range(len(slots)), key=lambda i: slots[i][6])
    seen = set()
    owner = {}
    last = cursor = 0
    for i in order:
        box, j, b, d, _, _, lo, hi = slots[i]
        _check(all(type(x) is int for x in (box, j, b, d, lo, hi)) and
               0 <= j < 4 and (box, j) not in seen and last <= lo <= b < hi and
               lo <= d < hi and hi - lo <= 4 and (j or hi == lo + 1) and
               max(b - lo, hi - 1 - b) <= 2, 'invalid or overlapping slot')
        seen.add((box, j))
        last = hi
        for p in range(lo, hi):
            # Check the binary point lookup independently against a sorted sweep.
            k = bisect_right(starts, p) - 1
            owner[p] = k if k >= 0 and p < events[k][1] else None
            while cursor < len(events) and events[cursor][1] <= p:
                cursor += 1
            swept = cursor if cursor < len(events) and events[cursor][0] <= p else None
            _check(owner[p] == swept, 'event lookup disagreement')
    return owner, order


def _layers(record, owner):
    layers = {stage: [] for stage in STAGES}
    points = record['points']
    for slot, info, b, d, p in zip(record['slots'], record['info'], points['ZB'],
                                    points['ZD'], points['P'], strict=True):
        _check([b, d] == list(slot[2:4]), 'baseline replay mismatch')
        w = set(range(slot[6], slot[7]))
        valid, t, top = info['valid'], info['top_t'], info['top']
        _check(type(valid) is bool, 'missing evidence validity')
        third = w - {b, d}
        o1 = w if valid else {d}
        o2 = o1 & {b, d}
        if valid and third:
            _check(type(t) is int and t in third, 'missing or invalid top T')
            o2.add(t)
        o3 = {d}
        if len(o1) > 1:
            _check(type(top) is int and top in o2 - {d}, 'invalid or non-nested challenger')
            o3.add(top)
        _check(p in o3, 'P outside proposed candidates')
        for stage, domain in zip(STAGES, (w, o1, o2, o3, {d, p}, {p}, {b, d},
                                          w if owner[d] is None else {d}), strict=True):
            layers[stage].append(domain)
    return layers


def _diagnose(record, layers, owner, groups):
    """An event disappears only when its LAST slot disappears."""
    rows = {}
    previous = None
    points = record['points']
    for stage, domains in layers.items():
        slots = defaultdict(set)
        for i, domain in enumerate(domains):
            for p in domain:
                if owner[p] is not None:
                    slots[owner[p]].add(i)
        for group, events in groups.items():
            available = events.intersection(slots)
            row = Counter(total=len(events), available=len(available))
            if stage in CHAIN:
                before = events if previous is None else events.intersection(previous)
                _check(available <= before, 'non-nested opportunities')
                lost = before - available
                row['lost_here'] = len(lost)
                for e in lost:
                    indices = previous[e] if previous else set()
                    row['single_slot_lost'] += len(indices) == 1
                    if stage == 'O4':
                        reasons = {record['info'][i]['reason'] for i in indices}
                        reason = next(iter(reasons)) if len(reasons) == 1 else 'MIXED'
                        row[reason if reason in ('D_SUPPORTED', 'WEAK', 'AMBIGUOUS', 'MIXED')
                            else 'UNCLASSIFIED'] += 1
                    if stage == 'P':
                        back = {i for i in indices if points['P'][i] == points['ZB'][i]}
                        row['lost_back' if back == indices else 'lost_other' if not back
                            else 'lost_both'] += 1
            if stage == 'P':
                for e in available:
                    actions = {points['P'][i] == points['ZB'][i] for i in slots[e]
                               if points['P'][i] != points['ZD'][i]}
                    if actions:
                        row['hit_both' if len(actions) == 2 else
                            'hit_back' if True in actions else 'hit_other'] += 1
            rows[stage, group] = row
        previous = slots
    return rows


def _file(record, known):
    events = record['events']
    owner, order = _geometry(events, record['slots'])
    layers = _layers(record, owner)
    short = {i for i, (a, b) in enumerate(events) if b - a <= 60}
    points = record['points']
    d = points['ZD']
    B, D, P = (_replay(points[arm], layers['O0'], owner) for arm in ('ZB', 'ZD', 'P'))
    union = B | D
    groups = dict(B_only=(B - D) & short, D_short=D & short, D_long=D - short)
    protections = dict(D=D, BD=union)
    witness = None
    if known:
        witness = sorted(record['witness'])
        locked = layers['D_NORMAL_ONLY']
        z = _replay(witness, [locked[i] for i in order], owner)
        _check(union <= z and sum(p != d[i] for p, i in zip(witness, order)) == len((z - D) & short),
               'invalid minimum-move witness')
        groups['reference12'] = (z - union) & short
        protections['BD12'] = union | groups['reference12']
    solutions = {}
    for stage, domains in layers.items():
        solutions[stage] = {}
        for mode, must in protections.items():
            result = _solve(domains, owner, d, short, must)
            if stage == 'P':
                _check(result['points'] == list(points['P']) and set(result['hits']) == P,
                       'actual P replay mismatch')
            if stage == 'D_NORMAL_ONLY' and not result['deficit']:
                _check(result['moves'] == result['upper'] - len(D & short), 'not minimum moves')
            if stage == 'BD_ONLY' and not result['deficit']:
                _check(set(result['hits']) <= union, 'B/D-only novel event')
            solutions[stage][mode] = result
    if known:
        _check(solutions['D_NORMAL_ONLY']['D']['upper'] == len(z & short),
               'reference is not optimal')
    diagnostics = _diagnose(record, layers, owner, groups)
    private = dict(reference_points_sorted=witness, short=sorted(short),
                   groups={k: sorted(v) for k, v in groups.items()},
                   layers={k: list(map(sorted, v)) for k, v in layers.items()}, solutions=solutions)
    return private, diagnostics


_CEILING = ('feasible_files infeasible_files required_short required_long required_matched '
            'deficit no_edge conflict conflict_files replay_checked replay_failed cut_checked '
            'cut_failed first_infeasible_files lower upper moves drop_short').split()
_DIAG = ('total available lost_here single_slot_lost D_SUPPORTED WEAK AMBIGUOUS MIXED '
         'UNCLASSIFIED lost_back lost_other lost_both hit_back hit_other hit_both').split()


def _accumulate(counts, private):
    short = set(private['short'])
    for mode in PROTECTIONS:
        previous = None
        for stage, solutions in private['solutions'].items():
            if mode not in solutions:
                continue
            result = solutions[mode]
            row = counts[stage, mode]
            missing = result['deficit']
            req = set(result['must'])
            row.update(feasible_files=int(not missing), infeasible_files=int(bool(missing)),
                       required_short=len(req & short), required_long=len(req - short),
                       required_matched=result['required']['cut'], deficit=missing,
                       no_edge=len(result['isolated']), conflict=result['conflict'],
                       conflict_files=int(result['conflict'] > 0), replay_checked=1,
                       cut_checked=1 + int(not missing))
            if not missing:
                row.update(lower=len(short.intersection(result['hits'])), upper=result['upper'],
                           moves=result['moves'])
            if stage in CHAIN:
                if previous is not None:
                    _check(missing >= previous['deficit'], 'non-monotone deficit')
                    if not missing:
                        drop = previous['upper'] - result['upper']
                        _check(drop >= 0, 'non-monotone upper bound')
                        row['drop_short'] += drop
                if missing and (previous is None or not previous['deficit']):
                    row['first_infeasible_files'] += 1
                previous = result


def _rows(panel, files, counts, diagnostics, known):
    for stage in STAGES:
        for mode in PROTECTIONS:
            unknown = mode == 'BD12' and not known
            row = counts[stage, mode]
            failed = row['infeasible_files'] > 0
            result = dict(panel=panel, arm='P', stage=stage, protection=mode, files=files,
                          complete_files=row['replay_checked'],
                          feasible='UNKNOWN' if unknown else 'NO' if failed else 'YES',
                          reason=UNKNOWN if unknown else 'INFEASIBLE' if failed else 'OK')
            result.update({k: NA if unknown else row[k] for k in _CEILING})
            if failed:
                result.update(lower=NA, upper=NA, moves=NA)
            if failed or stage not in CHAIN[1:]:
                result['drop_short'] = NA
            if stage not in CHAIN:
                result['first_infeasible_files'] = NA
            yield 'ceilings', result
        for group in GROUPS:
            unknown = group == 'reference12' and not known
            row = diagnostics[stage, group]
            result = dict(panel=panel, arm='P', stage=stage, target=group, files=files,
                          reason=UNKNOWN if unknown else 'OK')
            result.update({k: NA if unknown else row[k] for k in _DIAG})
            if stage not in CHAIN:
                result.update(lost_here=NA, single_slot_lost=NA)
            yield 'diagnostics', result


def run(records, out, private):
    """Use the sealed roster order for private replay. Never emit record keys."""
    _check(len(records) == 350 and sum(r['subset'] for r in records) == 279,
           'incomplete roster')
    _check(not private.resolve().is_relative_to(out.resolve()), 'private output inside public tree')
    known = all(r['witness'] is not None for r in records)
    panels = ('U350', 'U279')
    counts = {p: defaultdict(Counter) for p in panels}
    diagnostics = {p: defaultdict(Counter) for p in panels}
    sizes = Counter()
    with (private / 'bounds.jsonl').open('x', encoding='utf-8') as f:
        for record in records:
            proof, diag = _file(record, known)
            f.write(json.dumps(proof, separators=(',', ':')) + '\n')
            for panel in panels if record['subset'] else panels[:1]:
                sizes[panel] += 1
                _accumulate(counts[panel], proof)
                for key, value in diag.items():
                    diagnostics[panel][key].update(value)
    tables = defaultdict(list)
    for panel in panels:
        if known:
            _check(diagnostics[panel]['O0', 'reference12']['total'] == 12,
                   'reference target count mismatch')
        for table, row in _rows(panel, sizes[panel], counts[panel], diagnostics[panel], known):
            tables[table].append(row)
    for table, rows in tables.items():
        with (out / (table + '.csv')).open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
