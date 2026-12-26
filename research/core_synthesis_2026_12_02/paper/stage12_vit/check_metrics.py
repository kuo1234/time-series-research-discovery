"""Check manuscript definitions on constructed examples, never on private time series.

Requires Python 3.10+. The optional --upstream points to the pinned TSB_AD import root
in an already trusted scoring environment. This is not a replacement for get_metrics.
"""
import argparse
import csv
import hashlib
import itertools
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Expected AP and five RangeAUC_volume_opt values from the pinned TSB-AD runtime.
CASES = [
    ('001001100000', '012349865751', 7/9, (5/9, 5/9, .6800136112310262, .7153926139944181, .7772995316975809)),
    ('1000110001', '7277016134', 11/30, (11/30, 11/30, .6028183171260317, .6622253783594728, .7466690337696046)),
    ('01000010', '11111111', .25, (.25, .25, .5243182156491986, .5854089735093869, .6789749194412794)),
    ('1110110111', '0192345678', .9085317460317461, (.8807539682539681, .8807539682539683, .9523015873015874, .9602513227513226, .9701884920634921)),
]


def intervals(y):
    start = None
    for t, val in enumerate([*y, 0]):
        if val and start is None:
            start = t
        if not val and start is not None:
            yield set(range(start, t))
            start = None


def normalize(d):
    low = min(d)
    span = max(d) - low
    return [(s - low) / span if span else 0.0 for s in d]


def ap(y, z):
    if len(set(y)) < 2:
        return None
    a = {t for t, v in enumerate(y) if v}
    seen = set()
    area = 0
    for value in sorted(set(z), reverse=True):
        group = {t for t in range(len(y)) if z[t] == value}
        seen |= group
        area += len(a & group) / len(a) * len(seen & a) / len(seen)
    return area


def vus(y, z, w, steps):
    """Direct finite-set implementation of (5.2)–(5.5) for tiny examples."""
    if len(set(y)) < 2:
        return None
    events = list(intervals(y))
    pos = set.union(*events)
    n = len(y)
    thresholds = [sorted(z, reverse=True)[int(j * ((n - 1)/(steps - 1)))] for j in range(steps)]
    total = 0
    for h in range(w+1):
        groups, weight = [], [float(a) for a in y]
        for event in events:
            expanded = set(event)
            for t in set(range(n)) - event:
                r = min(abs(t - p) for p in event)
                if r <= h//2:
                    weight[t] = min(1, weight[t] + math.sqrt(1-r/h))
                    expanded.add(t)
            if groups and groups[-1] & expanded:
                groups[-1] |= expanded
            else:
                groups.append(expanded)
        last = 0
        for threshold in thresholds:
            selected = {t for t, score in enumerate(z) if score >= threshold}
            u = len(selected & pos)
            v = sum(weight[t] for t in selected - pos)
            e = sum(bool(g & selected) for g in groups) / len(groups)
            recall = e * min(1, (u + v) / (len(pos) + v/2))
            total += (recall - last) * (u + v) / len(selected)
            last = recall
    return total / (w+1)


def check_ranking(upstream):
    if upstream:
        import sys
        path = (upstream/'TSB_AD/evaluation/basic_metrics.py').resolve()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == '1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707'
        sys.path.insert(0, str(upstream))
        import numpy as np
        from TSB_AD.evaluation import basic_metrics
        from sklearn.metrics import average_precision_score
        assert Path(basic_metrics.__file__).resolve() == path
    err = []
    for labels, scores, expected_ap, expected_vus in CASES:
        y = list(map(int, labels))
        z = normalize(list(map(int, scores)))
        err.append(abs(ap(y, z) - expected_ap))
        if upstream:
            err.append(abs(average_precision_score(y, z) - expected_ap))
        for (w, j), expected in zip([(0,len(y)), (1,250), (4,250), (5,len(y)), (7,250)], expected_vus, strict=True):
            err.append(abs(vus(y, z, w, j) - expected))
            if upstream:
                native = basic_metrics.basic_metricor().RangeAUC_volume_opt(np.array(y), np.array(z), w, j)[-1]
                err.append(abs(float(native)-expected))
    assert all(d < 1e-12 for d in err)
    for y in ([0]*6, [1]*6):
        assert vus(y, y, 4, 250) is None and ap(y, y) is None
    print(f'4 AP + 20 VUS checks; max error {max(err):.3g}; live upstream: {bool(upstream)}')


def matching(sets, events, required=frozenset()):
    # Enumerate legal assignments to obtain an independent upper bound for tiny examples.
    targets = [[None] + [j for j, e in enumerate(events) if e & s] for s in sets]
    return max(len(hit) for combo in itertools.product(*targets)
               if required <= (hit := set(combo)-{None}))


def alarm(boxes, events):
    """Return counts for program [20], preprint [1] v2 p. 11 and maximum 1:1."""
    edges = [(i,j) for i,b in enumerate(boxes) for j,e in enumerate(events) if b & e]
    hit_boxes = len({i for i,_ in edges})
    fp = len(boxes) - hit_boxes
    fn = len(events) - len({j for _,j in edges})
    m = matching(boxes, events)
    return (len(edges), fp, fn), (hit_boxes, fp, fn), (m, len(boxes)-m, len(events)-m)


def f1(counts):
    tp, fp, fn = counts
    den = 2*tp + fp + fn
    return 2*tp / den if den else None


def check_counting_rules():
    # One file, half-open ranges and no tolerance. The empty second alarm
    # distinguishes the two overlap definitions even after conversion to F1.
    events = [set(range(1, 2)), set(range(4, 5))]
    boxes = [set(range(0, 6)), set(range(7, 8))]
    counts = alarm(boxes, events)
    assert counts == ((2, 1, 0), (1, 1, 0), (1, 1, 1))
    assert tuple(map(f1, counts)) == (4/5, 2/3, 1/2)
    print('Definition only (program, preprint, maximum 1:1):', counts)


def check_capacity():
    # Compare direct integer-point choices against the matching relaxation.
    # Include empty files, duplicate coverage, and every target subset.
    runs = [list(intervals(bits)) for bits in itertools.product((0, 1), repeat=5)]
    for boxes in runs:
        for events in runs:
            for size in range(len(events) + 1):
                for target in itertools.combinations(events, size):
                    best = max(sum(bool(e.intersection(points)) for e in target)
                               for points in itertools.product(*boxes))
                    covered = sum(any(e & b for b in boxes) for e in target)
                    assert best == matching(boxes, target) <= covered
    # The same alarm cannot contribute once to each of two separate maxima.
    box = set(range(63))
    long, short = set(range(61)), {62}
    assert matching([box], [long]) == matching([box], [short]) == 1
    assert matching([box], [long, short]) == 1
    assert matching([{0}], [short]) == 0  # a locked peak is a stricter constraint
    assert matching([{0}, {1}], [long, short]) == matching([{0}], [long, short])
    print('Free point per fixed box, event subsets and locked positions OK')


def check_events():
    events = list(intervals(map(int, CASES[0][0])))
    boxes = [set(range(1,8))]
    assert events == [{2},{5,6}]
    assert alarm(boxes, events) == ((2,0,0),(1,0,0),(1,0,1))
    assert tuple(map(f1, alarm(boxes,events))) == (1, 1, 2/3)
    assert len(boxes[0] - set.union(*events)) == 4
    assert list(intervals([1,1,0,1])) == [{0,1},{3}]
    assert not (set(range(2,5)) & set(range(5,7)))
    curve = [1,4,4,0,4,0]
    selected = sorted(range(len(curve)),key=lambda t:(-curve[t],t))[:2]
    assert selected == [1,2] and selected[0]==1
    assert list(intervals(t in selected for t in range(len(curve)))) == [{1,2}]
    assert normalize([2]*5) == [0]*5
    # Section 5.9: equal distances go to the earlier seed, and a rejected slot falls back.
    p,t = 2,4
    boundary = (p+t)//2 + 1
    legal = boxes[0] & set(range(boundary,8)) & set(range(4,8)) & set(range(t-2,t+3))
    assert legal == {4,5,6} and 3 < boundary
    for visible,expected in [({5,6},{5,6}),({1,2},set())]:
        offered = legal & set(range(3,6+1)) & visible
        reachable = offered | {t}
        assert offered==expected and t in reachable
        assert matching([{p},reachable],events)==1+int(bool(expected))
    for pts, exact in [({2,4},1), ({2,5},2)]:
        hits = {i for i,g in enumerate(events) if g & pts}
        assert len(hits) == exact
        assert matching([{q} for q in pts],events) == exact
        assert (len(hits)==2) == (5 in pts)
        assert 1 == sum(bool(g & {2}) for g in events) <= exact <= 2
        assert sum(min(abs(p-t) for p in pts for t in g)<=1 for g in events)==2
    assert alarm([{2,3},{6,7}], [set(range(2,8))]) == ((2,0,0),(2,0,0),(1,1,0))
    assert alarm([{3,4}], events) == ((0,1,2),(0,1,2),(0,1,2))
    assert list(intervals(a>1 for a in [1,2,2,1,2])) == [{1,2},{4}]
    assert matching([{2,5}], events) == 1
    assert matching([{2,5},{2}], events) == 2
    # One flexible slot, two events: retaining the old long hit precludes the short one.
    long_and_short = [set(range(61)),{62}]
    assert matching([{60,62}], long_and_short[1:]) == 1
    assert matching([{60,62}], long_and_short, {0}) - 1 == 0
    # A source drawn twice cannot be collapsed into a single observation.
    weights = [2,1]; f = [.75,0]
    assert sum(m*v for m,v in zip(weights,f))/sum(weights) == .5 != sum(f)/2
    print('Overlap, 1:1, tolerance, fragmentation, long protection and source multiplicity OK')


def check_tables():
    with (HERE/'tables/localization.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        assert int(row['slots']) == sum(int(row[k]) for k in ('short_hits','long_hits','normal_peaks','repeat_peaks'))
        assert int(row['single_hits']) <= int(row['short_hits']) <= int(row['short_events'])
    panel = {row['arm']:row for row in rows if row['panel']=='U350'}
    a, c = (int(panel[n]['short_hits']) for n in ('DONLY_RAW','DONLY_LOCK2'))
    n = int(panel['DONLY_RAW']['short_events'])
    retained, lost, gained, missed = a-6, 6, 42, n-a-42
    assert retained+gained == c and c-a == gained-lost
    assert min(retained, lost, gained, missed)>=0 and retained+lost+gained+missed==n==13640
    with (HERE/'tables/paired.csv').open() as stream:
        rows2 = list(csv.DictReader(stream))
    for r in rows2:
        diff = float(r['candidate_value']) - float(r['reference_value'])
        assert abs(diff - float(r['delta'])) < 1e-12
    assert len(rows)==24 and len(rows2)==30
    print(f'{len(rows)} slot balances and {len(rows2)} paired directions OK')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required: do not use -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, help='Optional trusted parent directory of TSB_AD')
    check_ranking(parser.parse_args().upstream)
    check_counting_rules()
    check_capacity()
    check_events()
    check_tables()
