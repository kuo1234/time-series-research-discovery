"""NIGHT03 public aggregate verifier. Run: python3 -I verify_first.py received [--self-test]

Only report.json is read. The SHA-256 pin identifies this release; the independent
checks below cannot reconstruct private event identities, positions or GPU runs.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys


SHA256 = '59ab1405344072a8f22f76bad4976898762b9ce0285dcf0259af4239f0ce63c7'
# n, sources, short, singleton, long, K, p0, capacity, safe capacity, capped, budget, active, cells
BASE = {
    'MIX10-C': (280595, 3, 194, 126, 20, 157, 57, 13, 13, 12, 12, 5, 4350),
    'SINGLE10-B': (267461, 4, 4172, 3724, 0, 159, 59, 7, 6, 7, 7, 5, 3972),
}
BASE_KEYS = 'n sources short single long K p0 capacity safe_short_capacity capped budget active cells'.split()
D_LEDGER = {'MIX10-C': (25, 0, 17, 79, 36), 'SINGLE10-B': (32, 17, 0, 127, 0)}
RANKS = ('FIRST', 'PIX', 'NET')
EXTRA = ('BROAD', 'RELAX', 'RELAX4')
ARMS = {'D', 'GAIN', 'CONSENSUS', 'PIX', 'INK', 'CACHE', 'STROKE', 'HYBRID', 'TIGHT'}
ARMS.update(f'{q}_{r}' for q in ('ONE', 'TWO', 'MATCH') for r in RANKS)
ARMS.update(a + suffix for a in EXTRA for suffix in ('', '_H'))
PAIRED = 'D GAIN PIX CACHE STROKE HYBRID MATCH_FIRST MATCH_PIX'.split()
FIELDS = ('K moves active D1 D61 normal dup added_normal removed_normal normal_up '
          'unique_short min_loss loo_min hit_i hit_s hit_l gain_s gain_i gain_l '
          'gain_small gain_mid lost_s lost_i lost_l lost_small lost_mid').split()
MEANS = 'hit_s hit_i hit_l lost_s lost_l normal normal_up'.split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys(obj, names, where):
    require(type(obj) is dict and obj.keys() == set(names), where + ': fields')


def integers(obj, names, where):
    keys(obj, names, where)
    for k, v in obj.items():
        require(type(v) is int and (k == 'loo_min' or v >= 0), where + ': ' + k)


def check_arm(tag, r, d, b):
    integers(r, FIELDS, tag)
    m = r['moves']
    require(r['active'] <= b['active'] and r['active'] <= m <= min(4*r['active'], b['budget']),
            tag + ': move budget')
    require(r['D1'] == m and r['D61'] == r['lost_l'] == 0, tag + ': interval protection')
    require(r['min_loss'] <= r['lost_s'] <= m, tag + ': oracle loss')
    for t, total in [('s', b['short']), ('i', b['single']), ('l', b['long'])]:
        g, loss, old = r['gain_'+t], r['lost_'+t], d['hit_'+t]
        require(loss <= old and g <= total-old and r['hit_'+t] == old+g-loss,
                tag + ': D balance ' + t)
    for prefix in ('gain_', 'lost_'):
        require(r[prefix+'s'] == r[prefix+'i'] + r[prefix+'small'] + r[prefix+'mid'],
                tag + ': short partition')
    non_single = b['short'] - b['single']
    old_other = d['hit_s'] - d['hit_i']
    require(0 <= r['hit_s'] - r['hit_i'] <= non_single and
            r['lost_s'] - r['lost_i'] <= old_other and
            r['gain_s'] - r['gain_i'] <= non_single-old_other, tag + ': singleton subset')
    require(r['K'] == b['K'] == r['normal'] + r['dup'] + r['hit_s'] + r['hit_l'],
            tag + ': K accounting')
    add, remove = r['added_normal'], r['removed_normal']
    require(r['normal'] == d['normal'] + add - remove and remove <= d['normal'] and
            (add > remove) <= r['normal_up'] <= min(add, m-remove), tag + ': normal accounting')
    require(r['gain_s'] + r['gain_l'] <= m-add and r['lost_s'] <= m-remove and
            r['lost_i'] <= r['unique_short'] <= m-remove, tag + ': swap attribution')
    require(r['dup'] - d['dup'] == remove-add + r['lost_s']-r['gain_s']-r['gain_l'],
            tag + ': duplicate accounting')
    net = r['hit_s'] - d['hit_s']
    require(-r['lost_s'] <= r['loo_min'] <= net - math.ceil(net/b['sources']), tag + ': LOO')


def check_pairs(tag, paired, arms, b):
    keys(paired, PAIRED, tag + ': paired')
    c = arms['CONSENSUS']
    for name, p in paired.items():
        r = arms[name]
        label = tag + ': paired ' + name
        integers(p, 'different_files different_slots plus_i minus_i plus_s minus_s plus_l minus_l'.split(), label)
        f, slots = p['different_files'], p['different_slots']
        total = c['moves'] + r['moves']
        require(abs(c['active']-r['active']) <= f <= arms['GAIN']['active'] and
                abs(c['moves']-r['moves']) <= slots <= min(total, 8*f) and
                f <= slots and (total-slots) % 2 == 0, label + ': slots')
        if not f:
            require(c == r, label + ': identical selection')
        for t, size in [('s', b['short']), ('i', b['single']), ('l', b['long'])]:
            plus, minus = p['plus_'+t], p['minus_'+t]
            require(plus-minus == c['hit_'+t]-r['hit_'+t] and
                    plus <= min(c['hit_'+t], size-r['hit_'+t], slots) and
                    minus <= min(r['hit_'+t], size-c['hit_'+t], slots), label + ': ' + t)
            if name == 'D':
                require((plus, minus) == (c['gain_'+t], c['lost_'+t]), label + ': gross')
        for sign in ('plus_', 'minus_'):
            require(p[sign+'i'] <= p[sign+'s'], label + ': singleton')
    require(paired['D']['different_files'] == c['active'] and
            paired['MATCH_PIX']['different_files'] == paired['MATCH_FIRST']['different_files'] == 0,
            tag + ': match identity')


def check_support(tag, support, c, gain):
    # Each inactive formerly active file costs at least one rejection. Equality
    # leaves no partial file: every local choose(k, accepted) is exactly one.
    require(gain['moves']-c['moves'] == gain['active']-c['active'], tag + ': partial quota')
    keys(support, ('n', 'safe', 'as_good', 'histogram', 'mean'), tag + ': support')
    safe = int(c['lost_s'] == c['lost_l'] == c['normal_up'] == 0)
    for k, value in [('n', 1), ('safe', safe), ('as_good', safe)]:
        require(type(support[k]) is int and support[k] == value, tag + ': support ' + k)
    hist = support['histogram']
    integers(hist, [str(c['hit_s'])], tag + ': histogram')
    require(sum(hist.values()) == 1, tag + ': multiplicity')
    keys(support['mean'], MEANS, tag + ': support mean')
    for k, value in support['mean'].items():
        require(type(value) in (int, float) and value == c[k], tag + ': support mean ' + k)


def check_panel(tag, p):
    keys(p, ('base', 'arms', 'paired', 'safety', 'matched', 'support'), tag)
    b, a = p['base'], p['arms']
    integers(b, BASE_KEYS + ['files', 'windows'], tag + ': base')
    require(tuple(b[k] for k in BASE_KEYS) == BASE[tag] and b['files'] == 10 and
            b['windows'] == b['n'] - 60*b['files'], tag + ': panel totals')
    require(b['safe_short_capacity'] <= b['capacity'] <= b['K']-b['p0'] and
            b['active'] <= b['capped'] <= min(4*b['active'], b['capacity']) and
            b['budget'] <= min(b['capped'], b['cells']), tag + ': capacity')
    keys(a, ARMS, tag + ': 24 arms')
    d, g, c, pix = (a[k] for k in ('D', 'GAIN', 'CONSENSUS', 'MATCH_PIX'))
    for name, row in a.items():
        check_arm(tag + '/' + name, row, d, b)
    require(d['moves'] == 0 and tuple(d[k] for k in ('hit_s','hit_i','hit_l','normal','dup'))
            == D_LEDGER[tag], tag + ': D')
    for name in ARMS - set(EXTRA):
        parent = a[name[:-2]] if name.endswith('_H') else g
        row = a[name]
        require(row['active'] <= parent['active'] and
                row['moves']-row['active'] <= parent['moves']-parent['active'] and
                (row['moves'] < parent['moves'] or row == parent), tag + ': subset ' + name)
    for rank in RANKS:
        require(a['MATCH_'+rank] == c, tag + ': matched quota ' + rank)
        one, two = a['ONE_'+rank], a['TWO_'+rank]
        require(one['moves'] == one['active'] == two['active'] == g['active'] and
                one['moves'] <= two['moves'] <= 2*g['active'] and
                two['moves'] == a['TWO_FIRST']['moves'], tag + ': top quota ' + rank)
    check_pairs(tag, p['paired'], a, b)
    check_support(tag, p['support'], c, g)
    safe = (c['lost_s'] == c['lost_l'] == c['normal_up'] == 0 and c['gain_s'] > 0 and
            (tag != 'SINGLE10-B' or c['gain_i'] > 0))
    matched = (c['hit_s'] > pix['hit_s'] and c['hit_i'] >= pix['hit_i'] and
               c['hit_l'] >= pix['hit_l'] and c['normal'] <= pix['normal'])
    require(p['safety'] is safe and p['matched'] is matched, tag + ': verdict')
    return safe and matched


def check_report(report):
    keys(report, ('panels', 'counts', 'bill', 'decision'), 'report')
    panels = report['panels']
    keys(panels, BASE, 'panels')
    results = [check_panel(tag, p) for tag, p in panels.items()]
    expected = 'ELIGIBLE_FOR_REVIEW' if all(results) else 'STOP'
    require(report['decision'] == expected, 'decision')
    g = [p['arms']['GAIN'] for p in panels.values()]
    pairs = sum(row['moves'] for row in g)
    counts, bill = report['counts'], report['bill']
    integers(counts, 'center_queries center_views queries views chunk_views'.split(), 'cost_model')
    require(counts['center_queries'] == 2*pairs == 14 and counts['queries'] == 10*pairs == 70 and
            counts['center_views'] == counts['views'] == 13 and counts['chunk_views'] == 14 and
            0 <= counts['chunk_views']-counts['views'] <= pairs-sum(row['active'] for row in g),
            'cost_model budget')
    keys(bill, 'compact_s full_s masked views peak_bytes max_error max_qk_cos'.split(), 'bill')
    for k, v in bill.items():
        require(type(v) in (int, float) and math.isfinite(v) and v >= 0, 'bill: ' + k)
    require(all(type(bill[k]) is int for k in ('masked', 'views', 'peak_bytes')) and
            bill['masked'] == counts['queries'] and bill['views'] == counts['chunk_views'] and
            bill['max_error'] == 0 and min(bill['compact_s'], bill['full_s'], bill['peak_bytes']) > 0,
            'GPU bill')


def verify(raw):
    require(hashlib.sha256(raw).hexdigest() == SHA256, 'report.json SHA-256 mismatch')
    report = json.loads(raw)
    check_report(report)
    return report


def self_test(raw, report):
    # Test the digest separately, then bypass it to exercise the semantic checks.
    try:
        verify(raw + b' ')
    except ValueError:
        pass
    else:
        raise RuntimeError('accepted changed bytes')
    changes = {
        'panels.MIX10-C': None, 'arms.INK': None, 'arms.D.moves': 1,
        'arms.BROAD_H.hit_s': 25, 'arms.PIX.gain_i': 1, 'arms.CACHE.K': 158,
        'arms.RELAX.dup': 35, 'arms.STROKE.removed_normal': 0, 'arms.TIGHT.D61': 1,
        'arms.ONE_FIRST.lost_l': 1, 'arms.MATCH_NET.active': 2, 'arms.MATCH_PIX.moves': 2,
        'paired.MATCH_PIX.plus_s': 1, 'base.safe_short_capacity': 14, 'base.budget': 3,
        'support.n': 2, 'support.histogram.26': 2, 'support.mean.normal': 77,
        'support.as_good': 0, 'matched': True, 'panels.SINGLE10-B.safety': True,
        'panels.SINGLE10-B.arms.RELAX.min_loss': 2, 'counts.queries': 69,
        'counts.center_views': 12, 'bill.views': 13, 'bill.masked': True,
        'decision': 'ELIGIBLE_FOR_REVIEW',
    }
    for path, value in changes.items():
        altered = copy.deepcopy(report)
        parts = path.split('.')
        obj = altered if parts[0] in altered else altered['panels']['MIX10-C']
        for part in parts[:-1]:
            obj = obj[part]
        key = parts[-1]
        if value is None:
            del obj[key]
        else:
            obj[key] = value
        try:
            check_report(altered)
        except ValueError:
            continue
        raise RuntimeError('accepted tamper: ' + path)
    print(f'SELF-TEST PASS: {len(changes)+1} in-memory tamper cases rejected')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path('received'))
    parser.add_argument('--self-test', action='store_true', help='also test rejection in memory')
    args = parser.parse_args()
    try:
        path = args.directory / 'report.json'
        require(stat.S_ISREG(path.lstat().st_mode), 'expected regular report.json')
        with open(path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as f:
            raw = f.read(1 << 20)
        report = verify(raw)
        if args.self_test:
            self_test(raw, report)
    except (OSError, ValueError, RuntimeError) as exc:
        print('REJECT:', exc, file=sys.stderr)
        return 1
    print('PASS report.json SHA-256', SHA256)
    for tag, p in report['panels'].items():
        print(f"{tag}: 24 arms, safety={p['safety']} matched={p['matched']} support={p['support']['n']}")
    bill = report['bill']
    print(f"Images per path: {bill['masked']} masked + {bill['views']} originals = "
          f"{bill['masked']+bill['views']}; decision={report['decision']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
