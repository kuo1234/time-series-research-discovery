"""Verify the SIDE03 public aggregates: python3 -I verify_side.py received [--self-test].

The two pins identify the release. Aggregates bound, but cannot reconstruct,
private event matches, individual windows, per-file comparisons or GPU runs.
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


PINS = {
    'report.json': '59ab1405344072a8f22f76bad4976898762b9ce0285dcf0259af4239f0ce63c7',
    'side_report.json': 'fd394721f53fe0dbc0a1b95383753c08e3ab75cd0eff588bf5a80b3dc0160dc3',
}
POOLS = {'MIX10-C': 214, 'SINGLE10-B': 222}
TARGET = 'NET/EDGE'
CONTROLS = ('AGREE/EDGE', 'PIX/EDGE')
SIGNALS = 'EDGE MOTIF REVERSE NET PIX FUSE'.split()
RANDOM = [f'R{i}/EDGE' for i in range(20)]
ARMS = ({s + '/EDGE' for s in ['RAW', 'MIX', *SIGNALS]} | set(RANDOM) |
        {'AGREE/' + loc for loc in ['CENTER', *SIGNALS]})
PAIRS = {f'{a} vs {c}' for a in ARMS for c in CONTROLS}
WINDOW = 'empty normal5 touch_s touch_i cap_s cap_i'.split()
FIELDS = WINDOW + ('K extra normal normal_up dup cost outside_s files_s gain_s_loo_min '
                   'hit_s hit_i hit_l gain_s gain_i gain_l lost_s lost_i lost_l').split()
PAIR_FIELDS = 'only_left_s only_left_i only_left_l only_right_s only_right_i only_right_l cost_up point5_up'.split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys(obj, expected, tag):
    require(type(obj) is dict and obj.keys() == set(expected), tag + ': keys')


def counts(obj, expected, tag):
    keys(obj, expected, tag)
    for k, v in obj.items():
        require(type(v) is int and v >= 0, tag + ': ' + k)


def check_arm(tag, r, d, totals, remaining):
    counts(r, FIELDS, tag)
    n, q = totals['files'], r['extra']
    require(q == 4*n and r['K'] == d['K'] + q, tag + ': quota')
    for t in 'sil':
        gain = r['gain_'+t]
        require(r['lost_'+t] == 0 and gain <= remaining[t] and
                r['hit_'+t] == d['hit_'+t] + gain, tag + ': baseline ' + t)
    s, i, long = r['gain_s'], r['gain_i'], r['gain_l']
    require(i <= r['outside_s'] <= s and r['files_s'] <= min(s, n) and
            s <= 4*r['files_s'], tag + ': short support')
    require(r['gain_s_loo_min'] <= s - math.ceil(s/totals['sources']), tag + ': LOO')

    cost, up = r['cost'], r['normal_up']
    require(up <= n and up <= cost <= 4*up and r['normal'] == d['normal'] + cost,
            tag + ': normal centers')
    require(r['dup'] >= d['dup'] and r['K'] == r['normal'] + r['dup'] + r['hit_s'] + r['hit_l']
            and s + long <= q-cost, tag + ': center accounting')
    empty, normal5 = r['empty'], r['normal5']
    live = q-empty
    # Empty windows contribute five normal points. Each remaining window has
    # at least one positive, and its emitted point belongs to that window.
    require(empty <= cost and 5*empty + cost-empty <= normal5 <= 5*q-live,
            tag + ': normal window points')
    cs, ci, ts, ti = (r[k] for k in ('cap_s', 'cap_i', 'touch_s', 'touch_i'))
    require(i <= ci <= cs <= live and s <= cs and ci <= ti <= ts and cs <= ts,
            tag + ': one emission per window')
    # Five points can intersect at most three runs. Matched windows in a
    # maximum matching collectively see every touched event.
    require(ts <= min(3*cs, 5*q-normal5, live+normal5-5*empty, remaining['s']) and
            ti <= min(3*ci, remaining['i']) and
            max(s-i, cs-ci) <= ts-ti <= remaining['s']-remaining['i'], tag + ': touch geometry')


def check_pair(tag, p, left, right, remaining, n):
    counts(p, PAIR_FIELDS, tag)
    for t in 'sil':
        a, b = left['gain_'+t], right['gain_'+t]
        plus, minus = p['only_left_'+t], p['only_right_'+t]
        require(0 <= a-plus == b-minus and a+minus <= remaining[t], tag + ': difference ' + t)
    for side in ('only_left_', 'only_right_'):
        require(p[side+'i'] <= p[side+'s'], tag + ': singleton difference')
    plus, minus = p['only_left_s'], p['only_right_s']
    require(left['gain_i']-p['only_left_i'] <= left['gain_s']-plus and
            left['gain_s']+minus-left['gain_i']-p['only_right_i'] <= remaining['s']-remaining['i'],
            tag + ': singleton intersection/union')
    for field in ('files_s', 'outside_s', 'gain_s_loo_min'):
        require(-minus <= left[field]-right[field] <= plus, tag + ': ' + field)
    for field, counter, limit in [('cost', 'cost_up', 4), ('normal5', 'point5_up', 20)]:
        a, b, u = left[field], right[field], p[counter]
        # u files increase by 1..limit; the rest decrease by at most limit.
        require(u <= min(n, a, limit*n-b) and u-limit*(n-u) <= a-b <= limit*u,
                tag + ': ' + counter)
    require(left['normal_up']-right['normal_up'] <= p['cost_up'] <= left['normal_up'],
            tag + ': normal files')


def check_panel(tag, panel, first):
    keys(panel, ('base', 'arms', 'paired', 'gate', 'random_mean'), tag)
    base, arms, pairs = panel['base'], panel['arms'], panel['paired']
    totals, d = first['base'], first['arms']['D']
    counts(base, 'files K hit_s hit_i hit_l normal pool'.split(), tag + ': base')
    require(base['files'] == totals['files'] == 10 and base['pool'] == POOLS[tag] and
            base['K'] == totals['K'] and all(base[k] == d[k] for k in ('K','hit_s','hit_i','hit_l','normal')),
            tag + ': D baseline')
    remaining = {t: totals[k]-d['hit_'+t] for t, k in zip('sil', ('short', 'single', 'long'))}
    keys(arms, ARMS, tag + ': 35 arms')
    keys(pairs, PAIRS, tag + ': 70 pairs')
    keys(panel['gate'], CONTROLS, tag + ': gate')
    agree, pix = CONTROLS
    for name, r in arms.items():
        check_arm(tag + '/' + name, r, d, totals, remaining)
    for name, r in arms.items():
        for ctrl in CONTROLS:
            key = f'{name} vs {ctrl}'
            p = pairs[key]
            check_pair(tag + '/' + key, p, r, arms[ctrl], remaining, base['files'])
            if name == ctrl:
                require(not any(p.values()), tag + ': self comparison')
        if name.startswith('AGREE/'):
            p = pairs[f'{name} vs {agree}']
            require(all(r[k] == arms[agree][k] for k in WINDOW) and p['point5_up'] == 0 and
                    all(r['gain_'+t]+p['only_right_'+t] <= r['touch_'+t] for t in 'si'),
                    tag + ': AGREE windows ' + name)
            require(pairs[f'{name} vs {pix}']['point5_up'] == pairs[f'{agree} vs {pix}']['point5_up'],
                    tag + ': AGREE window cost vs PIX')
    ab, ba = pairs[f'{agree} vs {pix}'], pairs[f'{pix} vs {agree}']
    for t in 'sil':
        require(ab['only_left_'+t] == ba['only_right_'+t] and ab['only_right_'+t] == ba['only_left_'+t],
                tag + ': reversed controls ' + t)
    for counter, field, limit in [('cost_up','cost',4), ('point5_up','normal5',20)]:
        up, down = ab[counter], ba[counter]
        require(up+down <= base['files'] and
                up-limit*down <= arms[agree][field]-arms[pix][field] <= limit*up-down,
                tag + ': reversed controls ' + counter)
    means = panel['random_mean']
    keys(means, FIELDS, tag + ': random mean')
    for k, v in means.items():
        require(type(v) is float and v == sum(arms[a][k] for a in RANDOM)/len(RANDOM),
                tag + ': random mean ' + k)
    target = arms[TARGET]
    for ctrl in CONTROLS:
        ref = arms[ctrl]
        passed = (target['gain_s'] > ref['gain_s'] and not pairs[f'{TARGET} vs {ctrl}']['only_right_l']
                  and target['cost'] <= ref['cost'] and target['normal5'] <= ref['normal5']
                  and (tag != 'SINGLE10-B' or target['gain_i'] > ref['gain_i']))
        require(panel['gate'][ctrl] is passed, tag + ': gate ' + ctrl)


def check_report(side, first):
    keys(side, ('bill', 'panels'), 'side report')
    keys(side['panels'], POOLS, 'side panels')
    keys(first['panels'], POOLS, 'original panels')
    require(first['bill']['max_error'] == 0, 'compact equivalence')
    for tag, panel in side['panels'].items():
        check_panel(tag, panel, first['panels'][tag])
    bill = side['bill']
    keys(bill, ('masked', 'views', 'peak_bytes', 'compact_s'), 'GPU bill')
    for k, v in [('masked', 2087), ('views', 499), ('peak_bytes', 995383296)]:
        require(type(bill[k]) is int and bill[k] == v, 'GPU bill: ' + k)
    seconds = bill['compact_s']
    pool = sum(panel['base']['pool'] for panel in side['panels'].values())
    require(type(seconds) is float and math.isfinite(seconds) and seconds > 0 and
            pool <= bill['masked'] <= 5*pool and bill['masked']+bill['views'] == 2586, 'GPU totals')


def decode(name, raw):
    require(hashlib.sha256(raw).hexdigest() == PINS[name], name + ' SHA-256 mismatch')
    return json.loads(raw)


def load(directory, name):
    path = directory / name
    require(stat.S_ISREG(path.lstat().st_mode), 'expected regular ' + name)
    with open(path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as f:
        return decode(name, f.read(1 << 20))


def self_test(side, first):
    for name in PINS:
        try:
            decode(name, b'{}')
        except ValueError:
            continue
        raise RuntimeError('accepted replaced ' + name)
    # Bypass the digest to test semantic rejection independently, in memory.
    changes = {
        'panels.SINGLE10-B': None, 'base.hit_s': 24, 'base.pool': 213,
        'arms.R19/EDGE': None, 'arms.NET/EDGE.extra': 39, 'arms.NET/EDGE.K': 198,
        'arms.NET/EDGE.lost_s': 1, 'arms.RAW/EDGE.hit_i': 3, 'arms.MIX/EDGE.dup': 35,
        'arms.NET/EDGE.cap_s': 14, 'arms.NET/EDGE.touch_i': 5, 'arms.NET/EDGE.outside_s': 16,
        'arms.AGREE/CENTER.normal5': 138, 'arms.RAW/EDGE.cost': 29, 'arms.NET/EDGE.normal_up': 5,
        'arms.MIX/EDGE.empty': 24, 'arms.NET/EDGE.normal5': 119, 'arms.NET/EDGE.files_s': 3,
        'paired.R4/EDGE vs PIX/EDGE': None, 'paired.AGREE/EDGE vs AGREE/EDGE.cost_up': 1,
        'paired.NET/EDGE vs AGREE/EDGE.only_right_s': 4, 'paired.NET/EDGE vs PIX/EDGE.cost_up': 0,
        'paired.AGREE/NET vs PIX/EDGE.point5_up': 1, 'random_mean.gain_i': 3.6,
        'gate.AGREE/EDGE': True, 'panels.SINGLE10-B.gate.PIX/EDGE': True,
        'bill.masked': 2086, 'bill.views': 500, 'bill.peak_bytes': True, 'bill.compact_s': float('nan'),
    }
    for path, value in changes.items():
        changed = copy.deepcopy(side)
        parts = path.split('.')
        obj = changed if parts[0] in changed else changed['panels']['MIX10-C']
        for part in parts[:-1]:
            obj = obj[part]
        if value is None:
            del obj[parts[-1]]
        else:
            obj[parts[-1]] = value
        try:
            check_report(changed, first)
        except ValueError:
            continue
        raise RuntimeError('accepted tamper: ' + path)
    print(f'SELF-TEST PASS: {len(changes)+len(PINS)} in-memory tamper cases rejected')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path('received'))
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    try:
        first = load(args.directory, 'report.json')
        side = load(args.directory, 'side_report.json')
        check_report(side, first)
        if args.self_test:
            self_test(side, first)
    except (OSError, ValueError, RuntimeError) as exc:
        print('REJECT:', exc, file=sys.stderr)
        return 1
    print('PASS side_report.json SHA-256', PINS['side_report.json'])
    for tag, panel in side['panels'].items():
        print(f"{tag}: {len(ARMS)} arms, {len(PAIRS)} pairs")
        for ctrl in CONTROLS:
            left, right = panel['arms'][TARGET], panel['arms'][ctrl]
            delta = ' '.join(f'{k}={left[k]-right[k]:+d}' for k in
                             ('gain_s', 'gain_i', 'gain_l', 'cost', 'normal5'))
            print(f"  {TARGET} - {ctrl}: {delta} gate={panel['gate'][ctrl]}")
    bill = side['bill']
    print(f"GPU: {bill['masked']} masked + {bill['views']} originals = {bill['masked']+bill['views']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
