"""Read-only NIGHT04 receipt check. No labels, per-file rows or code imports.

The digest and reference counts pin the original received report. Aggregate
checks cannot authenticate its origin or replay unreported per-file choices.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

SHA256 = '4e19d9a6757784d5554fda6cbf66604ad91431abe86f208e808ff7a646e0223b'
REAL = ('MIX10-C', 'SINGLE10-B')
BASE_FIELDS = 'files n events covered short single long'.split()
BASE = {
    'MIX10-C': (10, 280595, 214, 70, 142, 115, 2),
    'SINGLE10-B': (10, 267461, 4172, 454, 3718, 3322, 0),
    'CLEAN': (16, 76800, 0, 0, 0, 0, 0),
    'PULSE': (16, 76800, 16, 15, 1, 1, 0),
}
COST = dict(views=11704, peak_bytes=1744182784,
            seconds=71.17200000002049, load_s=1.4380000000237487)
SOURCES = 'AGREE DENSE EDGE HALF L4 MEM RAW SHIFT'.split()
GATES = ('SUPPORT', 'STROKE', 'BOTH')
ARMS = {f'{s}/{g}/{b}' for s in SOURCES for g in ('ALL', *GATES) for b in (1, 2)}
ARMS.update(f'{s}/CENTER/2' for s in SOURCES)
MATCHED = {f'{s}/{g}/2' for s in SOURCES for g in GATES}
EDGE, HALF, MEM, VETO = 'EDGE/ALL/2', 'HALF/ALL/2', 'MEM/ALL/2', 'EDGE/BOTH/2'
EVENTS = ('short', 'single', 'long')
CONTRASTS = {f'{a} vs {b}' for a in ARMS for b in (EDGE, HALF)}
DELTA = {f'{sign}_{k}' for sign in ('plus', 'minus') for k in EVENTS} | {'normal_up'}
SCORE = 'sent active short single long normal empty normal5 touch_s touch_i cap_s cap_i files_s files_i files_fp'.split()
CONTROL = {
    'MIX10-C': (20, 10, 11, 3, 0, 9, 9, 66, 11, 3, 11, 3, 6, 2, 5),
    'SINGLE10-B': (20, 10, 10, 7, 0, 10, 10, 86, 12, 8, 10, 7, 5, 5, 5),
}
MEAN = ('sent', *EVENTS, 'normal', 'empty', 'normal5')


def check(ok, where):
    if not ok:
        raise ValueError(where)


def keys(obj, expected, where):
    check(type(obj) is dict, f'{where}: not an object')
    diff = set(obj) ^ set(expected)
    check(not diff, f'{where}: missing/unexpected keys {sorted(diff)}')


def counts(obj, expected, where):
    keys(obj, expected, where)
    for k in expected:
        check(type(obj[k]) is int and obj[k] >= 0, f'{where}.{k}: expected nonnegative integer')


def original(raw):
    digest = hashlib.sha256(raw).hexdigest()
    check(digest == SHA256, f'raw SHA-256 {digest} != {SHA256}')
    return json.loads(raw.decode('utf-8'))


def check_score(v, base, limit, where):
    counts(v, SCORE, where)
    sent, active = v['sent'], v['active']
    if not sent:
        check(not any(v.values()), f'{where}: nonzero score on full abstention')
    check(active <= base['files'] and active <= sent <= active * limit, f'{where}: active/sent')
    check(v['single'] <= v['short'] and v['short'] + v['long'] <= sent - v['normal'],
          f'{where}: distinct event hits')
    check(v['long'] <= base['long'], f'{where}: long denominator')
    check(v['empty'] <= v['normal'] and
          v['normal'] + 4*v['empty'] <= v['normal5'] <= 4*sent + v['empty'],
          f'{where}: empty/normal/normal5')
    for k, suffix in [('short', 's'), ('single', 'i'), ('normal', 'fp')]:
        files = v['files_' + suffix]
        check(files <= active and files <= v[k] <= files*limit, f'{where}: files_{suffix}')
        if k != 'normal':
            cap, touch = v['cap_' + suffix], v['touch_' + suffix]
            check(v[k] <= cap <= min(touch, sent-v['empty']) and
                  touch <= min(base[k], 5*sent-v['normal5']) and bool(cap) == bool(touch),
                  f'{where}: {k} capacity/touch')
    check(all(v[k+'i'] <= v[k+'s'] for k in ('touch_', 'cap_', 'files_')),
          f'{where}: singleton subset')


def check_arms(panel, arms, base):
    keys(arms, ARMS, panel+'.arms')
    for name, v in arms.items():
        _, rule, budget = name.split('/')
        where = f'{panel}.{name}'
        check(type(v) is dict, f'{where}: not an object')
        if rule in ('ALL', 'CENTER'):
            check(v.get('sent') == int(budget)*base['files'] and v.get('active') == base['files'],
                  f'{where}: unequal quota')
        check_score(v, base, int(budget), where)
        if panel not in REAL:
            # In this receipt no window touches even the remaining PULSE event.
            check(v['normal'] == v['empty'] == v['sent'] and v['normal5'] == 5*v['sent']
                  and v['files_fp'] == v['active'], f'{where}: synthetic window accounting')
        if rule == 'BOTH' and panel != REAL[0]:
            check(not v['sent'], f'{where}: expected full abstention')
    if panel in CONTROL:
        for k, expected in zip(SCORE, CONTROL[panel]):
            check(arms[EDGE][k] == expected, f'{panel}.{EDGE}.{k}: expected {expected}')

    def subset(child, parent):
        x, y = arms[child], arms[parent]
        check(all(x[k] <= y[k] for k in SCORE) and
              x['sent']-x['normal'] <= y['sent']-y['normal'] and
              5*x['sent']-x['normal5'] <= 5*y['sent']-y['normal5'],
              f'{panel}.{child}: not a subset of {parent}')

    for s in SOURCES:
        for g in ('ALL', *GATES):
            subset(f'{s}/{g}/1', f'{s}/{g}/2')
        for b in (1, 2):
            parent = f'{s}/ALL/{b}'
            for g in GATES[:2]:
                subset(f'{s}/{g}/{b}', parent)
                subset(f'{s}/BOTH/{b}', f'{s}/{g}/{b}')
            support, stroke, both = (arms[f'{s}/{g}/{b}'] for g in GATES)
            for k in ('sent', 'normal', 'empty', 'normal5'):
                check(support[k]+stroke[k]-both[k] <= arms[parent][k],
                      f'{panel}.{s}/BOTH/{b}: impossible intersection for {k}')
        for k in 'sent active empty normal5 touch_s touch_i cap_s cap_i'.split():
            check(arms[f'{s}/CENTER/2'][k] == arms[f'{s}/ALL/2'][k],
                  f'{panel}.{s}/CENTER/2: changed windows ({k})')


def check_contrasts(panel, arms, contrasts, base):
    keys(contrasts, CONTRASTS, panel+'.contrasts')
    for name, d in contrasts.items():
        where = f'{panel}.{name}'
        counts(d, DELTA, where)
        a, ref = name.split(' vs ')
        x, y = arms[a], arms[ref]
        for k in EVENTS:
            plus, minus = d['plus_'+k], d['minus_'+k]
            check(0 <= x[k]-plus == y[k]-minus and y[k]+plus <= base[k],
                  f'{where}: paired {k} overlap')
        for sign in ('plus_', 'minus_'):
            check(d[sign+'single'] <= d[sign+'short'], f'{where}: singleton delta')
        up = d['normal_up']
        check(x['files_fp']-y['files_fp'] <= up <= min(x['files_fp'], base['files']-y['normal']+y['files_fp'])
              and 3*up-2*base['files'] <= x['normal']-y['normal'] <= 2*up,
              f'{where}: normal_up')
        if a.split('/')[0] == ref.split('/')[0] and '/CENTER/' not in a:
            check(not up and not any(d['plus_'+k] for k in EVENTS), f'{where}: added to parent')
    fwd, rev = (contrasts[f'{a} vs {b}'] for a, b in ((EDGE, HALF), (HALF, EDGE)))
    for k in EVENTS:
        check(fwd['plus_'+k] == rev['minus_'+k], f'{panel}: reversed {k} contrast')


def check_matched(panel, arms, matched):
    keys(matched, MATCHED if panel in REAL else (), panel+'.matched')
    for name, m in matched.items():
        where = f'{panel}.{name}.matched'
        keys(m, ('n', 'as_good', 'informative_files', 'mean'), where)
        obs = arms[name]
        parent = arms[name.split('/')[0]+'/ALL/2']
        # With a full two-window parent, only files sending one have two choices.
        one = 2*obs['active']-obs['sent']
        n, good, info = m['n'], m['as_good'], m['informative_files']
        check(type(n) is int and n == 2**one, f'{where}: n vs per-file quota')
        check(type(info) is int and 0 <= info <= one, f'{where}: informative_files')
        repeats = 2**(one-info)
        check(type(good) is int and 1 <= good <= n and good % repeats == 0,
              f'{where}: as_good multiplicity')
        mean = m['mean']
        keys(mean, MEAN, where+'.mean')
        # Flip every one-window choice. The alternate and observed totals average
        # to the expectation even though the joint distribution is not available.
        alt = {}
        for k, value in mean.items():
            check(type(value) in (int, float) and math.isfinite(value) and
                  0 <= value <= parent[k] and (2*value) % 1 == 0, f'{where}: mean.{k}')
            alt[k] = 2*value - obs[k]
            changed = one if k == 'empty' else info
            check(0 <= alt[k] <= parent[k] and abs(alt[k]-obs[k]) <= changed*(5 if k == 'normal5' else 1),
                  f'{where}: alternate {k}')
        check(alt['sent'] == obs['sent'] and alt['single'] <= alt['short'] and
              alt['short']+alt['long'] <= alt['sent']-alt['normal'] and
              alt['empty'] <= alt['normal'] and alt['normal']+4*alt['empty'] <= alt['normal5'] <= 4*alt['sent']+alt['empty'],
              f'{where}: alternate counts/quota')
        no_worse = all(alt[k] >= obs[k] for k in EVENTS) and all(alt[k] <= obs[k] for k in ('normal', 'normal5'))
        if info == 1:
            check(any(alt[k] != obs[k] for k in (*EVENTS, 'normal', 'normal5')), f'{where}: not informative')
        if info:
            check((2 if no_worse else 1)*repeats <= good <= n-(0 if no_worse else repeats),
                  f'{where}: as_good vs complementary choice')


def decision(panels):
    proposal = True
    veto = panels['CLEAN']['arms'][VETO]['active'] <= 2
    for panel in REAL:
        data = panels[panel]
        raw, mem, half, both = (data['arms'][k] for k in (EDGE, MEM, HALF, VETO))
        loss = data['contrasts'][f'{MEM} vs {EDGE}']
        proposal &= (mem['short'] > max(raw['short'], half['short']) and not loss['minus_long']
                     and mem['normal'] <= raw['normal'] and
                     (panel != 'SINGLE10-B' or mem['single'] > raw['single']))
        dropped = data['contrasts'][f'{VETO} vs {EDGE}']
        veto &= not dropped['minus_short'] and not dropped['minus_long'] and both['normal'] < raw['normal']
    return dict(proposal=proposal, veto=veto)


def verify(report):
    keys(report, ('panels', 'paired', 'cost', 'decision'), 'report')
    panels = report['panels']
    keys(panels, BASE, 'panels')
    for panel, data in panels.items():
        keys(data, ('base', 'arms', 'contrasts', 'matched'), panel)
        base, arms = data['base'], data['arms']
        counts(base, BASE_FIELDS, panel+'.base')
        check(tuple(base[k] for k in BASE_FIELDS) == BASE[panel], f'{panel}: base denominators')
        check_arms(panel, arms, base)
        check_contrasts(panel, arms, data['contrasts'], base)
        check_matched(panel, arms, data['matched'])
    keys(report['paired'], ARMS, 'paired')
    for name, pair in report['paired'].items():
        counts(pair, ('both', 'neither', 'only_clean', 'only_pulse'), 'paired.'+name)
        check(sum(pair.values()) == 16 and all(pair['both']+pair['only_'+p.lower()] ==
              panels[p]['arms'][name]['active'] for p in ('CLEAN', 'PULSE')), f'paired.{name}: margins')
    keys(report['cost'], COST, 'cost')
    for k, value in report['cost'].items():
        check(type(value) is type(COST[k]) and value == COST[k], f'cost.{k}: expected {COST[k]}')
    result = decision(panels)
    keys(report['decision'], result, 'decision')
    for k, value in result.items():
        check(report['decision'][k] is value, f'decision.{k}: expected {value}')


def self_test(raw):
    # Test the raw pin once, then exercise semantics directly, not via a hash failure.
    try:
        original(raw+b'\n')
    except ValueError as exc:
        check('SHA-256' in str(exc), 'self-test: wrong digest error')
    else:
        raise ValueError('self-test: accepted byte change')
    mix = 'panels.MIX10-C.'
    tests = [
        ('panels.PULSE', None, 'panels: missing'),
        (mix+'base.short', 143, 'base denominators'),
        (mix+'arms.L4/ALL/1', None, 'arms: missing'),
        (mix+'arms.MEM/ALL/2.sent', 19, 'unequal quota'),
        (mix+'arms.EDGE/ALL/2.normal5', 67, 'EDGE/ALL/2.normal5'),
        (mix+'arms.EDGE/BOTH/2.sent', True, 'nonnegative integer'),
        (mix+'arms.RAW/CENTER/2.normal5', 72, 'changed windows'),
        (mix+'contrasts.MEM/ALL/2 vs EDGE/ALL/2.minus_short', 2, 'paired short'),
        ('panels.SINGLE10-B.arms.EDGE/BOTH/2.normal', 1, 'full abstention'),
        ('panels.CLEAN.arms.EDGE/STROKE/2.files_fp', 6, 'synthetic window accounting'),
        ('paired.EDGE/BOTH/2.neither', 15, 'margins'),
        ('cost.views', 11703, 'cost.views'),
        ('cost.seconds', float('nan'), 'cost.seconds'),
        (mix+'matched.MEM/STROKE/2', None, 'matched: missing'),
        (mix+'matched.EDGE/BOTH/2.n', 4, 'n vs per-file quota'),
        (mix+'matched.EDGE/BOTH/2.mean.sent', 0.5, 'alternate counts/quota'),
        (mix+'matched.EDGE/BOTH/2.as_good', 2, 'as_good vs complementary'),
        (mix+'matched.EDGE/STROKE/2.informative_files', 6, 'informative_files'),
        ('decision.proposal', True, 'decision.proposal'),
        ('decision.veto', True, 'decision.veto'),
    ]
    for path, value, reason in tests:
        report = json.loads(raw)
        node = report
        *parts, key = path.split('.')
        for part in parts:
            node = node[part]
        if value is None:
            del node[key]
        else:
            node[key] = value
        try:
            verify(report)
        except ValueError as exc:
            check(reason in str(exc), f'self-test {path}: unexpected failure: {exc}')
        else:
            raise ValueError(f'self-test: accepted tampering at {path}')
    print(f'PASS self-test: rejected 1 raw change and {len(tests)} semantic changes in memory')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=Path(__file__).with_name('received'))
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    raw = (args.directory/'report.json').read_bytes()
    report = original(raw)
    verify(report)
    if args.self_test:
        self_test(raw)
    print(f'PASS report.json SHA-256 {SHA256}; 4 panels x 72 arms, 576 contrasts, 72 pairs, 48 matched summaries')
    for panel in REAL:
        data = report['panels'][panel]
        scores = ['/'.join(str(data['arms'][name][k]) for k in ('sent', 'short', 'single', 'normal'))
                  for name in (EDGE, MEM, VETO)]
        m = data['matched'][VETO]
        print(f'{panel} sent/short/single/normal: EDGE {scores[0]}, MEM {scores[1]}, EDGE+BOTH {scores[2]}; '
              f"veto matched {m['as_good']}/{m['n']}")
    print('EDGE+BOTH/2: CLEAN and PULSE both fully abstain; Bi covered 15/16 PULSE events.')
    print('Cost:', report['cost'], 'Decision:', report['decision'])
    print('Scope: pinned report and aggregate consistency only; no per-file replay.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f'FAIL: {exc}')
