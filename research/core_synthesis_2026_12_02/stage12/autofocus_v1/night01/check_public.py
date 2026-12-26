#!/usr/bin/env python3
"""NIGHT01 aggregate audit: python3 -I check_public.py [directory]

No private inputs or scorer imports. Exit 0 means the published tables verify,
not that either primary arm qualified. Aggregates cannot establish per-file
pairing, point identities, window coverage or random sampling uniformity.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys


PINS = {
    'summary.json': '6cf50cd311afcc7f250ea4256977e59767cadb364ed3965993f2a8d6e73f08d1',
    'summary2.json': 'ac35d7ea5380366e6e07c3c41c588f3a57d193969c137294da3b0412e0ea883d',
}
SOURCES = {'MIX10-B': 5, 'SINGLE10': 6}
TOTAL = {'s': 'short', 'l': 'long', 'i': 'single'}
COMMON = set('K normal dup hit_s hit_l hit_i'.split())
BASE = COMMON | set('files n windows eligible max_drop sources short long single'.split())
ARM = COMMON | set('''active moves gain_s lost_s gain_l lost_l gain_i lost_i
    normal_up normal5 empty5 unsafe_anchor win lose outside_s touch_s touch_i
    oracle_s oracle_i loo_min'''.split())
PRIMARY = ('GAIN', 'TWO')
POOLS = ('TWO', 'LOCAL', 'RERANK')
MATCHED = {'GAIN', *POOLS, *('ANCHOR_' + p for p in POOLS),
           *('ADD_' + p for p in ('RAW', 'AGREE', 'TWO', 'LOCAL', 'MIX'))}
RULES = ('BASE', 'VOTE', 'INK', 'PAIR', 'TIGHT', 'LOCK', 'ADD_AGREE')
POSITIONS = ('CENTER', 'STROKE', 'EDGE', 'VOTE')


def controls(names):
    return {f'{name}:{i}' for name in names for i in range(10)}


# Round 2 uses one shared set of ten localization controls per rule.
FIRST = MATCHED | controls(MATCHED) | {'PLUS_' + p for p in POOLS}
SECOND = {f'{r}_{p}' for r in RULES for p in POSITIONS} | controls(r + '_CENTER' for r in RULES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def load(directory, name):
    data = (directory / name).read_bytes()
    require(hashlib.sha256(data).hexdigest() == PINS[name], name + ': SHA-256 mismatch')
    return json.loads(data, object_pairs_hook=unique)


def keys(obj, expected, where):
    require(type(obj) is dict and obj.keys() == expected, where + ': missing or unexpected keys')


def counts(row, fields, where):
    keys(row, fields, where)
    for key, value in row.items():
        require(type(value) is int and (value >= 0 or key == 'loo_min'), where + ': invalid ' + key)
    require(row['K'] == row['normal'] + row['dup'] + row['hit_s'] + row['hit_l'],
            where + ': point accounting')
    require(row['hit_i'] <= row['hit_s'], where + ': singleton hits')


def check_base(b, panel, second, where):
    counts(b, BASE, where)
    require(b['files'] == 10 and b['windows'] == b['n'] - 60 * b['files'], where + ': files/windows')
    require(b['eligible'] <= min(b['files'], b['max_drop']) and b['max_drop'] <= b['K'] <= b['n'],
            where + ': capacity')
    require((b['single'] if panel == 'SINGLE10' else min(b['short'], b['long'])) >= b['files'],
            where + ': panel criteria')
    # Known reporting defect: round 2 counted sources for the absent name GAIN.
    require(b['sources'] == (0 if second else SOURCES[panel]), where + ': sources')
    for suffix, total in TOTAL.items():
        require(b['hit_' + suffix] <= b[total], where + ': ' + total)
    require(b['hit_s'] - b['hit_i'] <= b['short'] - b['single'], where + ': non-single hits')


def check_arm(b, r, name, sources, where):
    counts(r, ARM, where)
    add = name.startswith('ADD_')
    plus = name.startswith('PLUS_')
    moves, active = r['moves'], r['active']
    require(active <= b['files'] and active <= moves <= 4 * active, where + ': move budget')
    require(r['K'] == b['K'] + (moves if add else 0), where + ': K budget')
    if not (add or plus):
        require(moves <= b['max_drop'] and active <= b['eligible'], where + ': old-slot capacity')
    require(r['unsafe_anchor'] <= (active if plus else 0), where + ': anchor protection')
    require(r['lost_l'] == 0, where + ': lost long event')
    if name.startswith('LOCK_'):
        require(r['lost_s'] == r['lost_i'], where + ': LOCK lost a non-singleton')

    for suffix, total in TOTAL.items():
        hit = 'hit_' + suffix
        gain, lost = r['gain_' + suffix], r['lost_' + suffix]
        require(lost <= b[hit] and gain <= b[total] - b[hit] and r[hit] - b[hit] == gain - lost,
                where + ': ' + total + ' gain/loss')
    old = b['hit_s'] - b['hit_i']
    require(0 <= r['lost_s'] - r['lost_i'] <= old and
            0 <= r['gain_s'] - r['gain_i'] <= b['short'] - b['single'] - old,
            where + ': singleton subset')
    net = r['gain_s'] - r['lost_s']
    require(r['win'] + r['lose'] <= active and r['win'] <= r['gain_s'] and r['lose'] <= r['lost_s']
            and r['win'] - 4 * r['lose'] <= net <= 4 * r['win'] - r['lose'], where + ': file signs')
    # The largest source net is at least ceil(net / sources), at most all gains.
    require(-r['lost_s'] <= r['loo_min'] <= net + (-net // sources), where + ': leave-one-out')

    empty, normal5 = r['empty5'], r['normal5']
    require(empty <= moves and 5 * empty <= normal5 <= 4 * moves + empty, where + ': five-point cost')
    require(r['outside_s'] <= r['gain_s'] and r['touch_i'] <= r['touch_s'] <= 5 * moves - normal5,
            where + ': five-point reach')
    for s in ('i', 's'):
        require(r['gain_' + s] <= r['oracle_' + s] <= r['touch_' + s] <= b[TOTAL[s]] - b['hit_' + s],
                where + ': oracle ' + s)
    require(r['oracle_i'] <= r['oracle_s'] <= moves - empty, where + ': oracle budget')

    # Empty windows force normal centers; distinct gains need non-normal centers.
    # At most drops - lost_s removed points could themselves have been normal.
    drops = 0 if add else moves
    dn, up = r['normal'] - b['normal'], r['normal_up']
    require(r['lost_s'] <= drops and r['gain_s'] + r['gain_l'] <= moves - empty, where + ': event budget')
    require(empty - (drops - r['lost_s']) <= dn <= min(normal5, moves - r['gain_s'] - r['gain_l']),
            where + ': normal centers')
    require(up <= active and up - (0 if add else 4 * (active - up)) <= dn <= 4 * up,
            where + ': normal_up')


def check_panel(panel, group, second):
    where = ('R2/' if second else 'R1/') + panel
    keys(group, {'base', 'arms'}, where)
    b, arms = group['base'], group['arms']
    check_base(b, panel, second, where + '/base')
    keys(arms, SECOND if second else FIRST, where + '/arms')
    for name, row in arms.items():
        check_arm(b, row, name, SOURCES[panel], where + '/' + name)
    for name, row in arms.items():
        parent = name.split(':')[0]
        if second:
            parent = parent.rsplit('_', 1)[0] + '_CENTER'
        ref = arms[parent]
        require(all(row[k] == ref[k] for k in ('K', 'moves', 'active')), where + '/' + name + ': unmatched')
        if second:
            for s in ('s', 'i'):
                require(row['gain_' + s] <= ref['oracle_' + s], where + '/' + name + ': CENTER reach')
    if not second:
        for pool in POOLS:
            for field in ('moves', 'active'):
                require(arms['PLUS_' + pool][field] >= arms['ANCHOR_' + pool][field],
                        where + '/' + pool + ': PLUS vs ANCHOR')


def verify(first, second):
    keys(first, SOURCES.keys(), 'R1')
    keys(second, SOURCES.keys(), 'R2')
    for panel in SOURCES:
        a, b = first[panel], second[panel]
        check_panel(panel, a, False)
        check_panel(panel, b, True)
        require(dict(a['base'], sources=0) == b['base'], panel + ': baseline mismatch')
        for name, repeat in [('GAIN', 'BASE_CENTER'), ('ADD_AGREE', 'ADD_AGREE_CENTER')]:
            require(a['arms'][name] == b['arms'][repeat], panel + ': ' + name + ' mismatch')


def primary(first, name):
    # Only the same original arm in both panels may advance; no round-2 rescue.
    passed, details = True, []
    for panel in SOURCES:
        r = first[panel]['arms'][name]
        short = r['gain_s'] - r['lost_s']
        single = r['gain_i'] - r['lost_i']
        passed &= short > 0 and (panel != 'SINGLE10' or single > 0)
        passed &= r['lost_s'] == r['lost_l'] == r['normal_up'] == 0
        details.append(f"{panel} short={short:+d} single={single:+d} lost_s={r['lost_s']} "
                       f"lost_l={r['lost_l']} normal_up={r['normal_up']}")
    return f"{name} {'ADVANCE' if passed else 'STOP'}: " + '; '.join(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path('.'))
    directory = parser.parse_args().directory
    try:
        first = load(directory, 'summary.json')
        second = load(directory, 'summary2.json')
        verify(first, second)
    except (OSError, ValueError) as exc:
        print('REJECT:', exc.strerror if isinstance(exc, OSError) else exc, file=sys.stderr)
        return 1
    print(f'OK: SHA-256 and aggregate checks; 2 panels x ({len(FIRST)} + {len(SECOND)}) arms.')
    print('NOTE: R2 base.sources=0 is a reporting defect in both panels; R1 counts used for LOO bounds.')
    for name in PRIMARY:
        print(primary(first, name))
    return 0


if __name__ == '__main__':
    sys.exit(main())
