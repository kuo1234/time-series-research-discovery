"""Check four pinned NIGHT04 public tables, without replaying private rows."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

PINS = {
    'report.json': '4e19d9a6757784d5554fda6cbf66604ad91431abe86f208e808ff7a646e0223b',
    'follow_report.json': '18f1cd808f4f7ea37690b697303d3a1192edd3fc8c77d5f882a72fb507e22484',
    'union_report.json': '3c988012bfd31b3f17be464663419ccd2bc49dbf3b870b9633081107ce04f55a',
    'budget_report.json': 'de24191a392901dc1dcced4172e7d053f0e77d76dd4f116fe74f56d3207087c5',
}
REAL = ('MIX10-C', 'SINGLE10-B')
FILES = {'MIX10-C': 10, 'SINGLE10-B': 10, 'CLEAN': 16, 'PULSE': 16}
# Public margins that cannot be recovered from net changes alone.
# ROBUST: lost short/single/long events; files with increased normal cost.
ROBUST = {'MIX10-C': (0, 0, 0, 1), 'SINGLE10-B': (1, 1, 0, 0)}
SOURCES = 'AGREE DENSE EDGE HALF L4 MEM RAW SHIFT'.split()
EDGE, MEM = 'EDGE/ALL/2', 'MEM/ALL/2'
FIVE = {s + '/FIVE' for s in SOURCES}
GATES = {s + '/' + g for s in SOURCES if s not in ('EDGE', 'DENSE')
         for g in ('CELL', 'OVERLAP', 'NEAR')}
OLD = {EDGE, 'EDGE/ALL/1', 'EDGE/SUPPORT/2', 'EDGE/STROKE/2', 'EDGE/BOTH/2'}
RANDOM = {f'R{i}' for i in range(20)}
UNION = RANDOM | set('E_ONLY M_ONLY E_FIRST M_FIRST BRUSH CROSS FUSE'.split())
BUDGET = RANDOM | set('BASE FIX FLOOR GEO BRUSH VOTE ROBUST'.split())
CORE = set('sent short single long normal empty normal5'.split())
WINDOW = set('sent active empty normal5 cap_s cap_i touch_s touch_i'.split())
SCORE = CORE | WINDOW | {'files_s', 'files_i', 'files_fp'}
PAIRS = set('gain_s lost_s gain_i lost_i lost_l'.split())
QUOTAS = [f'quota{i}' for i in range(5)]
ALLOC = CORE | PAIRS | set(QUOTAS) | {'files_s', 'up'}


def check(ok, where):
    if not ok:
        raise ValueError(where)


def keys(row, fields, where):
    check(type(row) is dict and set(row) == set(fields), where + ': missing/unexpected fields')


def counts(row, fields, where):
    keys(row, fields, where)
    for k, v in row.items():
        check(type(v) is int and v >= 0, f'{where}.{k}: expected nonnegative integer')


def decode(name, raw):
    digest = hashlib.sha256(raw).hexdigest()
    check(digest == PINS[name], f'{name}: SHA-256 mismatch ({digest})')
    return json.loads(raw)


def core(r, where):
    n, normal, empty = r['sent'], r['normal'], r['empty']
    check(r['single'] <= r['short'] <= n - normal - r['long'], where + ': event counts')
    check(empty <= normal and normal + 4*empty <= r['normal5'] <= 4*n + empty,
          where + ': empty/normal/normal5')


def score(r, panel, where, full=True):
    counts(r, SCORE, where)
    core(r, where)
    a, n = r['active'], r['sent']
    check(a <= FILES[panel] and a <= n <= 2*a and (not full or n == 2*FILES[panel]),
          where + ': two proposals per file')
    for k, suffix in [('short', 's'), ('single', 'i'), ('normal', 'fp')]:
        f = r['files_' + suffix]
        check(f <= a and f <= r[k] <= 2*f, where + ': files_' + suffix)
        if k != 'normal':
            cap, touch = r['cap_' + suffix], r['touch_' + suffix]
            check(r[k] <= cap <= min(touch, n-r['empty']) and touch <= 5*n-r['normal5']
                  and bool(cap) == bool(touch), where + ': capacity/' + k)
    check(all(r[k+'i'] <= r[k+'s'] for k in ('cap_', 'touch_', 'files_')), where + ': singleton subset')
    if panel not in REAL:
        check(r['empty'] == n and r['files_fp'] == a, where + ': synthetic costs')


def matched(m, obs, edge, where):
    keys(m, ('n', 'mean', 'as_good', 'informative_files'), where)
    one = 2*obs['active'] - obs['sent']
    n, info, good = m['n'], m['informative_files'], m['as_good']
    check(all(type(x) is int for x in (n, info, good)) and n == 2**one and 0 <= info <= one
          and 1 <= good <= n and good % 2**(one-info) == 0, where + ': matched multiplicity')
    # Complement every one-window choice. This gives the same quota, and the
    # midpoint of the observed and complementary totals is the reported mean.
    keys(m['mean'], CORE, where + '.mean')
    alt = {}
    for k, v in m['mean'].items():
        check(type(v) is float and 0 <= v <= edge[k] and (2*v).is_integer(), where + ': mean.' + k)
        alt[k] = int(2*v) - obs[k]
        check(0 <= alt[k] <= edge[k] and abs(alt[k]-obs[k]) <= info*(5 if k == 'normal5' else 1),
              where + ': complement.' + k)
    core(alt, where + '.complement')
    check(alt['sent'] == obs['sent'] and alt['empty'] == alt['normal'] == alt['sent']-alt['short'],
          where + ': matched quota')
    better = (alt['short'] >= obs['short'] and alt['single'] >= obs['single'] and
              alt['normal'] <= obs['normal'] and alt['normal5'] <= obs['normal5'])
    if info:
        repeats = 2**(one-info)
        check((1+better)*repeats <= good <= n-(not better)*repeats, where + ': matched as_good')
    return alt


def followup(panel, original, follow):
    files, old = FILES[panel], original['arms']
    keys(follow, ('checks', 'arms', 'bounds', 'matched'), panel + '.follow')
    expected = dict(files=files, two_controls=files*len(SOURCES))
    if panel == 'PULSE':
        expected.update(bi_hit=original['base']['covered'], seed_legal=0, any_legal_window=1)
    counts(follow['checks'], expected, panel + '.checks')
    check(follow['checks'] == expected, panel + ': control count or PULSE overlap')
    arms = follow['arms']
    keys(arms, FIVE | GATES, panel + '.follow.arms')
    keys(follow['bounds'], GATES | OLD, panel + '.bounds')
    keys(follow['matched'], GATES | OLD if panel in REAL else (), panel + '.matched')
    for src in SOURCES:
        name = src + '/FIVE'
        parent, child = old[src + '/ALL/2'], arms[name]
        score(parent, panel, panel + '.' + src)
        score(child, panel, panel + '.' + name)
        check(all(child[k] == parent[k] for k in WINDOW), panel + '.' + name + ': changed windows')
    e = old[EDGE]
    # In these tables each nonempty EDGE window hits a distinct short event.
    # At most one file has one short and one empty, so rounding the matched
    # mean upward gives the exact best short count at the observed file quotas.
    check(e['empty'] == e['normal'] == e['sent']-e['short'] and 2*e['files_s']-e['short'] <= 1,
          panel + ': EDGE partition')
    for name, bound in follow['bounds'].items():
        where = panel + '.' + name
        r = (old if name in OLD else arms)[name]
        score(r, panel, where, False)
        check(all(r[k] <= e[k] for k in SCORE) and r['empty'] == r['normal'] == r['sent']-r['short']
              and 5*r['sent']-r['normal5'] <= 5*e['sent']-e['normal5'], where + ': EDGE subset')
        best = 0
        if panel in REAL:
            m = follow['matched'][name]
            alt = matched(m, r, e, where)
            best = max(r['short'], alt['short'])
            if name in OLD and name in original['matched']:
                check(m == original['matched'][name], where + ': original matched control')
        total = min(r['sent'], e['short'])
        expected = dict(sent_cap=r['sent'], min_sent_keep_all=e['short'], min_normal_keep_all=0,
                        min_normal5_keep_all=e['normal5']-5*e['empty'], max_short_total=total,
                        max_short_total_keep_long=total, keep_long_feasible=True, max_short_per_file=best)
        keys(bound, expected, where + '.bounds')
        check(all(type(bound[k]) is type(v) and bound[k] == v for k, v in expected.items()),
              where + ': deletion bounds')


def random_mean(table, fields, where):
    mean = table['random_mean']
    keys(mean, fields, where + '.random_mean')
    for k, v in mean.items():
        check(type(v) is float and v == sum(table['arms'][name][k] for name in RANDOM)/len(RANDOM),
              where + ': random_mean.' + k)


def paired(r, d, e, oracle, up, files, limit, where):
    for key, suffix in [('short', 's'), ('single', 'i')]:
        gain, lost = d['gain_'+suffix], d['lost_'+suffix]
        check(0 <= r[key]-gain == e[key]-lost and e[key]+gain <= oracle['union_'+suffix],
              where + ': paired ' + key)
    check(d['gain_i'] <= d['gain_s'] and d['lost_i'] <= d['lost_s'] and
          d['lost_s']-d['lost_i'] <= e['short']-e['single'] and
          d['gain_s']-d['gain_i'] <= oracle['union_s']-oracle['union_i']-e['short']+e['single'],
          where + ': singleton differences')
    check(d['lost_l'] == r['long'] == e['long'] == 0, where + ': long loss')
    # up counts files with more normal centers, not lost events or a net cost.
    delta = r['normal'] - e['normal']
    check(up <= min(files, r['normal']) and up-2*(files-up) <= delta <= limit*up,
          where + ': normal cost increases')
    if limit == 2:
        check(up <= files-e['normal']+e['files_fp'] and up <= r['files_fp'], where + ': normal margins')


def allocations(panel, original, union, budget):
    files = FILES[panel]
    keys(union, ('arms', 'oracle', 'random_mean', 'vs_edge'), panel + '.union')
    keys(budget, ('arms', 'oracle', 'random_mean'), panel + '.budget')
    keys(union['arms'], UNION, panel + '.union.arms')
    keys(union['vs_edge'], UNION, panel + '.union.vs_edge')
    keys(budget['arms'], BUDGET, panel + '.budget.arms')
    e, mem = (original['arms'][k] for k in (EDGE, MEM))
    check(union['arms']['E_ONLY'] == e and union['arms']['M_ONLY'] == mem, panel + ': source controls')
    contrast = original['contrasts'][MEM + ' vs ' + EDGE]
    u, b = union['oracle'], budget['oracle']
    counts(u, 'common_i common_s union_i union_s two_i two_s cost_long_s keep_e_s'.split(), panel + '.union.oracle')
    counts(b, 'fixed free cost keep single'.split(), panel + '.budget.oracle')
    for k, suffix in [('short', 's'), ('single', 'i')]:
        check(u['common_'+suffix] == e[k]-contrast['minus_'+k] == mem[k]-contrast['plus_'+k]
              and u['union_'+suffix] == e[k]+mem[k]-u['common_'+suffix], panel + ': union ' + k)
    check(e['short'] <= u['keep_e_s'] <= u['cost_long_s'] <= u['two_s'] == b['fixed'] <= b['free']
          and u['keep_e_s'] <= b['keep'] <= b['cost'] <= b['free'] <= min(2*files, u['union_s'])
          and u['cost_long_s'] <= b['cost'] and u['two_i'] <= min(u['two_s'], b['single'])
          and b['single'] <= min(b['free'], u['union_i']), panel + ': fixed/free oracle ordering')
    # Receipt-specific equalities, not general properties of a feasible pool.
    check(b['fixed'] == e['short'] and b['keep'] == u['union_s'] and b['single'] == u['union_i'],
          panel + ': reported ceilings')
    for name, r in union['arms'].items():
        where = panel + '.union.' + name
        score(r, panel, where)
        d = union['vs_edge'][name]
        counts(d, PAIRS | {'norm_up'}, where + '.vs_edge')
        paired(r, d, e, u, d['norm_up'], files, 2, where)
        if name == 'E_ONLY':
            check(not any(d.values()), where + ': self contrast')
        if name == 'M_ONLY':
            check(d == dict(gain_s=contrast['plus_short'], lost_s=contrast['minus_short'],
                            gain_i=contrast['plus_single'], lost_i=contrast['minus_single'],
                            lost_l=contrast['minus_long'], norm_up=contrast['normal_up']), where + ': original contrast')
        check(r['short'] <= u['two_s'] and r['single'] <= u['two_i'], where + ': fixed ceiling')
        if not d['norm_up'] and not d['lost_l']:
            check(r['short'] <= u['cost_long_s'] and (d['lost_s'] or r['short'] <= u['keep_e_s']),
                  where + ': fixed cost/retention ceilings')
    for name, r in budget['arms'].items():
        where = panel + '.budget.' + name
        counts(r, ALLOC, where)
        core(r, where)
        q = [r[k] for k in QUOTAS]
        check(sum(q) == files and sum(i*n for i, n in enumerate(q)) == r['sent'] == 2*files,
              where + ': group quota')
        check((name not in ('FIX', 'BASE') or q[2] == files) and (name != 'FLOOR' or not q[0]),
              where + ': fixed/floor quota')
        check(r['files_s'] <= files-q[0] and r['files_s'] <= r['short'] <= 4*r['files_s']
              and r['up'] <= files-q[0], where + ': file counts')
        if name == 'BASE':
            check(all(r[k] == e[k] for k in CORE | {'files_s'}) and not any(r[k] for k in PAIRS | {'up'}),
                  where + ': EDGE baseline')
        if panel not in REAL:
            check(r['empty'] == r['sent'] and r['up'] == q[3]+q[4], where + ': synthetic costs')
        paired(r, r, e, u, r['up'], files, 4, where)
        check(r['short'] <= b['free'] and r['single'] <= b['single'], where + ': floating ceiling')
        if name == 'ROBUST' and panel in REAL:
            check((r['lost_s'], r['lost_i'], r['lost_l'], r['up']) == ROBUST[panel],
                  where + ': old losses and normal-up files')
        if q[2] == files:
            check(r['short'] <= b['fixed'] and r['single'] <= u['two_i'], where + ': fixed ceiling')
        if not r['up']:
            check(r['short'] <= b['cost'] and (r['lost_s'] or r['lost_l'] or r['short'] <= b['keep']),
                  where + ': floating cost/retention ceilings')
    random_mean(union, SCORE, panel + '.union')
    random_mean(budget, ALLOC, panel + '.budget')


def verify(original, follow, union, budget):
    keys(follow, ('paired', 'real_distinct', 'replayed', 'panels'), 'follow')
    for k, v in dict(paired=16, real_distinct=20, replayed=20).items():
        check(type(follow[k]) is int and follow[k] == v, 'follow.' + k)
    for table in (original['panels'], follow['panels'], union, budget):
        keys(table, FILES, 'panels')
    for panel, n in FILES.items():
        src = original['panels'][panel]
        check(src['base']['files'] == n, panel + ': original denominator')
        followup(panel, src, follow['panels'][panel])
        allocations(panel, src, union[panel], budget[panel])


def self_test(raw):
    for name, data in raw.items():
        try:
            decode(name, data + b'\n')
        except ValueError as exc:
            check('SHA-256' in str(exc), 'unexpected digest error')
        else:
            raise ValueError('accepted byte change: ' + name)
    # Bypass the byte check here to exercise the independent arithmetic checks.
    cases = [
        (0, 'panels.MIX10-C.arms.EDGE/ALL/2.sent', 19),
        (1, 'panels.MIX10-C.checks.two_controls', 79),
        (1, 'panels.PULSE.checks.bi_hit', 16),
        (1, 'panels.CLEAN.arms.RAW/FIVE.active', 15),
        (1, 'panels.MIX10-C.arms.AGREE/FIVE.normal5', 66),
        (1, 'panels.MIX10-C.bounds.MEM/NEAR.max_short_per_file', 6),
        (1, 'panels.MIX10-C.matched.MEM/NEAR.n', 0),
        (2, 'SINGLE10-B.oracle.common_s', 2),
        (2, 'MIX10-C.vs_edge.BRUSH.gain_s', 2),
        (2, 'MIX10-C.random_mean.normal5', 0.0),
        (2, 'CLEAN.arms.R19.sent', True),
        (3, 'SINGLE10-B.oracle.fixed', 11),
        (3, 'MIX10-C.oracle.free', 12),
        (3, 'MIX10-C.arms.GEO.quota0', 10),
        (3, 'SINGLE10-B.arms.ROBUST.lost_s', 0),
        (3, 'MIX10-C.arms.ROBUST.lost_l', 1),
        (3, 'MIX10-C.arms.ROBUST.up', 0),
        (3, 'SINGLE10-B.arms.ROBUST.up', 1),
        (3, 'CLEAN.arms.GEO.up', 0),
        (3, 'SINGLE10-B.random_mean.lost_i', -1.0),
    ]
    for index, path, value in cases:
        tables = [json.loads(data) for data in raw.values()]
        node = tables[index]
        *parts, key = path.split('.')
        for part in parts:
            node = node[part]
        node[key] = value
        try:
            verify(*tables)
        except ValueError:
            continue
        raise ValueError('accepted semantic change: ' + path)
    print(f'PASS self-test: rejected {len(raw)} byte changes and {len(cases)} semantic changes in memory')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path(__file__).with_name('received'))
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    raw, tables = {}, []
    for name in PINS:
        path = args.directory / name
        check(not path.is_symlink() and path.is_file(), name + ': expected a regular public file')
        raw[name] = path.read_bytes()
        tables.append(decode(name, raw[name]))
    verify(*tables)
    if args.self_test:
        self_test(raw)
    for name, digest in PINS.items():
        print(f'PASS {name} SHA-256 {digest}')
    _, follow, union, budget = tables
    for panel, files in FILES.items():
        b = budget[panel]['oracle']
        r = budget[panel]['arms']['ROBUST']
        print(f"{panel}: {files} files, {2*files} proposals; follow two_controls={follow['panels'][panel]['checks']['two_controls']}; "
              f"short fixed/free/cost/keep={b['fixed']}/{b['free']}/{b['cost']}/{b['keep']}; "
              f"random short fixed/free={union[panel]['random_mean']['short']}/{budget[panel]['random_mean']['short']}")
        print(f"  ROBUST short={r['short']} (+{r['gain_s']}/-{r['lost_s']}), single={r['single']} "
              f"(+{r['gain_i']}/-{r['lost_i']}), lost_long={r['lost_l']}; "
              f"normal={r['normal']}, normal5={r['normal5']}, normal_up_files={r['up']}")
    print('Scope: public aggregates only; no per-file replay or independent oracle reconstruction.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f'FAIL: {exc}')
