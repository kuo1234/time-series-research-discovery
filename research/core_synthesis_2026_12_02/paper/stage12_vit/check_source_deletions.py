"""Validate public VP2 counts and remove one named source at a time. Python 3.10+."""
import argparse
import csv
from decimal import Decimal
from fractions import Fraction
import io
from pathlib import Path

TABLES = Path(__file__).resolve().parent / 'tables'
REPORT = 'u279_leave_one_source_out.csv'
A, C = 'DONLY_RAW', 'DONLY_LOCK2'
OLD, REST, FULL = PANELS = ('Old129', 'REST150', 'U279')
DEN = {'S': 'S', 'one': 'single', 'pair': 'pairs', 'long': 'long', 'normal': 'T'}
HEADER = ('panel', 'endpoint', 'scope', 'removed_source', 'sources_left', 'positive_den_sources',
          'A_hits', 'C_hits', 'denominator', 'net_C_minus_A', 'delta_pp', 'status')


def require(ok, where):
    if not ok:
        raise ValueError(str(where))


def read(name):
    with (TABLES / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def count(value):
    n = Decimal(value)
    require(n.is_finite() and n >= 0 and n == int(n), ('expected a count', value))
    return int(n)


def same_rate(text, numerator, denominator, where):
    if not denominator:
        require(text == 'NA', (where, 'undefined rate must be NA'))
    else:
        require(abs(Fraction(text) - Fraction(numerator, denominator)) <= Fraction(1, 10**12),
                (where, 'rate', text, numerator, denominator))


def check_panels(rows):
    totals = {}
    fields = {'files', 'T', 'S', 'single', 'long', 'pairs', 'w1new', 'w1lost', 'w1delta'}
    fields.update(f'{arm}_{k}' for arm in (A, C) for k in (*DEN, 'slots', 'repeat'))
    for r in rows:
        panel = r['panel']
        require(panel not in totals and set(r) == fields | {'panel'}, ('panel or fields', panel))
        t = {k: count(r[k]) for k in fields if k != 'w1delta'}
        t['w1delta'] = int(r['w1delta'])
        totals[panel] = t
        require(t['single'] <= t['S'] and t['pairs'] <= t['S'], (panel, 'event counts'))
        require(t['w1new'] - t['w1lost'] == t['w1delta'] == t[C+'_S'] - t[A+'_S'],
                (panel, 'short net'))
        require(t['w1new'] <= t['S'] - t[A+'_S'] and t['w1lost'] <= t[A+'_S'],
                (panel, 'short gains and losses'))
        for arm in (A, C):
            # Singletons are included in short hits. Pairs are not slots.
            used = sum(t[arm+'_'+k] for k in ('S', 'long', 'normal', 'repeat'))
            require(used == t[arm+'_slots'] == t[A+'_slots'], (panel, arm, 'slots'))
    require(set(totals) == set(PANELS), 'Panel coverage')
    for k in fields:
        require(totals[OLD][k] + totals[REST][k] == totals[FULL][k], ('panel addition', k))
    return totals


def sum_counts(rows):
    # (A hits, C hits, denominator), all integer additive quantities.
    a = c = d = 0
    for left, right, den in rows:
        a += left
        c += right
        d += den
    return a, c, d


def check_sources(totals, source_rows, paired_rows):
    sources = {(p, k): {} for p in PANELS for k in DEN}
    paired = {}
    for r in paired_rows:
        if not r['endpoint'].startswith('loc_'):
            continue  # F1 and VUS-PR are outside the additive checks.
        key = r['panel'], r['endpoint'][4:]
        require(key not in paired and (r['reference'], r['candidate']) == (A, C), key)
        paired[key] = r
    require(paired.keys() == sources.keys(), 'Paired endpoint coverage')
    for r in source_rows:
        p, name = r['panel'], r['source']
        key = (p, r['endpoint'].removeprefix('loc_'))
        group = sources[key]
        require(name and name not in group and r['endpoint'].startswith('loc_')
                and (r['left'], r['right']) == (A, C), ('source key or arms', key, name))
        a, c, d = (count(r[k]) for k in ('left_sum', 'right_sum', 'denominator'))
        require(max(a, c) <= d, (key, name, 'hits above denominator'))
        same_rate(r['delta'], c - a, d, (key, name))
        group[name] = a, c, d
    for (p, k), group in sources.items():
        t, r = totals[p], paired[p, k]
        require(group.keys() == sources[p, 'S'].keys() and len(group) == count(r['groups']),
                (p, k, 'missing or extraneous source'))
        a, c, d = sum_counts(group.values())
        require((a, c, d) == (t[A+'_'+k], t[C+'_'+k], t[DEN[k]]), (p, k, 'panel counts'))
        require(count(r['denominator']) == d and count(r['files']) == t['files'],
                (p, k, 'paired denominator'))
        for field, n in [('reference_value', a), ('candidate_value', c), ('delta', c - a)]:
            same_rate(r[field], n, d, (p, k, field))
        if k == 'one':
            for name, cell in group.items():
                require(all(x <= y for x, y in zip(cell, sources[p, 'S'][name])),
                        (p, name, 'singletons outside short'))
    for k in DEN:
        old, rest, full = (sources[p, k] for p in PANELS)
        require(full.keys() == old.keys() | rest.keys(), ('source union', k))
        for name, cell in full.items():
            # A source present in both subsets is one deletion in U279.
            require(cell == sum_counts(part[name] for part in (old, rest) if name in part),
                    ('source addition', k, name))
    return sources


def deletions(sources):
    for panel in PANELS:
        for k in ('one', 'pair'):
            group = sources[panel, k]
            for omitted in [None, *sorted(group)]:
                remaining = [cell for name, cell in group.items() if name != omitted]
                a, c, den = sum_counts(remaining)
                support = sum(x[2] > 0 for x in remaining)
                status = 'NO_DENOMINATOR' if not den else 'ONE_SOURCE' if support == 1 else 'DEFINED'
                # A zero count with a positive denominator remains a legitimate observed zero.
                net = c - a if den else 'NA'
                pp = f'{100 * (c - a) / den:.9f}' if den else 'NA'
                yield (panel, 'loc_'+k, 'full' if omitted is None else 'omit', omitted or '',
                       len(remaining), support, a, c, den, net, pp, status)


def render():
    totals = check_panels(read('u279_counts.csv'))
    src = check_sources(totals, read('u279_sources.csv'), read('u279_paired.csv'))
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(HEADER)
    rows = list(deletions(src))
    writer.writerows(rows)
    print(f'{len(totals[FULL])} additive panel fields, {sum(map(len, src.values()))} source rows, '
          f'{sum(r[2] == "omit" for r in rows)} deletions OK')
    for r in rows:
        if r[-1] == 'NO_DENOMINATOR':
            print(f'{r[0]} {r[1]} without {r[3]}: no denominator, net and rate NA')
    return buf.getvalue().encode('utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write a new CSV instead of checking the paper copy')
    args = parser.parse_args()
    data = render()
    if args.output:
        with args.output.open('xb') as f:
            f.write(data)
    else:
        require(data == (TABLES / REPORT).read_bytes(), 'Unexpected report contents')
        print(f'{REPORT} OK')
