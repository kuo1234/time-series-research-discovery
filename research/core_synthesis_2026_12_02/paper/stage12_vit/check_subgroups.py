"""Rebuild the U279 extracts and figures from the sealed second release (standard library)."""
import argparse
import csv
from decimal import Decimal
from io import StringIO
from math import isclose
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # trusted checkout only, including under python -I
from check_tables import DIGESTS, one, read, require
from subgroup_figures import composition, intervals

PANELS = ('Old129', 'REST150', 'U279')
A, C = 'DONLY_RAW', 'DONLY_LOCK2'
EVENTS = {'S': 'S', 'one': 'single', 'long': 'long', 'pair': 'pairs', 'normal': 'T'}
COMPARISONS = [
    ('NONE_VUS-PR', 'N0', 'M2'), ('NONE_VUS-PR', 'M2', 'W2_L4'),
    *[(f'{sm}_F1_{op}', 'M2', 'N0') for sm in ('Bi', 'CAP240') for op in ('fixed', 'max')],
    *[('loc_' + metric, A, C) for metric in EVENTS],
]


def encode(rows):
    buf = StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def paired_row(r):
    # The archive stores N0 minus M2 for F1, but M2 minus N0 for ranking.
    reverse = r['right'] == 'N0'
    left, right = ('right', 'left') if reverse else ('left', 'right')
    delta, low, high = [Decimal(r[k]) for k in ('delta', 'lower', 'upper')]
    if reverse:
        delta, low, high = -delta, -high, -low
    ref, cand = r[left + '_value'], r[right + '_value']
    require(isclose(float(cand) - float(ref), float(delta), abs_tol=1e-12), r)
    require(low <= high, r)
    return dict(panel=r['panel'], endpoint=r['endpoint'], reference=r[left], candidate=r[right],
                files=r['files'], groups=r['groups'], reference_value=ref, candidate_value=cand,
                delta=delta, lower=low, upper=high, denominator=r['denominator'],
                valid=r['valid'], archive_left=r['left'], archive_right=r['right'],
                archive_status=r['status'])


def check_table(groups):
    text = (HERE / 'SUBGROUP_RESULTS.md').read_text(encoding='utf-8')
    actual = [line for line in text.splitlines() if line.startswith('|')][2:]
    expected = []
    for panel, g in groups.items():
        def transition(field):
            return f"{g[A+'_'+field]:,} → {g[C+'_'+field]:,}"
        cells = [panel, f"{g[A+'_slots']:,}", transition('S'), f"{g['w1new']:,}／{g['w1lost']:,}",
                 transition('one'), transition('long'), transition('pair'), transition('normal')]
        expected.append('|' + '|'.join(cells) + '|')
    require(actual == expected, 'Table 4 differs from the sealed counts')


def extract(path):
    roster, counts, pairs, effects = read(path, DIGESTS[1], [
        'roster.csv', 'stats/counts.csv', 'stats/paired.csv', 'stats/effects.csv'])
    members = {p: {r['key'] for r in roster if r['split'] == 'REAL' and p in r['panel'].split('|')}
               for p in PANELS}
    old, rest, full = (members[p] for p in PANELS)
    require(old.isdisjoint(rest) and old | rest == full, 'Expected U279 partition')
    groups, contrasts, sources = {}, [], []
    for panel in PANELS:
        c = one(counts, panel=panel)
        keys = ['T', 'S', 'single', 'long', 'pairs', 'w1new', 'w1lost', 'w1delta']
        keys += [f'{arm}_{field}' for arm in (A, C) for field in (*EVENTS, 'slots', 'repeat')]
        row = {k: int(c[k]) for k in keys}
        row['files'] = len(members[panel])
        groups[panel] = row
        require(row['w1new'] - row['w1lost'] == row['w1delta'] == row[C+'_S'] - row[A+'_S'], panel)
        for arm in (A, C):
            total = sum(row[f'{arm}_{k}'] for k in ('S', 'long', 'normal', 'repeat'))
            require(total == row[arm+'_slots'] == row[A+'_slots'], (panel, arm))
        for endpoint, left, right in COMPARISONS:
            r = one(pairs, panel=panel, endpoint=endpoint, left=left, right=right)
            require(int(r['files']) == row['files'], panel)
            contrasts.append(paired_row(r))
            if not endpoint.startswith('loc_'):
                continue
            field = endpoint[4:]
            den = row[EVENTS[field]]
            require(float(r['denominator']) == den, (panel, endpoint))
            cells = [s for s in effects if s['panel'] == panel and s['endpoint'] == endpoint
                     and s['left'] == A and s['right'] == C]
            require(len({s['source'] for s in cells}) == len(cells) == int(r['groups']), endpoint)
            require(sum(float(s['denominator']) for s in cells) == den, endpoint)
            for side, arm in [('left', A), ('right', C)]:
                hits = row[arm+'_'+field]
                require(sum(float(s[side+'_sum']) for s in cells) == hits, (panel, field, side))
                require(isclose(hits / den, float(r[side+'_value']), abs_tol=1e-12), endpoint)
            sources.extend(cells)
    for k, value in groups['U279'].items():
        require(value == groups['Old129'][k] + groups['REST150'][k], k)
    check_table(groups)
    # Only additive counts may be combined. Never pool F1, confidence limits or valid draws.
    return {
        'tables/u279_counts.csv': encode([dict(panel=p, **r) for p, r in groups.items()]),
        'tables/u279_paired.csv': encode(contrasts),
        'tables/u279_sources.csv': encode(sources),
        'figures/u279_mix.svg': composition(groups),
        'figures/u279_intervals.svg': intervals(contrasts, PANELS),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('second', type=Path)
    parser.add_argument('--output', type=Path, help='Write to a NEW directory instead of comparing')
    args = parser.parse_args()
    contents = extract(args.second)
    if args.output:
        args.output.mkdir()
    for name, value in contents.items():
        data = value.encode('utf-8')
        if args.output:
            dst = args.output / name
            dst.parent.mkdir(exist_ok=True)
            dst.write_bytes(data)
        else:
            require((HERE / name).read_bytes() == data, 'Changed extract: ' + name)
        print(name, 'OK')
