"""Rebuild nested LOGO and paired bootstrap from CSV with Python stdlib."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
ARMS = [f'{q}/4:{s}' for q in range(3) for s in ('W6', 'L6B0', 'L12OM', 'B0_max')]
BASE = ARMS[0]


def read(name):
    with (HERE/name).open(newline='') as f:
        return list(csv.DictReader(f))


def bootstrap(groups, mode):
    # Resample sources, carrying the same multiplicity for all IDs in a source.
    rng = random.Random(202712161000)
    keys = sorted(groups)
    den = [len(groups[g]) if mode in ('ID', 'SHA') else 1 for g in keys]
    nums = [fmean(groups[g])*n for g, n in zip(keys, den)]
    draws = []
    for _ in range(10000):
        sample = rng.choices(range(len(keys)), k=len(keys))
        draws.append(sum(map(nums.__getitem__, sample))/sum(map(den.__getitem__, sample)))
    draws.sort()
    return sum(nums)/sum(den), .025*draws[249]+.975*draws[250], .975*draws[9749]+.025*draws[9750]


def render():
    meta = {a['id']: a for a in read('index.csv')}
    series = {(a['id'], a['system']): a for a in read('series.csv')}
    rows = {(a['id'], a['arm']): a for a in read('arms.csv')}
    groups = {s: a['group'] for s, a in meta.items()}
    source = set(groups.values())
    assert len(meta) == 559 and len(source) == 226 and len(series) == 3913 and len(rows) == 6708
    counts = Counter(groups[s] for s in meta if meta[s]['E'] == '1')
    g2 = sorted(counts, key=lambda g: (-counts[g], g))[1]
    assert counts[g2] == 25
    for s, a in meta.items():
        b = series[s, 'B0']
        assert int(rows[s, BASE]['early']) == int(b['event_hits'])
        for arm in ARMS:
            item = rows[s, arm]
            starts = sorted(json.loads(item['starts']))
            assert len(starts) == int(b['K']) == int(item['K'])
            assert all(j-i >= 120 for i, j in zip(starts, starts[1:]))
            assert all(0 <= t-int(a['train_end']) < 60*int(a['candidates']) and
                       (t-int(a['train_end'])) % 60 == 0 for t in starts)
            assert item['events'] == b['events']
    eventful = [s for s in meta if int(rows[s, BASE]['events'])]

    def delta(s, arm, field='early'):
        a, b = rows[s, arm], rows[s, BASE]
        return 100*(int(a[field])-int(b[field]))/int(b['events'])

    def grouped(ids, choices, mode, field='early'):
        values = defaultdict(list)
        for s in ids:
            key = meta[s]['input_sha'] if mode == 'SHA' else s
            values[key].append((groups[s], delta(s, choices[s], field)))
        by_group = defaultdict(list)
        for items in values.values():
            gs = {g for g, _ in items}
            assert len(gs) == 1
            by_group[items[0][0]].append(fmean(d for _, d in items))
        return by_group

    fixed = {arm: dict.fromkeys(meta, arm) for arm in ARMS}
    folds = {a: {g: fmean(ds) for g, ds in grouped(eventful, ch, 'group').items()}
             for a, ch in fixed.items()}
    # No fitted parameters in a fixed arm: its validation score depends only on that fold.
    selected = {g: max(ARMS, key=lambda arm: fmean(d for h, d in folds[arm].items() if h != g))
                for g in sorted(source)}
    nested = {s: selected[groups[s]] for s in meta}
    strata = sorted({a['stratum'] for a in meta.values()})
    assert len(strata) == 3
    modes = ['group', 'ID', 'SHA', 'E0', 'no-g2'] + strata
    out = ['# 已曝光資料上的探索｜召回差 pp，來源組 95% 區間', '',
           '外折選擇：'+str(dict(Counter(selected.values()))), '',
           '|設定|版本|組|單位|取早 Δ [95%]|取晚 Δ|不利 Δ|各自逐條最低 Δ|正常窗|p99 點|段|平均段長|',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm, choices in {'LOGO': nested, **fixed}.items():
        for mode in modes:
            subset = [s for s, a in meta.items() if (mode != 'E0' or a['E'] == '0')
                      and (mode != 'no-g2' or groups[s] != g2)
                      and (mode not in strata or a['stratum'] == mode)]
            ids = [s for s in subset if s in eventful]
            by = grouped(ids, choices, mode)
            mean, lo, hi = bootstrap(by, mode)
            ties = []
            for field in ('late', 'adverse', 'minimum'):
                values = grouped(ids, choices, mode, field).values()
                ties.append(fmean(d for ds in values for d in ds) if mode in ('ID', 'SHA')
                            else fmean(map(fmean, values)))
            burden = [sum(int(rows[s, choices[s]][m]) for s in subset)
                      for m in ('normal', 'points', 'segments')]
            normal, points, segments = burden
            out.append(f'|{arm}|{mode}|{len(by)}|{sum(map(len, by.values()))}|'
                       f'{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]|'
                       + ''.join(f'{v:+.3f}|' for v in ties)
                       + f'{normal}|{points}|{segments}|{points/segments:.2f}|')
    return '\n'.join(out)+'\n', ''.join(f'{g},{a}\n' for g, a in selected.items())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    text, choices = render()
    for name, data in [('tables.md', text), ('folds.csv', 'group,arm\n'+choices)]:
        if args.check:
            if (HERE/name).read_text() != data:
                raise SystemExit(name+' differs')
        else:
            (HERE/name).write_text(data)
    print('TABLES_MATCH' if args.check else 'TABLES_WRITTEN')
