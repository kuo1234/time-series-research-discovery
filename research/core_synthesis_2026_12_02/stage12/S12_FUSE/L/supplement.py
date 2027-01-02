"""Post-review exploratory analyses, separate from the preregistered outputs."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from common import bs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def grouped(values):
    return np.array([np.mean(values[g]) for g in sorted(values)])


def analyse():
    with (ROOT/'S12_PERIOD/series.csv').open() as f:
        cuts = {r['id']: int(r['train_end']) for r in csv.DictReader(f)}
    with (ROOT/'S12_X/pooling/alerts.jsonl').open() as f:
        events = {sid: ev for sid, ev, _ in map(json.loads, f)}
    systems = defaultdict(dict)
    with (HERE/'series.csv').open() as f:
        for r in csv.DictReader(f):
            systems[r['system']][r['id']] = r
    base = systems['FIX240']
    removed = {r['group'] for sid, r in base.items()
               if sid.startswith(('TSBADU::797_', 'TSBADU::806_'))}
    assert len(removed) == 2
    coverage = {'main': Counter(), 'all': Counter()}
    deltas = defaultdict(lambda: defaultdict(list))
    retention = defaultdict(Counter)
    strata = defaultdict(Counter)
    changes = {}
    for sid, b in base.items():
        f, m = systems['PERk/mean'][sid], systems['PERk/max'][sid]
        g, n = b['group'], len(b['hits'])
        assert n == len(events[sid]) and f['second'] == m['second']
        if not n:
            continue
        # Consecutive 240/60 candidates overlap, so their union has no holes.
        stop = int(b['T'])//60*60 - cuts[sid]
        end = (stop-240)//60*60 + 240
        assert stop >= 240
        reachable = sum(a < end for a, _ in events[sid])
        for scope in ('all', 'main') if b['E'] == '0' else ('all',):
            coverage[scope].update(events=n, covered=reachable, affected=int(reachable<n),
                                   lost=int(not reachable))
        diff = f['hits'].count('1') - b['hits'].count('1')
        if g not in removed:
            deltas['minus_two'][g].append(diff/n)
        if b['E'] != '0':
            continue
        deltas['main'][g].append(diff/n)
        if reachable:
            deltas['covered'][g].append(diff/reachable)
        for metric in ('AUC-PR', 'VUS-PR'):
            deltas[metric][g].append(float(f[metric])-float(b[metric]))
        gain = loss = 0
        bits = zip(b['hits'], f['second'], f['hits'], m['hits'], events[sid], strict=True)
        for x, y, avg, mx, (a, _) in bits:
            assert a < end or x+y+avg+mx == '0000'
            retention[x+y].update(n=1, mean=int(avg), maximum=int(mx))
            gain += x+avg == '01'
            loss += x+avg == '10'
        changes[sid] = dict(events=n, gain=gain, loss=loss)
        strata['single' if n == 1 else 'multi'].update(n=1, gain=gain, loss=loss)
    main = grouped(deltas.pop('main'))
    saved = json.loads((HERE/'bootstrap.json').read_text())
    assert np.array_equal(bs(main), saved['main/PERk/mean'])
    top = max(changes, key=lambda sid: changes[sid]['gain'])
    return dict(coverage=coverage, retention=retention, strata=strata,
                largest=dict(id=top, **changes[top]),
                groups=[int((main > 0).sum()), int((main < 0).sum()), int((main == 0).sum())],
                intervals={name: bs(grouped(v)).tolist() for name, v in deltas.items()})


if __name__ == '__main__':
    (HERE/'supplement.json').write_text(json.dumps(analyse(), indent=2)+'\n')
