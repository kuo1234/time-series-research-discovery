"""Input preflight for the full run (no B0 input, no outputs of any detector).

For every one of the 559 series: event count in the test segment computed from the labels
(never from the file name or family), P0 status, label/value sanity. Writes preflight.csv
and preflight.json.
"""
import json
from collections import Counter
import numpy as np
from profile_cpu import cohort, events, load
from freeze import write


def source(sid):
    return 'UCR2021' if sid.startswith('UCR2021::') else 'TSBADU'


if __name__ == '__main__':
    rows = []
    for r in sorted(cohort(), key=lambda r: r['id']):
        x, y = load(r['id'])
        cut = int(r['train_end'])
        ev = events(y, cut)
        n = len(ev)
        rows.append(dict(
            id=r['id'], group_id=r['group_id'], family=r['family'], source=source(r['id']),
            T=len(x), train_end=cut, test_points=len(x) - cut, P0=r['P0'], reliable=r['reliable'],
            P0_empty=int(r['P0'] == ''), n_events=n,
            stratum=('NO_EVENT' if n == 0 else
                     ('UCR' if source(r['id']) == 'UCR2021' else 'TSB-SINGLE') if n == 1 else 'MULTI'),
            train_label_points=int(y[:cut].sum()),
            event_crosses_cut=int(cut > 0 and y[cut - 1] == 1 and y[cut] == 1),
            labels_binary=int(set(np.unique(y)) <= {0, 1}), finite=int(np.isfinite(x).all()),
            test_lt_240=int(len(x) - cut < 240)))
    write('preflight.csv', rows)
    c = Counter((r['source'], r['stratum']) for r in rows)
    summary = dict(
        series=len(rows),
        no_test_event=[r['id'] for r in rows if r['n_events'] == 0],
        P0_empty=[r['id'] for r in rows if r['P0_empty']],
        P0_empty_but_reliable=[r['id'] for r in rows if r['P0_empty'] and r['reliable'] == '1'],
        unreliable=sum(r['reliable'] == '0' for r in rows),
        by_source_stratum={f'{a}/{b}': v for (a, b), v in sorted(c.items())},
        single=sum(r['n_events'] == 1 for r in rows),
        multi=sum(r['n_events'] >= 2 for r in rows),
        multi_events=sum(r['n_events'] for r in rows if r['n_events'] >= 2),
        ucr_not_single=[r['id'] for r in rows if r['source'] == 'UCR2021' and r['n_events'] != 1],
        train_labels=[r['id'] for r in rows if r['train_label_points']],
        event_crosses_cut=[r['id'] for r in rows if r['event_crosses_cut']],
        non_binary=[r['id'] for r in rows if not r['labels_binary']],
        non_finite=[r['id'] for r in rows if not r['finite']],
        test_lt_240=[r['id'] for r in rows if r['test_lt_240']])
    json.dump(summary, open('preflight.json', 'w'), indent=1)
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 15 else f'{len(v)} ids')
                      for k, v in summary.items()}, indent=1))
