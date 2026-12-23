"""CPU audit: replay just the decision layer; all sample coordinates are absolute."""
import csv
import json
import numpy as np
from eval2 import art, root, W, STEP, NMS, points, wmean, fusions, nms, prefix_theta


def emit(name, rows):
    with (root/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit():
    data = json.loads((root/'results.json').read_text())['real']
    decisions, live = [], []
    assert len(data) == 11
    for sid, row in data.items():
        d = dict(np.load(art/f'{sid}.npz'))
        j = row['meta']
        a, b = row['event']
        lo, hi = j['lo'], j['hi']
        assert [lo, hi] == j['v1_region']
        starts = np.arange(j['cut'], hi-W+1, STEP)
        starts = starts[starts >= lo]
        ov = (starts <= b) & (starts+W > a)
        assert (len(starts), ov.sum()) == (row['N'], row['n_overlap'])
        base = wmean(d['B0'].astype(float), starts-lo)
        order = np.lexsort((starts, -base))
        for tag in ('a0', 'sh'):
            legal = j['legal_'+tag]
            assert legal['C0s'] == legal['C1s'] == legal['C2s']
            edges = d['e_'+tag]
            key = 'C1s_'+tag
            c = row['arms'][key]
            s, pub = points(d[key], edges, lo, hi)
            ready = pub[starts-lo+W-1]
            assert np.all(ready >= starts+W-1)
            ws = wmean(s, starts-lo)
            theta = prefix_theta(d[key], edges, j['r_'+tag])
            assert theta == c['theta']
            chosen = []
            if theta is not None:
                for i in np.flatnonzero(ws > theta):
                    if not chosen or starts[i]-starts[chosen[-1]] >= NMS:
                        chosen.append(i)
                assert sum(not ov[i] for i in chosen) == c['online']['normal_alarms']
                first = next((int(ready[i]) for i in chosen if ov[i]), None)
                assert (None if first is None else first-a) == c['online']['release_minus_a']
            else:
                assert c['online'] is None
                first = None
            live.append(dict(id=sid, anchor=tag, a=a, b_inclusive=b, theta=theta,
                first_overlap_publish=first, in_event=int(first is not None and first <= b)
                if theta is not None else None,
                nonoverlap_alarms=sum(not ov[i] for i in chosen) if theta is not None else None,
                outside_event_releases=sum(not a <= ready[i] <= b for i in chosen)
                if theta is not None else None,
                start_publish=' '.join(f'{starts[i]}:{ready[i]}' for i in chosen)))
            fused = fusions(base, ws, starts)
            for p in ('0.01', '0.05'):
                k = row['K'][p]
                metric = 'off'+str(int(float(p)*100))
                ref = row['arms']['B0'][metric]
                for method, ranking in [('B0', order), ('C1s', np.lexsort((starts, -ws))),
                                        ('max', fused['max']), ('sum', fused['sum'])]:
                    pick = nms(ranking, starts, k)
                    hit = pick[ov[pick]]
                    assert len(pick) == k
                    m = (ref if method == 'B0' else c[metric] if method == 'C1s'
                         else row['fused'][f'B0+C1s_{method}_{tag}'][metric])
                    assert bool(len(hit)) == bool(m['hit'])
                    assert int((~ov[pick]).sum()) == m['fa_windows']
                    # B0 requires full-series fitting. Even C-only top-K is retrospective.
                    available = ready if method == 'C1s' else np.full(len(ws), j['T']-1)
                    decisions.append(dict(id=sid, anchor=tag, proportion=p, method=method,
                        a=a, b_inclusive=b, N=len(starts), overlap=int(ov.sum()), K=k,
                        uniform_one=float(ov.mean()), uniform_K=row['random'][p][0],
                        random_NMS=row['random'][p][1], hit=m['hit'],
                        delta_B0=m['hit']-ref['hit'], normal_windows=m['fa_windows'],
                        normal_points=m['normal_points'], first_overlap_score_ready=
                        int(available[hit].min()) if len(hit) else None,
                        offline_rank_ready=int(available.max()),
                        selected_starts=' '.join(map(str, starts[pick]))))
    emit('decisions.csv', decisions)
    emit('online.csv', live)


if __name__ == '__main__':
    audit()
