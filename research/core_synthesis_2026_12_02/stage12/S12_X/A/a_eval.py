"""CPU: per-(series, arm) metrics for workstream A -> a_events.csv, a_geom.csv, a_per1.json.
Also builds A7 fusion arms (prefix-calibrated; components keep B0). Pool <= 6 workers."""
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import xlib as L
import evalx as E

OUT = L.X/'A/out'
FUSE = {'F_B0+C15': ['A0', 'C15_Srel'], 'F_B0+C5': ['A0', 'C5_Srel'], 'F_B0+C3': ['A0', 'C3_Srel'],
        'F_B0+C60': ['A0', 'C60_Srel'], 'F_B0+ALL': ['A0', 'C15_Srel', 'C5_Srel', 'C3_Srel', 'C60_Srel']}


def resolve(plan, name):
    for n, a in plan['arms'].items():
        if n == name or name in a['alias']:
            return n
    return None


def calib(s, cut):
    """Robust prefix calibration: (s - median)/IQR over finite prefix points."""
    p = s[:cut][np.isfinite(s[:cut])]
    med = np.median(p)
    iqr = np.subtract(*np.quantile(p, [.75, .25]))
    return (s-med)/(iqr if iqr > 0 else (p.std() or 1.))


def task(args):
    sid, name = args
    r = {row['id']: row for row in L.rows()}[sid]
    x, y = L.load(sid)
    cut = int(r['train_end'])
    od = OUT/L.key(sid)
    plan = json.loads((od/'plan.json').read_text())
    row = dict(id=sid, layer=r['layer'], P0=int(r['P0']), cls=r['cls'], arm=name)
    if name in FUSE:
        comps = [resolve(plan, c) for c in FUSE[name]]
        ok = []
        for c in comps:
            if c is not None:
                with np.load(od/f'{c}.npz') as f:
                    ok.append(json.loads(str(f['stats']))['legal_test']['lt3'] == 0)
            else:
                ok.append(False)
        if name == 'F_B0+ALL':          # drop contract-unusable components (documented)
            comps = [c for c, k in zip(comps, ok) if k]
        elif not all(ok):
            return []
        z = []
        for c in comps:
            with np.load(od/f'{c}.npz') as f:
                z.append(calib(f['points'].astype(np.float64), cut))
        z = np.stack(z)
        out = []
        for how in ('mean', 'max'):
            s = z.mean(0) if how == 'mean' else z.max(0)
            fr = dict(row, arm=f'{name}/{how}', W=None, S=None, components='+'.join(comps), usable=1, usable_ref=1)
            fr.update(E.all_metrics(s, y, x, cut, None, None))
            out.append(fr)
        return out
    real = resolve(plan, name)
    if real is None:
        return []
    with np.load(od/f'{real}.npz') as f:
        s = f['points'].astype(np.float64)
        st = json.loads(str(f['stats']))
    row.update(real=real, W=st['W'], S=st['S'], offset=st['offset'], kind=st['kind'], usable=1,
               n_views=st['n_views'], n_refs=st['n_refs'], coverage_test=st['coverage_test'],
               legal_test_p05=st['legal_test']['frac'].get('p05'), legal_test_p50=st['legal_test']['frac'].get('p50'),
               legal_test_lt3=st['legal_test']['lt3'], legal_test_zero=st['legal_test']['zero'],
               usable_ref=int(st['legal_test']['lt3'] == 0), b0_store_err=st.get('b0_store_err'),
               explicit_vs_official=st.get('explicit_vs_official_covered_maxdiff'), gpu_seconds=st['pcw_seconds']+st['knn_seconds'])
    if not row['usable_ref']:
        return [row]
    if st['kind'] == 'per1':
        p1 = L.X/'A/per1'/L.key(sid)/'PER1.npy'
        if p1.exists():
            ref = np.load(p1).astype(np.float64)
            row['per1_lab_maxdiff'] = float(np.max(np.abs(s[cut:]-ref)))
            m = E.all_metrics(np.r_[s[:cut], ref], y, x, cut, st['W'], st['S'],stop=len(y))
            row['per1_replay_full_vus'] = E.official(s[cut:], y[cut:], x[cut:])['VUS']
            row.update({'per1_lab_'+k: m[k] for k in ('VUS', 'AUC', 'pct', 'hit', 'ath', 'nat_hit')})
    row.update(E.all_metrics(s, y, x, cut, st['W'], st['S'],stop=int(len(y)//60*60) if st['kind']!='per1' else int(np.load(od/f'{real}.npz')['starts'][-1]+st['W'])))
    if name == 'A0':
        E.check_against_s7(s, y, cut, row['hit'])
    return [row]


def main():
    names, done = set(), []
    for r in L.rows():
        od = OUT/L.key(r['id'])
        if not (od/'plan.json').exists():
            continue
        plan = json.loads((od/'plan.json').read_text())
        if not all((od/f'{n}.npz').exists() for n in plan['arms']):
            print('incomplete', r['id'])
            continue
        done.append(r)
        for n, a in plan['arms'].items():
            names.update([n, *a['alias']])
    names = sorted(names)+list(FUSE)
    jobs = [(r['id'], n) for r in sorted(done, key=lambda r: -int(r['T'])) for n in names]
    with Pool(int(sys.argv[1]) if sys.argv[1:] else 6) as pool:
        rows = [x for out in pool.imap_unordered(task, jobs) for x in out if x.get('usable')]
    rows.sort(key=lambda r: (r['id'], r['arm']))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open('a_events.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print('rows', len(rows))


if __name__ == '__main__':
    main()
