"""CPU: per-(series, representation, arm) metrics for workstream B -> b_events.csv, b_stats.json.
usage: b_eval.py [workers<=6]"""
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'A'))
import xlib as L               # noqa: E402
import evalx as E              # noqa: E402
from a_eval import calib       # noqa: E402

OUT = L.X/'B/out_v2'


def add_fusions(pts, cut):
    zb = calib(pts['B0'], cut)
    zp = calib(pts['PH10'], cut)
    pts['B0+PH10/mean'] = (zb+zp)/2
    pts['B0+PH10/resid'] = zb+np.maximum(0, calib(pts['PH10']-pts['B0'], cut))
    for o in ('OM-FIX', 'ORD-FIX'):       # B0 always kept (Codex review priority 2)
        zo = calib(pts[o], cut)
        pts[f'B0+{o}/mean'] = (zb+zo)/2
        pts[f'B0+{o}/max'] = np.maximum(zb, zo)


def task(args):
    sid, rep = args
    r = {row['id']: row for row in L.rows()}[sid]
    x, y = L.load(sid)
    cut = int(r['train_end'])
    path = OUT/L.key(sid)/f'{rep}.npz'
    rows = []
    with np.load(path) as f:
        st = json.loads(str(f['stats']))
        pts = {k[4:]: f[k].astype(np.float64) for k in f.files if k.startswith('pts_')}
        ordi = {k[4:]: f[k] for k in f.files if k.startswith('ord_')}
        starts = f['starts']
    W, S = st['W'], st['S']
    add_fusions(pts, cut)
    a, b = E.event(y, cut)
    for arm, s in pts.items():
        h = st['hist'].get(arm)
        row = dict(id=sid, layer=r['layer'], P0=int(r['P0']), cls=r['cls'], rep=rep, arm=arm, W=W, S=S,
                   empty_window=(h[0]/max(1, sum(h))) if h else None,
                   fallback=st['fallback'].get(arm), empty_patch=st['empty_patch'].get(arm),
                   valid_p05=st['valid_frac'].get(arm, {}).get('p05'),
                   valid_p50=st['valid_frac'].get(arm, {}).get('p50'))
        if arm in ordi:
            o = ordi[arm]
            q_ev = (starts < b) & (starts+W > a)
            q_n = (starts+W > cut) & ~q_ev
            row.update(ord_resid_event=float(o[q_ev, 0].max()) if q_ev.any() else None,
                       ord_resid_normal_p99=float(np.quantile(o[q_n, 0], .99)) if q_n.any() else None,
                       ord_warp_event=float(o[q_ev, 1][np.argmax(o[q_ev, 0])]) if q_ev.any() else None,
                       ord_warp_normal_mean=float(o[q_n, 1].mean()) if q_n.any() else None)
        row.update(E.all_metrics(s, y, x, cut, W, S))
        rows.append(row)
    return rows


def main():
    jobs = []
    for r in sorted(L.rows(), key=lambda r: -int(r['T'])):
        for rep in ('W240', 'C15', 'W240-L6', 'C15-L6', 'W240-L12h'):
            if (OUT/L.key(r['id'])/f'{rep}.npz').exists():
                jobs.append((r['id'], rep))
    with Pool(int(sys.argv[1]) if sys.argv[1:] else 6) as pool:
        rows = [x for out in pool.imap_unordered(task, jobs) for x in out]
    rows.sort(key=lambda r: (r['id'], r['rep'], r['arm']))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open('b_events.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    stats = {}
    for sid, rep in jobs:
        with np.load(OUT/L.key(sid)/f'{rep}.npz') as f:
            s = json.loads(str(f['stats']))
        stats[f'{sid}|{rep}'] = {k: s[k] for k in ('version', 'config', 'token_sha', 'W', 'S', 'P0', 'm0', 'layer', 'n_views', 'n_refs', 'seconds', 'fallback',
                                                    'hist', 'empty_patch', 'valid_frac', 'hist_ph10', 'hist_ph10_test')}
    Path('b_stats.json').write_text(json.dumps(stats, indent=1))
    print('rows', len(rows))


if __name__ == '__main__':
    main()
