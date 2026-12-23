"""CPU: per-event metrics from ta1/ point scores (run on kuo after ta1.py)."""
import csv, json
from pathlib import Path
import numpy as np
from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve
from TSB_AD.utils.slidingWindows import find_length_rank
from profile_cpu import key, load, hits, events
from freeze import write

ARMS = ('B0', 'SAMEPOS', 'PHASE', 'RAND')


def auc(s, event, normal):
    """S12-PROBES results.measure: event peak vs normal points, ties 1/2."""
    e = s[event].max()
    v = s[normal]
    return float((v < e).mean()+.5*(v == e).mean())


def pilot():
    rows = []
    for r in csv.DictReader(open('events.csv')):
        x, y = load(r['id'])
        cut = int(r['train_end'])
        (a, b), = events(y, cut)
        test = y[cut:]
        win = int(find_length_rank(x[cut:, None], rank=1))
        out = {k: r[k] for k in ('id', 'family', 'P0', 'class', 'hit', 'supplement')}
        with np.load(f'ta1/pilot/{key(r["id"])}.npz') as f:
            out.update(json.loads(str(f['stats'])))
            for arm in ARMS:
                s = f[arm].astype(float)
                out[arm+'_VUS'] = float(generate_curve(test, s[cut:], win, 'opt', 250)[7])
                out[arm+'_AUC'] = float(basic_metricor().metric_PR(test, s[cut:]))
                out[arm+'_hit'] = hits(s, y, cut, [(a, b)])[0]
                out[arm+'_pct'] = float(100*np.mean(s[cut:] < s[a:b].max()))
        assert out['B0_hit'] == int(r['hit']) and out['b0_store_err'] == 0
        assert abs(out['B0_VUS']-float(r['B0_VUS'])) < 1e-9
        rows.append(out)
    write('ta1_events.csv', rows)


def shape():
    rows = []
    for path in sorted(Path('ta1/shape').glob('[0-9]*.npz'), key=lambda p: int(p.stem)):
        with np.load(path) as f:
            st = json.loads(str(f['stats']))
            d = st.pop('design')
            n, c, a, h = (d[k] for k in ('n', 'c', 'a', 'target'))
            idx = np.arange(n)
            event, normal = (idx >= a) & (idx < a+h), (idx >= c) & ((idx < a) | (idx >= a+h))
            row = dict(index=path.stem, id=d['id'], p=d['p'], n=n, c=c, a=a, length=d['length'],
                       short=d['short'], **{k: st[k] for k in ('phase_fallback', 'rand_fallback')})
            for arm in ARMS:
                s = f[arm].astype(float)
                assert len(s) == n and np.isfinite(s).all()
                row[arm+'_AUC'] = auc(s, event, normal)
        rows.append(row)
    write('ta1_shape.csv', rows)


def toy():
    with np.load('ta1/toy.npz') as f:
        st = json.loads(str(f['stats']))
        a = st['a']
        idx = np.arange(len(f['B0']))
        event = (idx >= a) & (idx < a+960)
        out = {arm: dict(peak=float(f[arm][event].max()), AUC=auc(f[arm].astype(float), event, ~event))
               for arm in ARMS}
    Path('ta1_toy.json').write_text(json.dumps(dict(out, stats=st), indent=1))


if __name__ == '__main__':
    pilot()
    shape()
    toy()
