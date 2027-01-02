"""CPU only (NumPy, SciPy, sklearn): evaluate v2 from artifacts/ -> results.json."""
import json, math
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

root = Path(__file__).resolve().parent
art = root/'artifacts'
W, STEP, NMS, PROPS, MC = 240, 60, 120, (.01, .05), 20000


def vus(y, s, w):
    # v1 evaluate.vus: TSB-AD 'opt' VUS-PR, single event (checked there to 1e-15).
    a, b = np.flatnonzero(y)[[0, -1]]
    pos = y.sum()
    thresholds = np.sort(s)[::-1][np.linspace(0, len(s)-1, 250).astype(int)]
    count = len(s)-np.searchsorted(np.sort(s), thresholds)
    ids = np.arange(max(0, a-w//2), min(len(y), b+w//2+1))
    dist = np.maximum(0, np.maximum(a-ids, ids-b))
    pred = (s[ids, None] >= thresholds).astype(float)
    widths = np.arange(w+1)[:, None]
    weights = np.sqrt(np.maximum(0, 1-dist/np.maximum(1, widths)))*(dist <= widths//2)
    tp = weights@pred
    recall = np.minimum(1, tp/(pos+(tp-pred[dist == 0].sum(0))/2))
    return float((np.diff(recall, axis=1, prepend=0)*tp/count).sum(1).mean())


def points(cyc, e, lo, hi):
    idx = np.searchsorted(e, np.arange(lo, hi), side='right')-1
    return cyc[idx].astype(float), e[idx+1]-1  # score, publication time of each point


def wmean(s, starts):
    bad = ~np.isfinite(s)
    c = np.r_[0, np.cumsum(np.where(bad, 0, s), dtype=float)]
    n = np.r_[0, np.cumsum(bad)]
    return np.where(n[starts+W] > n[starts], np.nan, (c[starts+W]-c[starts])/W)


def nms(order, starts, k):
    picked = []
    for i in order:
        if all(abs(starts[i]-starts[j]) >= NMS for j in picked):
            picked.append(i)
            if len(picked) == k:
                break
    return np.array(picked, int)


def budget(n, p):
    return max(1, math.ceil(p*n))


def offline(order, starts, rel, ov, k, a, b, ev):
    pick = nms(order, starts, k)
    hits = pick[ov[pick]]
    cover = np.zeros(starts[-1]+W, bool)
    for i in pick:
        cover[starts[i]:starts[i]+W] = True
    first = int(rel[hits].min()) if len(hits) else None
    return dict(hit=int(len(hits) > 0), release_minus_a=None if first is None else first-a,
                timely=None if first is None else int(first <= b), fa_windows=int((~ov[pick]).sum()),
                normal_points=int((cover & ~ev[:len(cover)]).sum()),
                best_rank=int(np.flatnonzero(ov[order])[0]+1) if ov.any() else None)


def online(ws, starts, rel, ov, theta, a, b):
    if theta is None:
        return None
    alarms = []
    for i in np.lexsort((starts, rel)):
        if ws[i] > theta and all(abs(starts[i]-starts[j]) >= NMS for j in alarms):
            alarms.append(i)
    alarms = np.array(alarms, int)
    hit = alarms[ov[alarms]] if len(alarms) else alarms
    first = int(rel[hit].min()) if len(hit) else None
    normal = int((~ov[alarms]).sum()) if len(alarms) else 0
    return dict(hit=int(len(hit) > 0), release_minus_a=None if first is None else first-a,
                timely=None if first is None else int(first <= b), normal_alarms=normal,
                normal_per_1000=1000*normal/max(1, (~ov).sum()))


def prefix_theta(cyc, e, r):
    ok = np.flatnonzero(np.isfinite(cyc[:r]))
    if not len(ok):
        return None
    lo, hi = int(e[ok[0]]), int(e[r])
    s, _ = points(cyc, e, lo, hi)
    st = np.arange(0, hi-lo-W+1, STEP)
    # Leave-block-out prefix queries can have no legal reference (NaN holes): only fully covered windows.
    v = wmean(s, st) if len(st) else np.empty(0)
    v = v[np.isfinite(v)]
    return float(v.max()) if len(v) else None


def random_hit(starts, ov, k, rng):
    hyper = 1-math.comb(len(ov)-ov.sum(), k)/math.comb(len(ov), k)
    mc = np.mean([ov[nms(rng.permutation(len(ov)), starts, k)].any() for _ in range(MC)])
    return float(hyper), float(mc)


def arm_metrics(cyc, e, r, lo, hi, starts, y, w, labels, normal=None):
    s, prel = points(cyc, e, lo, hi)
    assert np.isfinite(s).all()
    ws, rel = wmean(s, starts), prel[starts+W-1]
    order = np.lexsort((starts, -ws))
    theta = prefix_theta(cyc, e, r)
    out = {}
    for lab, yl in labels.items():
        yl = yl[lo:hi]
        a, b = np.flatnonzero(yl)[[0, -1]]
        ov = (starts <= b) & (starts+W > a)
        m = dict(AP=float(average_precision_score(yl, s)), VUS=vus(yl, s, w), n_overlap=int(ov.sum()))
        for p in PROPS:
            m[f'off{int(p*100)}'] = offline(order, starts, rel, ov, budget(len(starts), p), a+lo, b+lo, yl)
        m['online'] = online(ws, starts, rel, ov, theta, a+lo, b+lo)
        out[lab] = m
    out['theta'] = theta
    if normal is not None:  # matched control: own prefix threshold, all windows are normal
        nc, ne, nr = normal
        ns, nrel = points(nc, ne, lo, hi)
        nw = wmean(ns, starts)
        th = prefix_theta(nc, ne, nr)
        res = online(nw, starts, nrel[starts+W-1], np.zeros(len(starts), bool), th, 0, 0)
        out['control_online'] = None if res is None else dict(normal_alarms=res['normal_alarms'],
                                                              normal_per_1000=res['normal_per_1000'])
    return out, ws, rel


def synthetic():
    res = {}
    for kind, ctl in (('abb', 'nab'), ('aca', 'nabc')):
        for i in range(8):
            name = f'{kind}_{i}'
            d, j = np.load(art/f'{name}.npz'), json.loads((art/f'{name}.json').read_text())
            c, cj = np.load(art/f'{ctl}_{i}.npz'), json.loads((art/f'{ctl}_{i}.json').read_text())
            lo, hi, r, ev = j['lo'], j['hi'], j['r_a0'], j['event_cycle']
            assert (lo, hi) == (cj['lo'], cj['hi']) == (j['cut'], j['T'])
            starts = np.arange(0, hi-lo-W+1, STEP)
            labels = {k[2:]: d[k] for k in d.files if k.startswith('y_')}
            e = d['e_a0']
            arms = sorted(k[:-3] for k in d.files if k.endswith('_a0') and k != 'e_a0')
            out = dict(meta=j, N=len(starts), arms={})
            for arm in arms:
                m, _, _ = arm_metrics(d[arm+'_a0'], e, r, lo, hi, starts, d['y'], j['window'], labels,
                                      (c[arm+'_a0'], c['e_a0'], r))
                v, nv = d[arm+'_a0'], c[arm+'_a0']
                cmax = float(np.nanmax(nv[r:]))
                m['cycle_ratio'] = [float(v[ev+t]/cmax) for t in range(-1, 4)]  # cycles e-1..e+3
                m['peak_lag'] = int(np.nanargmax(v[r:])+r-ev)
                m['exceed'] = [int(v[ev+t] > cmax) for t in range(-1, 4)]
                out['arms'][arm] = m
            res[name] = out
            print(name)
    return res


def b0_release(T, lo, starts):
    last = (T-W)//STEP*STEP
    t = starts+lo+W-1
    return np.maximum(t, np.minimum(t//STEP*STEP, last)+W-1)


def pct(w):
    return rankdata(w)/len(w)


def rz(w):
    q1, med, q3 = np.percentile(w, [25, 50, 75])
    return (w-med)/max((q3-q1)/1.349, 1e-12)


def fusions(base, other, starts):
    pb, po = pct(base), pct(other)
    f = np.maximum(pb, po)
    return {'max': np.lexsort((starts, -pb, -f)),
            'sum': np.lexsort((starts, -(rz(base)+np.maximum(0, rz(other)))))}


def real():
    res, rng = {}, np.random.default_rng(20261216)
    for path in sorted(art.glob('[0-9]*.json')):
        name = path.stem
        d, j = np.load(path.with_suffix('.npz')), json.loads(path.read_text())
        lo, hi, T = j['lo'], j['hi'], j['T']
        starts = np.arange(j['cut'], hi-W+1, STEP)
        starts = starts[starts >= lo]-lo
        y = d['y'].astype(bool)
        yl = y[lo:hi]
        a, b = np.flatnonzero(yl)[[0, -1]]
        ov = (starts <= b) & (starts+W > a)
        N = len(starts)
        out = dict(meta=j, N=N, event=[int(a+lo), int(b+lo)], n_overlap=int(ov.sum()),
                   K={p: budget(N, p) for p in PROPS}, random={}, arms={}, fused={})
        for p in PROPS:
            out['random'][p] = random_hit(starts, ov, budget(N, p), rng)
        base = {}
        for b0 in ('B0', 'B0PREF'):
            if b0 not in d.files:
                continue
            s = d[b0].astype(float)
            ws, rel = wmean(s, starts), b0_release(T, lo, starts)
            order = np.lexsort((starts, -ws))
            m = dict(AP=float(average_precision_score(yl, s)), VUS=vus(yl, s, j['window']))
            for p in PROPS:
                m[f'off{int(p*100)}'] = offline(order, starts, rel, ov, budget(N, p), a+lo, b+lo, yl)
            out['arms'][b0] = m
            base[b0] = (ws, rel)
        for tag in ('a0', 'sh'):
            e, r = d['e_'+tag], j['r_'+tag]
            arms = sorted(k[:-3] for k in d.files if k.endswith('_'+tag) and k != 'e_'+tag)
            for arm in arms:
                m, ws, rel = arm_metrics(d[f'{arm}_{tag}'], e, r, lo, hi, starts, y, j['window'],
                                         {'event': y})
                m = {**m['event'], 'theta': m['theta']}
                out['arms'][f'{arm}_{tag}'] = m
                if arm not in ('C0s', 'C1s', 'C2s'):
                    continue
                for b0, (bw, brel) in base.items():
                    frel = np.maximum(rel, brel)
                    for kind, order in fusions(bw, ws, starts).items():
                        out['fused'][f'{b0}+{arm}_{kind}_{tag}'] = {
                            f'off{int(p*100)}': offline(order, starts, frel, ov, budget(N, p), a+lo, b+lo, yl)
                            for p in PROPS}
        # B0 + random ranking under F-max: separates "a second ranking" from C1 evidence.
        bw, _ = base['B0']
        pb = pct(bw)
        reps = MC//10
        for p in PROPS:
            k = budget(N, p)
            hits = [ov[nms(np.lexsort((starts, -pb, -np.maximum(pb, rng.permutation(N)/N+1/N))), starts, k)].any()
                    for _ in range(reps)]
            out['fused'][f'B0+RAND_max_p{int(p*100)}'] = float(np.mean(hits))
        res[name] = out
        print(name, N, int(ov.sum()))
    return res


if __name__ == '__main__':
    Path(root/'results.json').write_text(json.dumps(dict(synthetic=synthetic(), real=real()),
                                                      allow_nan=False, indent=1, default=lambda o: o.item()))
