"""CPU replay on lab. Run after trace.py, or --partial for interim inspection."""
import csv
import json
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
from matplotlib.axes import Axes
from lnpost import L, ROOT, key, load, s4, sha, sha_file
from trace import OUT, H, rgb
from rank import rank, windows, worst

FOCUS = {'080', '081', '188', '189', '400', '496'}
DEST = H/'out'
DET = H/'detail'


def save(name, rows):
    with (DEST/name).open('w') as fd:
        writer = csv.DictWriter(fd, rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def calibrate(p, cut, test=False):
    block = p[cut:] if test else p[:cut]
    q1, m, q3 = np.quantile(block.astype(float), [.25, .5, .75])
    assert q3 > q1
    return (p.astype(float)-m)/(q3-q1)


def systems(raw, cut):
    base = raw['B0']
    out = {**raw, 'B0max': base}
    smooth = np.lib.stride_tricks.sliding_window_view(np.pad(base, (59, 0), mode='edge'), 60).max(1)
    b = calibrate(base, cut)
    for name, p, w in [('C10', smooth, .1), ('C20', smooth, .2)] + [
            (k, v, .5) for k, v in raw.items() if k.startswith('G')]:
        r = calibrate(p, cut)
        out[name+'/mean'] = (1-w)*b+w*r
        out[name+'/max'] = np.maximum(b, r)
    for name in ['L6','W6']:
        b, r = (calibrate(p, cut, test=True) for p in (base, raw[name]))
        out['B0+'+name+'/mean'] = (b+r)/2
        out['B0+'+name+'/max'] = np.maximum(b, r)
    return out


def render(z, starts, w=240):
    return rgb(next(L.render(z, w, np.array(starts)))[1])


def styles(z, a, num, traces):
    """Post-hoc drawing-only sensitivity; never supplied to the scorer."""
    plot = Axes.plot
    alt = z.copy()
    alt[a] = .5*(z[a-1]+z[a+1])
    for w, f in traces.items():
        s = f['starts']
        q = np.flatnonzero((s <= a) & (s+w > a))
        for style, kw in [('native', {}), ('thin', {'linewidth': .25}),
                          ('noAA', {'antialiased': False})]:
            def draw(ax, *args, **kwargs):
                return plot(ax, *args, **{**kwargs, **kw})
            with patch.object(Axes, 'plot', draw):
                orig = render(z, s[q], w)
                delta = np.abs(orig[..., 0].astype(int)-render(alt, s[q], w)[..., 0])
            if style == 'native':
                assert [sha(x.tobytes()) for x in orig] == list(f['rgb_sha'][q].astype(str))
            yield dict(num=num, width=w, style=style, views=len(q),
                       min_pixels=(delta>0).sum((1, 2)).min(),
                       max_pixels=(delta>0).sum((1, 2)).max(), max_delta=delta.max())


def visual(z, a, num, starts, hashes, event, kth):
    # Fixed chart coordinates and unchanged preprocessing; pixel diagnostic only.
    mask = (starts <= a) & (a < starts+240)
    ss = starts[mask]
    orig = render(z, ss)
    assert [sha(x.tobytes()) for x in orig] == list(hashes[mask].astype(str))
    alt = z.copy()
    alt[a] = .5*(z[a-1]+z[a+1])
    changed = np.abs(orig[..., 0].astype(int)-render(alt, ss)[..., 0])
    j = np.argmin(abs(ss+120-a))
    if num in FOCUS:
        pair = render(z, [event, kth])
        for label, im in zip(['event', 'K', 'view', 'delta'], [*pair, orig[j], 255-changed[j]]):
            Image.fromarray(im.astype('u1')).save(DEST/f'{num}_{label}.png')
    return dict(num=num, view=int(ss[j]), offset=int(a-ss[j]),
                view_sha=sha(orig[j].tobytes()), min_pixels=int((changed>0).sum((1, 2)).min()),
                max_pixels=int((changed>0).sum((1, 2)).max()), max_delta=int(changed.max()))


def evidence(f, arm, a, cut, w):
    s, col, grid = f['starts'], f[arm+'_col'], f[arm+'_grid']
    nn, dist = f[arm+'_nn'], f[arm+'_dist']
    q = np.flatnonzero((s <= a) & (s+w > a))
    assert len(q) and (abs(s.reshape((-1,)+(1,)*(nn.ndim-1))-nn) >= w).all()
    assert np.isin(nn, s[f['refs']]).all()
    c = col[q, a-s[q]]
    j = q[c.argmax()]
    column = (a-s[j])*15//w
    cell = column+15*grid[j, column::15].argmax()
    idx = (j, cell) if nn.ndim == 2 else j
    test = col[(s[:, None]+np.arange(w)) >= cut]
    return dict(arm=arm, view=s[j], rgb_sha=f['rgb_sha'][j].decode(), width=w,
                column=column, patch=cell, patch_peak=grid[j, cell],
                col_peak=c.max(), col99=np.quantile(test, .99), col_pct=np.mean(test <= c.max()),
                legal=f['legal'][j], nn=nn[idx], distance=dist[idx], views=len(s))


def evaluate(row, raw, baseline, traces, z, detail, pictures):
    a, b, cut, K = (int(row[k]) for k in ('a', 'b', 'train_end', 'K'))
    num = row['id'].split('::')[1][:3]
    T = len(z)
    s = np.arange(cut, T//60*60-239, 60)
    assert K == (len(s)+99)//100
    event = (s < b) & (s+240 > a)
    arrays = {'starts': s}
    rows = []
    for name, p in systems(raw, cut).items():
        assert len(p) == T
        scores = windows(p, s, name == 'B0max')
        pre, post, kept, r = rank(scores, event)
        assert len(kept) >= K
        valid = np.isfinite(scores)
        ties = valid.sum()-len(np.unique(scores[valid]))
        late = rank(scores, event, True)[-1] if ties else r
        bad = worst(scores, event) if ties else r
        assert not bad or (r and late and bad >= max(r, late))
        e = kept[r-1] if r else None
        k = kept[K-1]
        for key_, arr in dict(points=p, scores=scores, valid=valid, pre=pre, post=post).items():
            arrays[name.replace('/', '_')+'_'+key_] = arr
        rows.append(dict(num=num, arm=name, K=K, pre=min(pre[event & valid]), post=r,
                         late=late, worst=bad, ties=ties, invalid=(~valid).sum(),
                         first=s[kept[0]], event=s[e] if r else '', kth=s[k],
                         score=scores[e] if r else '', threshold=scores[k],
                         gap=scores[e]-scores[k] if r else '', normal=K-event[kept[:K]].sum(),
                         point=p[a], p99=np.quantile(p[cut:], .99), pct=np.mean(p[cut:] <= p[a]),
                         store_delta=np.max(abs(p-baseline)) if name == 'B0' else ''))
        if name == 'B0' and b == a+1:
            f = traces[240]
            pictures.append(visual(z, a, num, f['starts'], f['rgb_sha'], s[e], s[k]))
    path = DET/f'{num}.npz'
    np.savez(path, **arrays)
    detail.append(dict(num=num, file=str(path.relative_to(H)), sha=sha_file(path)))
    return rows


def main():
    DEST.mkdir(exist_ok=True)
    DET.mkdir(exist_ok=True)
    preprocess = s4.load_source(ROOT/'src', '0be0fc5')[2]
    metrics, ev, index, detail, pictures, style = [], [], {}, [], [], []
    for row in csv.DictReader((H/'sample.csv').open()):
        sid, wave = row['id'], row['input_sha256']
        num = sid.split('::')[1][:3]
        traces, raw = {}, {}
        for w in [240, 120, 60]:
            path = OUT/f'{wave}-{w}.npz'
            if '--partial' in sys.argv and not path.with_suffix('.json').exists():
                continue
            meta = json.loads(path.with_suffix('.json').read_text())
            assert meta['sha'] == sha_file(path)
            index[path.name] = dict(file=str(path.relative_to(H)), sha=meta['sha'], w=w,
                                    views=meta['views'], seconds=meta['seconds'], enc_s=meta['enc_s'],
                                    fp=json.dumps(meta['fp'], sort_keys=True))
            with np.load(path) as fd:
                f = traces[w] = dict(fd)
            for k in f:
                if k.endswith('_points'):
                    arm = k[:-7]
                    raw[arm] = f[k]
                    ev.append(dict(num=num, **evidence(f, arm, int(row['a']), int(row['train_end']), w)))
        if not traces:
            continue
        x = load(sid)
        assert sha(x.tobytes()) == wave
        cache = H.parent/'S12_P0/in/layer_cache'/f'{key(sid)}.npz'
        assert sha_file(cache) == row['score_cache_sha256']
        with np.load(cache) as fd:
            baseline = fd['B0']
            assert np.array_equal(fd['L12'], baseline)
        z = np.asarray(preprocess(x), float)
        if row['control'] != 'control':
            style.extend(styles(z, int(row['a']), num, traces))
        metrics.extend(evaluate(row, raw, baseline, traces, z, detail, pictures))
    save('rank.csv', metrics)
    save('views.csv', ev)
    save('index.csv', list(index.values()))
    save('detail.csv', detail)
    save('pixels.csv', pictures)
    save('style.csv', style)
    print(len(metrics), len(ev), len(index))


if __name__ == '__main__':
    main()
