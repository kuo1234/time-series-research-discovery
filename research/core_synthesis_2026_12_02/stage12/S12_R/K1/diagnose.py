"""Part V absolute grid; labels are used only in evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

S12 = Path(__file__).resolve().parents[2]
STREAMS = ('L12_B0', 'L6_B0', 'L12_OM-PERM', 'L6_OM-PERM')


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write(path, data):
    with open(path, 'w') as f:
        out = csv.DictWriter(f, data[0], lineterminator='\n')
        out.writeheader()
        out.writerows(data)


def windows(x, starts):
    v = np.lib.stride_tricks.sliding_window_view(x, 240)[starts[0]::60][:len(starts)]
    return np.where(np.isfinite(v).all(1), v.mean(1, dtype=np.float64), -np.inf)


def order(s):
    idx = np.argsort(-s, kind='stable')
    return idx[np.isfinite(s[idx])]


def peaks(starts, scores, idx, k):
    ok = np.ones(len(starts), bool)
    chosen = []
    for i in idx:
        if ok[i]:
            chosen.append(i)
            ok[max(0, i-1):i+2] = False
            if len(chosen) == k:
                break
    return chosen


def point(x, pref, a, b):
    z = x[a:b]
    z = z[np.isfinite(z)]
    if not len(z) or not len(pref):
        return [len(z), None, None, None, None]
    avg, mx = z.mean(dtype=np.float64), z.max()
    return [len(z), float(avg), float(mx), *list(pref.searchsorted([avg, mx], 'right') / len(pref))]


def details(row, starts, ev, xs, cut):
    scores = [windows(x, starts) for x in xs]
    orders = list(map(order, scores))
    pre = [np.sort(x[:cut][np.isfinite(x[:cut])]) for x in xs]
    s, idx = scores[0], orders[0]
    top = starts[idx[0]]
    first = [point(x, p, top, top+240) for x, p in zip(xs, pre)]
    hit = (starts[:, None] < ev[:, 1]) & (starts[:, None]+240 > ev[:, 0])
    counts = hit.sum(1)
    ties = counts[idx[s[idx] == s[idx[0]]]]
    row.update(top=top, hits=ties[0], late=ties[-1], worst=ties.min(),
               ceiling=counts[idx].max(), first_rank=next((j for j,i in enumerate(idx,1) if counts[i]), ''),
               masks=json.dumps([np.flatnonzero(~np.isfinite(q)).tolist() for q in scores]),
               top_points=json.dumps(first))
    for j, (a,b) in enumerate(ev):
        ok = hit[:, j]
        rec = dict(id=row['id'], a=a, b=b, length=b-a, hit=int(ok[idx[0]]))
        best = [next((r for r,i in enumerate(o,1) if ok[i]), None) for o in orders]
        r = best[0]
        i = idx[r-1] if r else None
        before = [t for t in idx[:r-1 if r else None] if not counts[t]]
        pk = peaks(starts, s, before, len(starts))
        rec.update(rank=r, start=starts[i] if r else None, score=s[i] if r else None,
                   normal_windows=len(before), normal_peaks=len(pk),
                   peaks=json.dumps([[int(starts[t]), float(s[t]), int(starts[t]-starts[i]) if r else None,
                                      float(s[t]-s[i]) if r else None] for t in pk]))
        visible = []
        for name,x,p,q,o,m,win in zip(STREAMS,xs,pre,scores,orders,best,first):
            stats = point(x,p,a,b)
            if stats[4] is not None and stats[4] >= .99 and win[2] is not None and stats[2] > win[2]:
                visible.append(name)
            rank = None
            if r and np.isfinite(q[i]):
                rank = [int(np.where(o == i)[0][0])+1, int((q > q[i]).sum())+1, int((q >= q[i]).sum())]
            rec[name] = json.dumps([rank, m, stats])
        rec['visible'] = ';'.join(visible)
        yield rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pack', type=Path)
    parser.add_argument('--e1', type=Path, help='verified R01 owner_v2 directory only')
    parser.add_argument('--reuse-e0', action='store_true', help='keep completed E0 CSVs')
    args = parser.parse_args()
    root = args.pack
    hashes = {p.removeprefix('./'): h for h,p in
              (line.split(maxsplit=1) for line in (root/'SHA256SUMS').read_text().splitlines())}

    def checked(path, sha=None):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == (sha or hashes[str(path.relative_to(root))]), path
        return path

    meta = rows(checked(root/'metadata/evaluation_metadata.csv'))
    refs = rows(checked(root/'partv_results/series.csv'))
    index = {r['id']:r for r in rows(checked(root/'series_index.csv'))}
    if args.e1:
        r01 = args.e1
        for line in (r01/'SHA256SUMS').read_text().splitlines():
            sha, rel = line.split(maxsplit=1)
            checked(r01/rel,sha)
        e1 = {r['id']:r for r in rows(r01/'index.csv') if index[r['id']]['pool']=='E1'}
        assert len(e1)==109
        aliases = {r['id']:r for r in rows(S12/'reviews/pr123_review6_aliases.csv')}
        for sid,r in e1.items():
            assert aliases[sid]['input_sha256']==r['input_sha']==index[sid]['input_sha256']
            assert r['E']=='1'
        meta += rows(r01/'code/pool.csv')
        refs += [r for r in rows(r01/'series.csv') if r['id'] in e1]
    ref = {r['id']:r for r in refs if r['system']=='B0'}
    assert len(meta)==len(ref)==(559 if args.e1 else 450)
    from relocate import evaluate
    series, events, results = [], [], []
    if args.reuse_e0:
        assert args.e1
        series, events, results = ([r for r in rows(f+'.csv') if index[r['id']]['pool']=='E0']
                                   for f in ('series','events','folds'))
        assert len(series)==127 and len(events)==1235 and len(results)==450
        meta = [r for r in meta if r['id'] in e1]
    for m in sorted(meta, key=lambda r: (r['group_id'],r['id'])):
        sid, cut, T = m['id'], int(m['train_end']), int(m['T'])
        u, v = index[sid], ref[sid]
        assert u['group']==m['group_id']==v['group'] and cut==int(v['train_end'])
        starts = np.arange(cut,T//60*60-239,60)
        k = (len(starts)+99)//100
        assert k==int(v['K'])
        with np.load(checked(root/u['file'])) as f:
            y = f['label'].ravel()[cut:]
        ev = np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2)+cut
        name = Path(u['file']).name
        if u['pool']=='E0':
            path = checked(root/'e0_scores'/name)
        else:
            path = checked(args.e1/'e1'/name,e1[sid]['point_sha'])
            side = json.loads(path.with_suffix('.json').read_text())
            assert side['id']==sid and side['x_sha256']==u['input_sha256']
            assert side['scores_npz_sha256']==e1[sid]['point_sha']
            assert (T,cut)==(int(e1[sid]['T']),int(e1[sid]['train_end']))
        with np.load(path) as f:
            assert str(f['id'].item())==sid
            xs = [f[t] for t in (STREAMS if k==1 else STREAMS[:2])]
        assert all(x.shape==(T,) for x in xs)
        row = dict(id=sid,pool=u['pool'],group=u['group'],sha=u['input_sha256'],stratum=m['stratum'],
                   family=sid.split('_')[1],cut=cut,T=T,n=len(starts),events=len(ev))
        results.append(evaluate(row, starts, ev, xs[:2], k, v))
        if k==1:
            events.extend(details(row, starts, ev, xs, cut))
            assert [row['top']]==json.loads(v['starts']) and row['hits']==int(v['event_hits'] or 0)
            series.append(row)
    for file,data in [('series',series),('events',events),('folds',results)]:
        write(file+'.csv',sorted(data,key=lambda r:(index[r['id']]['group'],r['id'])))


if __name__ == '__main__':
    main()
