"""Post-opening decomposition, with no modification to selected points or scores."""
from collections import Counter, defaultdict
from pathlib import Path as P
import numpy as np
from audit13 import PIN, CPU, MARKS, read, rw, save
from ranktables import classification


def summarize(starts,singles,points):
    starts = sorted(starts)
    if any(a+61>b for a,b in zip(starts,starts[1:])):
        raise ValueError('overlapping windows')
    detected = set(singles).intersection(points)
    out = Counter(files=1,windows=len(starts),exact=len(detected))
    for a in starts:
        n = sum(a<=p<a+61 for p in singles)
        m = sum(a<=p<a+61 for p in detected)
        out.update(visible=n,windows_hit=int(m>0),multi=int(m>=2),multi_exact=m if m>=2 else 0,
                   extra_exact=max(0,m-1),full_dense=int(n>1 and n==m),no_exact=int(n>0 and not m))
    assert len(detected)==out['windows_hit']+out['extra_exact']
    return out


def exchanges(w,x,region,k):
    def selected(v):
        cut = np.partition(v,len(v)-k)[-k]
        tied = np.flatnonzero(v==cut)
        mask = v>cut
        take = k-int(mask.sum())
        mask[tied[:take]] = True
        return mask,take<len(tied)
    if k==0:
        return Counter()
    a,t = selected(w)
    b,u = selected(x)
    out = Counter(k=k,tie_boundary=int(t or u),tie_exchange=int((t or u) and np.any(a!=b)))
    for direction,mask in [('entered',b&~a),('left',a&~b)]:
        for i,kind in enumerate(('exterior','gap','edge','core','short')):
            out[direction+'_'+kind] = int(np.count_nonzero(mask & (region==i)))
    return out


def main():
    rows = rw.get(P('roster.json'),PIN)['rows']
    rec = rw.get(P('marks/private/receipt.json'),MARKS)
    rw.check(P('marks/budget.csv'),rec['outputs']['budget.csv'])
    sealed = rw.get(P('cpu/sealed.json'),CPU)['files']
    by_window,by_cut = defaultdict(Counter),defaultdict(Counter)
    for k,r in rows.items():
        y = rw.array(rw.VP/'private/REAL/labels'/(r['key']+'.npz'),r['truth'])['y'].astype(int)
        region = classification(y)
        spans = rw.runs(y>0)
        singles = [int(l) for l,h in spans if h-l==1]
        for group,v in sealed[k]['meta']['review']['windows'].items():
            for arm in ('ink3','pool','s3','reject'):
                by_window[group,arm].update(summarize(v['starts'],singles,v['marks'][arm]))
        n = len(y)
        with np.load(rw.check(P('cpu/pred')/f'{k}.npz',r['pred']),allow_pickle=False) as z:
            w = z['W2']
            for arm in ('PERM','LOCAL','C_JOINT'):
                x = z[arm]
                for name,b in [('1',(n+99)//100),('5',(n+19)//20),('10',(n+9)//10),('B',r['diag']['B'])]:
                    by_cut[arm,name].update(exchanges(w,x,region,b))
    common = dict(panel='U350',status='OK',n=350)
    sharing = []
    for r in read(P('marks/budget.csv')):
        name = r['policy'].split('.')[0]
        key = name,r['arm']
        if r['panel']=='U350' and r['policy']==name+'.5windows' and key in by_window:
            v = by_window[key]
            assert v['exact']==int(r['new_single']) and v['visible']==int(r['visible'])
            assert v['multi']==int(r['windows_dense'])-int(r['dense_missed'])-int(r['dense_one'])
            sharing.append(dict(common,arm=r['arm'],policy=r['policy'],reference='one_per_hit_window',**v))
    assert len(sharing)==16
    save(P('sharing.csv'),sharing)
    save(P('exchange_regions.csv'),[dict(common,arm=a,policy=t,reference='W2',**v) for (a,t),v in by_cut.items()])
    for name in ('sharing.csv','exchange_regions.csv'):
        print(name,rw.sha(P(name)))


if __name__=='__main__':
    main()
