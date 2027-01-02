"""Aggregate-only score exports. Arrays, identifiers and unrounded private rows stay local."""
import csv
from collections import Counter
from pathlib import Path as P
import sys
import numpy as np
from scipy.ndimage import maximum_filter1d
import rankwork as rw
from rank13 import midrank, eligible, runs


def paired(sources):
    names,idx = np.unique(sources,return_inverse=True)
    n = len(names)
    sample = np.random.default_rng(13).integers(n,size=(10000,n))
    weights = np.zeros((10000,n))
    np.add.at(weights,(np.arange(len(weights))[:,None],sample),1.)
    return idx,np.bincount(idx),weights


def stats(c,x):
    idx,count,w = c
    v = np.bincount(idx,weights=x)
    low,high = np.quantile((w@v)/(w@count),[.025,.975])
    eq = v/count
    el,eh = np.quantile((w@eq)/len(count),[.025,.975])
    loo = (v.sum()-v)/(len(x)-count)
    best = np.argsort(-v,kind='stable')[:2]
    keep = ~np.isin(idx,best[v[best]>0])
    return dict(mean=x.mean(),lo=low,hi=high,equal=eq.mean(),equal_lo=el,equal_hi=eh,
                positive=int((v>0).sum()),negative=int((v<0).sum()),
                loo_min=loo.min(),loo_max=loo.max(),drop_two_positive=x[keep].mean(),
                drop_best_file=(x.sum()-x.max())/(len(x)-1),
                worst=x.min(),worst10_mean=np.sort(x)[:10].mean(),best=x.max())


def partitions(rows):
    groups = {g:np.array([r['group']==g for r in rows]) for g in ('short','mixed','long1_5','long6')}
    outside = np.array([r['outside'] for r in rows],bool)
    groups.update(U350=np.ones(len(rows),bool),U279=outside,OTHER71=~outside,
                  OMIT30=np.array([not r['pilot'] for r in rows]))
    density = np.array([r['singles']/r['n'] for r in rows])
    groups.update(zero=density==0,below_1pct=(density>0)&(density<.01),at_least_1pct=density>=.01)
    return groups


def classification(y):
    # Normal exterior, internal normal gap, long edge (30 per side), long core, short.
    mask = np.zeros(len(y),np.int8)
    edges = runs(y>0)
    if len(edges):
        mask[edges[0,0]:edges[-1,1]] = 1
    for l,r in edges:
        if r-l>60:
            mask[l:r] = 2
            mask[l+30:r-30] = 3
        else:
            mask[l:r] = 4
    return mask


def save(path,rows):
    names = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=names,restval='NA')
        writer.writeheader()
        writer.writerows(rows)


def audit(pin,d):
    rec = rw.get(P('roster.json'),pin)
    diag,xd,types = Counter(),{},{}
    for k,r in rec['rows'].items():
        x = rw.array(rw.N/'blind'/f'{k}.npz',r['blind'])
        z = rw.array(rw.CPU/'pred'/f'{k}.npz',r['pred'])
        y = rw.array(rw.VP/'private/REAL/labels'/(r['key']+'.npz'),r['truth'])['y'].astype(int)
        f = np.minimum(midrank(x['fine']),midrank(x['local']))
        lock = (f>=.975)&(f==maximum_filter1d(f,9,mode='nearest'))
        band = eligible(np.minimum.reduce([midrank(x[t]) for t in ('c','c2','deep')]))
        rw.check_band(z['W2'],z['PERM'],runs(band),lock)
        assert int(band.sum())==r['diag']['eligible']
        diag.update(r['diag'])
        diag.update(dict(c2_same=int(np.array_equal(x['c'],x['c2'])),locks=int(lock.sum()),
                         files_with_bands=int(band.any()),files_with_short=int(r['diag']['short_sites']>0)))
        yy = classification(y)
        w = z['W2']
        old = midrank(w)
        for a in rw.ARMS:
            changes = rw.exchange(y,w,z[a],r['diag']['B'])
            for cutoff,obj in changes.items():
                xd.setdefault((a,cutoff),Counter()).update(obj)
            delta = midrank(z[a])-old
            for region in range(5):
                j = yy==region
                counter = types.setdefault((a,region),Counter())
                counter.update(dict(points=int(j.sum()),rise=int((delta[j]>0).sum()),
                                    fall=int((delta[j]<0).sum()),rank_delta=float(delta[j].sum()),
                                    band_points=int((j&band).sum()),band_delta=float(delta[j&band].sum())))
    common = dict(panel='U350',reference='W2',n=350,status='OK')
    save(d/'activation.csv',[dict(common,arm='PERM',policy='blind_geometry',**diag)])
    save(d/'exchange.csv',[dict(common,arm=a,policy=cut,**v) for (a,cut),v in xd.items()])
    save(d/'positions.csv',[dict(common,arm=a,policy=['exterior','gap','edge','core','short'][i],**v)
                            for (a,i),v in types.items()])


def collect(pin,rows,mode):
    vals = {k:{} for k in rows}
    hashes = {}
    for k,a in rw.queue(rows,mode):
        path = P(mode)/f'{k}_{a}.json'
        h = rw.sha(path)
        item = rw.get(path,h)
        assert (item['mode'],item['pin'],item['k'],item['a'])==(mode,pin,k,a)
        hashes[path.name] = h
        if a=='ALL':
            assert set(item['value'])==set(rw.ARMS)
            vals[k] = item['value']
        else:
            vals[k][a] = item['value']
    return vals,hashes


def tables(pin,d,modes):
    rec = rw.get(P('roster.json'),pin)
    assert rec['code']==rw.sha(P(rw.__file__))
    rows = rec['rows']
    rr = list(rows.values())
    assert len(rows)==350
    v,hashes = collect(pin,rows,'quick')
    full = {k:r['historical'].copy() for k,r in rows.items()}
    native = {k:r['refs'].copy() for k,r in rows.items()}
    seals = {'quick':hashes}
    for mode in modes:
        results,seals[mode] = collect(pin,rows,mode)
        for k,values in results.items():
            for a,row in values.items():
                if a in native[k]:
                    assert abs(native[k][a]-row['VUS-PR'])<=1e-9
                native[k][a] = row['VUS-PR']
                if mode=='full':
                    full[k][a] = row
    receipt = rw.write(d.parent/(d.name+'_private.json'),dict(pin=pin,code=rw.sha(P(__file__)),files=seals))
    print('RECEIPT',receipt)
    groups = partitions(rr)
    c = paired([r['source'] for r in rr])
    official,rank,ci,loo,detail = [],[],[],[],[]
    for a in rw.ARMS+('N0',):
        if a in full[rr_key:=next(iter(rows))]:
            vs = [full[k][a] for k in rows]
            official.append(dict(panel='U350',arm=a,reference='NONE',policy='VP2' if a in ('N0','M2','W2') else 'get_metrics',
                                 n=len(vs),status='OK',**{t:np.mean([q[t] for q in vs]) for t in rw.METRICS},
                                 max_check=max(q['check'] for q in vs),hits=sum(q.get('state')=='HIT' for q in vs)))
            if a!='N0':
                for k in rows:
                    assert abs(full[k][a]['AP']-v[k][a]['AP'])<=1e-9
                    assert abs(full[k][a]['Standard-F1']-v[k][a]['standard'])<=1e-9
        if a=='N0':
            continue
        quick = np.array([v[k][a]['fast250'] for k in rows])
        ap = np.array([v[k][a]['AP'] for k in rows])
        f1 = np.array([v[k][a]['standard'] for k in rows])
        changed = np.array([v[k][a]['changed'] for k in rows])
        ok = a in native[rr_key]
        vus = np.array([native[k][a] for k in rows]) if ok else quick
        err = abs(vus-quick).max() if ok else None
        if ok:
            assert err<=1e-9
        policy = 'native250' if ok else 'fast250'
        common = dict(panel='U350',arm=a,policy=policy,status='OK',n=350)
        rank.append(dict(common,reference='NONE',vus=vus.mean(),AP=ap.mean(),standard=f1.mean(),
                         delta69=vus.mean()-.69,delta70=vus.mean()-.70,active=int((changed>0).sum()),
                         changed=int(changed.sum()),max_error=err if ok else 'NA',
                         quick_hits=sum(v[k][a]['state']=='HIT' for k in rows)))
        for b in ('W2','R7','M2','N0','absolute'):
            ref = np.zeros(350) if b=='absolute' else np.array([native[k][b] for k in rows])
            diff = vus-ref
            st = stats(c,diff)
            ci.append(dict(common,reference=b,**{key:st[key] for key in
                           ('mean','lo','hi','equal','equal_lo','equal_hi','positive','negative')}))
            loo.append(dict(common,reference=b,**{key:st[key] for key in
                            ('loo_min','loo_max','drop_two_positive','drop_best_file','worst','worst10_mean','best')}))
            if b not in ('W2','R7'):
                continue
            active = changed>0
            for g,mask in dict(groups,active=active,inactive=~active).items():
                n = int(mask.sum())
                detail.append(dict(common,panel=g,reference=b,n=n,status='OK' if n else 'EMPTY',
                                   vus=vus[mask].mean() if n else 'NA',AP=ap[mask].mean() if n else 'NA',
                                   delta=diff[mask].mean() if n else 'NA',contribution=diff[mask].sum()/350,
                                   room=(1-vus[mask]).sum()/350))
    save(d/'official_metrics.csv',official)
    save(d/'ranking.csv',rank)
    save(d/'rank_groups.csv',detail)
    save(d/'source_ci.csv',ci)
    save(d/'leave_out.csv',loo)


if __name__=='__main__':
    action,pin,dest,*modes = sys.argv[1:]
    d = P(dest)
    d.mkdir(mode=0o700)
    if action=='audit':
        audit(pin,d)
    elif action=='tables':
        tables(pin,d,modes)
    else:
        raise ValueError(action)
