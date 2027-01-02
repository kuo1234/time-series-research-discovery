"""Anonymous native tables; private receipts bind every value to its prediction."""
from collections import Counter
import json
from pathlib import Path as P
import sys
import time
import numpy as np
from opening14 import load, get, io13, digest, PRIOR, OLD, HISTORY, EXPECTED
from rank14 import ARMS, FULL, BASE, OUTPUT, EXTRAS, historical, check_metrics
from stats14 import paired, stats, groups, prior

FIELDS = ('VUS-PR','AP','Standard-F1')
HIST = dict(M2=.677520021,W2=.682104443,R7=.682608186,PERM=.684771826,
            C_JOINT=.688788586,LOCAL=.691787414)
MOVEMENT = '6affc85274fe37f7e2ea041c01bcf31596f9ee751f26ef21a4f19c503f9ee173'


def regress(x,y):
    assert x.shape==y.shape
    error = np.max(abs(x-y))
    assert error<=1e-9
    return error


def best(z,arms):
    return np.maximum.reduce([z[k] for k in arms])


def difference(z,joint,local):
    return (z[joint]-z['P1_CORE'])-(z[local]-z['LOCAL'])


def header(a,ref='NONE',policy='native250',panel='U350',n=350):
    return dict(panel=panel,arm=a,reference=ref,mode='NONE',policy=policy,n=n,status='OK' if n else 'EMPTY')


def collect(pin,book,keys,quick):
    old = get(OLD/'roster.json',PRIOR)['rows']
    hist = get(OLD/'report_complete_private.json',HISTORY)['files']
    q = get(P('quick/receipt.json'),quick)
    assert q['pin']==pin and q['code']==digest('quick14.py') and set(keys)==q['files'].keys()
    assert len(list(OUTPUT.glob('*.json')))==len(keys)*len(ARMS)
    sig = digest('rank14.py')
    labels = list(prior.rw.METRICS)
    metrics = {a:[] for a in ARMS+('N0',)}
    hashes,controls = {},{a:[] for a in BASE}
    counters,errors = {},{}
    quick_seconds = 0.
    for k in keys:
        check = get(P('quick')/f'{k}.json',q['files'][k])
        assert check['pin']==pin and set(check['values'])==set(ARMS)
        quick_seconds += check['seconds']
        metrics['N0'].append(old[k]['historical']['N0'])
        for a in ARMS:
            path = OUTPUT/f'{k}_{a}.json'
            h = hashes[path.name] = digest(path)
            record = get(path,h)
            assert (record['arm'],record['key'],record['pin'],record['code'])==(a,k,pin,sig)
            ref = historical(k,a,old,hist)
            assert record['prior']==ref
            if a in BASE:
                controls[a].append(ref)
            v = record['value']
            check_metrics(v,ref)
            if a in FULL:
                assert set(v)==set(labels) and record['state'] in ('HIT','MISS')
                assert v['check']<=1e-9 and abs(v['AUC-PR']-v['AP'])<=1e-9
            other = check['values'][a]
            assert other['curve']==record['curve'] and other['state'] in ('HIT','MISS')
            err = [abs(other[t]-v[field]) for field,t in zip(FIELDS,('fast250','AP','standard'))]
            assert max(err)<=1e-9 and all(np.isfinite(z) for z in v.values())
            errors.setdefault(a,[]).append(err)
            metrics[a].append(v)
            c = counters.setdefault(a,Counter(HIT=0,MISS=0,NATIVE=0,HISTORY=0))
            c.update({record['state']:1,'seconds':record['seconds'],'quick_hits':int(other['state']=='HIT'),
                      'quick_misses':int(other['state']=='MISS')})
    full = [dict(header(a,policy='VP2' if a=='N0' else 'get_metrics'),
                 **{k:np.mean([v[k] for v in metrics[a]]) for k in labels},
                 max_check=max(v['check'] for v in metrics[a])) for a in FULL+('N0',)]
    audited = io13.write(P('rank_private.json'),dict(pin=pin,quick=quick,code=sig,files=hashes,
                       prior=PRIOR,history=HISTORY,at=time.time()))
    print('NATIVE_RECEIPT',audited)
    vectors = {field:{a:np.array([v[field] for v in vals]) for a,vals in metrics.items()}
               for field in FIELDS}
    return vectors,full,counters,errors,controls,audited,quick_seconds


def contrasts(vectors,rr):
    ci,leave,tail,sources = [],[],[],[]
    c = paired([r['source'] for r in rr])
    ix,counts,_ = c
    assert len(counts)==23
    # Number anonymous groups by their aggregate LOCAL result, never by identity.
    order = np.argsort(np.bincount(ix,weights=vectors['VUS-PR']['LOCAL'])/counts)
    for field,z in vectors.items():
        for a,x in z.items():
            refs = ['absolute','LOCAL','W2','R7','M2','N0']
            if a=='P1_CORE':
                refs += ['P1_ALL','P1_RANDOM','P1_CAP','P1_TAPER','P1_FILE_S','P1_BAND_CAP']
            if a=='J14':
                refs += ['P1_CORE','J_SHIFT','J_STRONG','J_WEAK','C_JOINT','C_SHORT','LOCAL_MIX']
            for b in refs:
                if a==b:
                    continue
                d = x if b=='absolute' else x-z[b]
                st = stats(c,d)
                common = dict(header(a,b,n=len(d)),metric=field,draws=10000,seed=14,sources=len(counts))
                ci.append(dict(common,**{k:st[k] for k in ('mean','lo','hi','equal','equal_lo',
                                                           'equal_hi','positive','negative','tie')}))
                sums = np.bincount(ix,weights=d)
                omitted = np.sort((sums.sum()-sums)/(len(d)-counts))
                leave.append(dict(common,**{f'omit_{i+1}':v for i,v in enumerate(omitted)},
                                  **{k:st[k] for k in ('loo_min','loo_max','drop_two_positive',
                                                        'drop_best_file','worst','worst10_mean','best')}))
                tail.append(dict(common,**{f'worst_{i+1}':v for i,v in enumerate(np.sort(d)[:10])}))
                if field!='VUS-PR' or b!='LOCAL':
                    continue
                for rank,j in enumerate([j for j in order if counts[j]>1]+[-1],1):
                    mask = ix==j if j>=0 else counts[ix]==1
                    if mask.any():
                        sources.append(dict(common,n=int(mask.sum()),group=f'G{rank:02}' if j>=0 else 'pooled',
                                       delta=d[mask].mean(),contribution=d[mask].sum()/len(d),
                                       absolute=x[mask].mean(),drop=d[~mask].mean()))
    return dict(source_ci=ci,leave_out=leave,tail=tail,rank_sources=sources)


def factorial(vectors,rr):
    c = paired([r['source'] for r in rr])
    rows = []
    for field,z in vectors.items():
        v = {'file_same_span':z['P1_FILE_S']-z['P1_CORE'],
             'band_change_span':z['P1_BAND_CAP']-z['P1_CORE'],
             'span_context_interaction':(z['P1_CAP']-z['P1_FILE_S'])-(z['P1_BAND_CAP']-z['P1_CORE']),
             'old_short_interaction':difference(z,'J_STRONG','LOCAL_STRONG'),
             'mix_interaction':difference(z,'J14','LOCAL_MIX')}
        for name,x in v.items():
            rows.append(dict(header(name,'factorial'),metric=field,**stats(c,x)))
    return rows


def results(pin,quick):
    book = load(pin)
    keys = sorted(k for k,v in book['rows'].items() if not v['clean'])
    rr = [book['rows'][k] for k in keys]
    assert len(keys)==350
    mv = get(P('movement_private.json'),MOVEMENT)
    assert mv['pin']==pin and mv['code']==digest('movement14.py')
    cfg = json.loads(P('config.json').read_bytes())
    assert tuple(cfg['full'])==FULL
    vectors,full,counts,errors,ctrl,audit,quick_seconds = collect(pin,book,keys,quick)
    tab = contrasts(vectors,rr)
    tab.update(official_metrics=full,factorial=factorial(vectors,rr),rank_groups=[],ranking=[],
               preflight=[],accounting=[],oracle=[],metric_deltas=[])
    x = vectors['VUS-PR']
    metrics = {r['arm']:r for r in full}
    for a in ('P1_CORE','J14'):
        for b in ('M2','W2','R7','LOCAL','C_JOINT','C_SHORT','N0'):
            for field in prior.rw.METRICS[:-2]:
                delta = metrics[a][field]-metrics[b][field]
                tab['metric_deltas'].append(dict(header(a,b,'get_metrics'),metric=field,delta=delta,
                                            direction='up' if delta>0 else 'down' if delta<0 else 'tie'))
    for k,v in EXPECTED.items():
        tab['preflight'].append(dict(header('M2_D0','VP2',k),value=book['counts'][k],expected=v,
                                     max_abs_error=0))
    for a,values in ctrl.items():
        err = regress(x[a],np.array(values))
        expect = HIST.get(a,np.mean(values))
        assert abs(x[a].mean()-expect)<1e-9
        tab['preflight'].append(dict(header(a,'NIGHT13'),value=x[a].mean(),expected=expect,max_abs_error=err))
    panels = groups(rr)
    core = np.array([mv['files'][k]['core']>0 for k in keys])
    panels.update(core_active=core,core_inactive=~core)
    for a in ARMS:
        v = x[a]
        err = np.max(errors[a],axis=0)
        policy = 'get_metrics' if a in FULL else 'native250'
        tab['accounting'].append(dict(header(a,policy=policy),**counts[a]))
        tab['ranking'].append(dict(header(a,policy=policy),vus=v.mean(),delta70=v.mean()-.70,
                     AP=vectors['AP'][a].mean(),standard=vectors['Standard-F1'][a].mean(),
                     role='supplement' if a in EXTRAS else 'prototype',minimum=v.min(),maximum=v.max(),
                     max_error=err[0],max_ap_error=err[1],max_f1_error=err[2]))
        for b in ('LOCAL','R7','W2'):
            d = v-x[b]
            for panel,mask in panels.items():
                tab['rank_groups'].append(dict(header(a,b,panel=panel,n=int(mask.sum())),
                    **{name:z[a][mask].mean() if mask.any() else 'NA' for name,z in vectors.items()},
                    delta=d[mask].mean() if mask.any() else 'NA',contribution=d[mask].sum()/350,
                    wins=int((d[mask]>0).sum()),losses=int((d[mask]<0).sum())))
    pool = cfg['P1']['oracle']
    for label,arms in [('P1_primary_pool',pool[:-2]),('P1_with_span',pool),
                       ('P1_with_span_and_global',pool+['CAP240'])]:
        oracle = best(x,arms)
        for panel,mask in panels.items():
            d = oracle-x['LOCAL']
            tab['oracle'].append(dict(header(label,'LOCAL','retrospective',panel,int(mask.sum())),
                                      vus=oracle[mask].mean(),delta=d[mask].mean(),
                                      contribution=d[mask].sum()/350,improved=int((d[mask]>0).sum())))
    dest = P('rank_pub')
    dest.mkdir(mode=0o700)
    for name,rows in tab.items():
        prior.save(dest/(name+'.csv'),rows)
    print('RANK',io13.write(dest/'rank_receipt.json',dict(pin=pin,private=audit,quick=quick,
               quick_seconds=quick_seconds,driver=digest('rank14.py'),code=digest(__file__),
               at=time.time(),n=350*len(ARMS),
               files={f.name:digest(f) for f in dest.glob('*.csv')})))
    for a in sorted(ARMS,key=lambda a:-x[a].mean()):
        print(a,x[a].mean(),vectors['AP'][a].mean(),vectors['Standard-F1'][a].mean())


if __name__=='__main__':
    results(*sys.argv[1:])
