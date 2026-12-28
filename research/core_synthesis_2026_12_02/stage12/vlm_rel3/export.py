"""Aggregate only. Private filenames, answer identities, positions and curves stay local."""
from collections import Counter, defaultdict
import csv
import math
from opening import W,PUB,H,read,s,setup,LEDGER
from check import MEASURE

CHECK='c7de99a8b2826a5dede781a4386dc637012e637fef23a9040d2db161ea2e72ff'
SENS='a19dd472c3a83811d4d0e2ee95982abdc467acd09411f9aa2a630b410ed05f94'


def panels(r):
    yield 'All870'
    if r['scope']=='tune':
        yield 'Tuning48'
        return
    yield 'Full822'
    if r['base']['mixed']:
        yield 'Mixed49'
    if r['source']!='YAHOO':
        yield 'Full_noY'
    if r['scope']=='old':
        yield 'U350'
        if r['source']!='YAHOO':
            yield 'U_noY'
    else:
        yield 'New472'
        if r['source']!='YAHOO':
            yield 'New248'


def fields(r,checks):
    yield 'safety','keep',r['base']
    yield 'sensitivity','post',r['sensitivity']
    for lane in ('strict','alt'):
        z=r[lane]
        yield 'h18_funnel',lane,dict(z['funnel'],**checks[lane])
        for a,v in z['arms'].items():
            yield 'handoff',lane+'/'+a,v
        for a,v in z['bound'].items():
            yield 'h18_ceiling',lane+'/'+a,v
    for a,v in r['outer'].items():
        yield 'outer',a,v
    for a in ('absolute_all','absolute_long'):
        yield 'outer',a,checks[a]
    for entry,n in r['cells'].items():
        yield 'intersections',entry,dict(events=n)
    for a,v in r['ranking'].items():
        yield 'rank_ceiling',a,v


def attach(src,items,records):
    receipts={}
    for k,d in items.items():
        path=W/'native'/(k+'.json')
        receipts[k]=s.digest(path)
        row=read(path,receipts[k])
        assert row['slate']==d['slate'] and row['truth']==d['truth']
        r=read(W/'slates'/(k+'.json'),d['slate'])
        assert set(r['hashes'])==row['scores'].keys()
        prior=read(H/'night17/native'/(k+'.json'),d['native'])
        assert prior['data']['J14']['metrics']==row['scores'][r['hashes'][0]]['metrics']
        done=set()
        scores={}
        for a,h in zip(('J14','swap','shift'),r['hashes'],strict=True):
            m=row['scores'][h]
            src.cache.validate('native',m['metrics'])
            assert m['metrics']['check']<=1e-9 and m['state']==('N17' if h==r['hashes'][0] else 'native')
            fresh=h not in done and a!='J14'
            scores[a]=dict(changed=int(h!=r['hashes'][0]),native=int(fresh),reuse=int(not fresh),
                           seconds=m.get('seconds',0) if fresh else 0,
                           vus=m['metrics']['VUS-PR'],ap=m['metrics']['AP'],f1=m['metrics']['Standard-F1'])
            done.add(h)
        base=scores['J14']['vus']
        for a in ('swap','shift'):
            value=scores[a]['vus']
            scores[a+'_max']=dict(vus=max(base,value),changed=int(value>base),delta=max(0.,value-base))
        for a in ('J14','swap','shift'):
            scores[a]['delta']=scores[a]['vus']-base
        records[k]['ranking']=scores
    path=W/'receipts.json'
    if path.exists():
        assert read(path,s.digest(path))==receipts
    else:
        s.save(path,receipts)
    print('receipt ledger',s.digest(path))


def main():
    src,items,c=setup()
    data=read(W/'measured.json',MEASURE)
    checks=read(W/'check.json',CHECK)
    extra=read(W/'sensitivity.json',SENS)
    assert items.keys()==data.keys()==checks.keys()==extra.keys()
    for k,r in data.items():
        r['sensitivity']=extra[k]
    attach(src,items,data)
    names=sorted({v['source'] for v in data.values()})
    grouped=defaultdict(Counter)
    counts=Counter()
    for k,r in data.items():
        source=f'S{names.index(r["source"]):02}'
        for panel in panels(r):
            counts[panel,source]+=1
            for table,arm,v in fields(r,checks[k]):
                grouped[panel,source,table,arm].update(v)
    prior=read(H/'night17/public3_ledger.json',LEDGER)
    for table in ('ranking','outside'):
        file=H/'night17/public3'/(table+'.csv')
        s.check(file,prior['tables'][file.name])
        for t in csv.DictReader(file.open()):
            panel=t['panel']
            if panel not in ('U350','New472','Full822'):
                continue
            if table=='ranking' and t['arm']=='J14':
                mean=sum(v['vus'] for (p,_,a,b),v in grouped.items() if (p,a,b)==(panel,'rank_ceiling','J14'))/int(t['n'])
                assert abs(mean-float(t['VUS-PR']))<1e-12
            if table=='outside' and t['arm']=='CTX' and t['policy']=='K5':
                for metric,column in [('single','single'),('visible','visible_single'),('normal','normal'),('k','paid')]:
                    assert sum(v[metric] for (p,_,a,b),v in grouped.items() if (p,a,b)==(panel,'outer','ctx'))==int(t[column])
    with (PUB/'cluster.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['panel','source','n','table','arm','measure','total'])
        for (panel,source,table,arm),v in sorted(grouped.items()):
            for metric,x in sorted(v.items()):
                assert math.isfinite(x)
                w.writerow([panel,source,counts[panel,source],table,arm,metric,x])
    print('source rows',sum(map(len,grouped.values())))


if __name__=='__main__':
    main()
