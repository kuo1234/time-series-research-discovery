"""Standalone NIGHT22 archive checks. Python 3.10+, NumPy 1.22+, no project imports."""
import csv,hashlib,io,json,math,re,sys,zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np

TABLES='join flow reasons capacity paid guard source controls jobs cost cache strata reference ranking clusters paired top alarm f1 phase dense transfer'.split()
TEXT='README.md manifest.json locks.json environment.txt tests.txt commands.md decision.md verify_public.py'.split()
ROOT='night22_results_v1/'
N=dict(Full822=822,U350=350,New472=472,New248=248,Stock10=10,WSD86=86,UCR152=152,YAHOO224=224,
       NoYAHOO=568,NoUCR=600,All870=870,Tuning48=48,Distinct805=805)
FULL='Full822'
PRIMARY=('R22','S22')
BASE=['J14','M2','R_FLOOR','P21','T21']
NEW=[a+suffix for a in PRIMARY for suffix in ('','_TAIL','_240','_960','_NO_SHORT','_16','_256','_WRONG','_RANDOM','_REDRAW')]+['S22_2209']
METRICS=('VUS-PR','AP','Standard-F1')
F1={'author':('edges','empty','missed'),'one':('tp11','fp11','fn11'),'point':('tp_points','normal','fn_points')}
CELLS=[m+'/'+p for m in ('Bi','CAP240') for p in ('0.1','points','boxes_points')]
CONTROLS=['equal_'+v for v in ('uniform','V','ink','early','random')]
S0='f0bbf60ab8097029c83e2eca58201737447b7b4054108950b09af7d8736566a9'

def digest(data):
    return hashlib.sha256(data).hexdigest()

def integrity(files,listing):
    assert listing==''.join(digest(files[f])+'  '+f+'\n' for f in sorted(files)).encode()

def unique(items):
    result=dict(items)
    assert len(result)==len(items)
    return result

def parse(name,blob):
    reader=csv.DictReader(io.StringIO(blob.decode('utf8')),strict=True)
    keys=reader.fieldnames
    assert name in TABLES and keys and len(keys)==len(set(keys))
    assert set('version panel arm scope units missing status'.split())<=set(keys)
    assert not set('path key private raw text answer prompt token_ids image filename file_id record_id coordinates position series witness marks'.split())&{k.lower().strip() for k in keys}
    rows=list(reader)
    assert rows
    for r in rows:
        assert None not in r and r['version']=='22.1' and 0<=int(r['missing'])<=int(r['units'])>0
        if r['status']=='OK':
            assert int(r['missing'])==0
        else:
            assert r['status'] in ('NA','NOT_RUN','INCOMPLETE','TECHNICAL','CAPACITY_LIMITED')
            assert r.get('reason') not in (None,'NA','')
        for v in r.values():
            assert v and '..' not in v and re.fullmatch(r'(?:[a-zA-Z0-9][a-zA-Z0-9_./:+-]*|-[0-9][0-9.eE+-]*)',v)
            assert v.lower() not in ('nan','inf','infinity')
            if v.startswith('-'):assert math.isfinite(float(v))
    return rows

def key(r,fields):
    return tuple(r[k] for k in fields.split())

def index(rows,fields):
    return unique([(key(r,fields),r) for r in rows])

def groups(rows,fields):
    out=defaultdict(list)
    for r in rows:out[key(r,fields)].append(r)
    return out

def counts(rows,n):
    assert [int(r['group']) for r in rows]==list(range(len(rows)))
    a=np.array([int(r['units']) for r in rows])
    assert a.min()>0 and a.sum()==n
    return a

def same_groups(rows,ref):
    assert [key(r,'group units') for r in rows]==[key(r,'group units') for r in ref]

def same(v,x):
    if x is None:assert v=='NA'
    else:assert abs(float(v)-x)<1e-9,(v,x)

def check(r,x):
    for k,v in x.items():same(r[k],v)

@lru_cache(None)
def weights(m):
    return np.random.Generator(np.random.PCG64(16)).multinomial(m,[1/m]*m,10000)

def interval(n,x):
    m=len(n)
    assert m and x.shape==n.shape and np.isfinite(x).all()
    mean=x.sum()/n.sum()
    result=dict(mean=mean,units=n.sum(),sources=m,equal=np.mean(x/n))
    if m==1:return dict(result,lo=None,hi=None,p=None,leave_min=None,leave_max=None,trim=None)
    w=weights(m)
    samples=(w*x).sum(1)/(w@n)
    lo,hi=np.quantile(samples,[.025,.975],method='linear')
    p=(1+int(np.count_nonzero(abs(samples-mean)>=abs(mean))))/10001
    omitted=(x.sum()-x)/(n.sum()-n)
    keep=np.ones(m,bool)
    for j in np.argsort(-x,kind='stable')[:2]:
        if x[j]>0:keep[j]=False
    return dict(result,lo=lo,hi=hi,p=p,leave_min=omitted.min(),leave_max=omitted.max(),
                trim=x[keep].sum()/n[keep].sum() if keep.any() else None)

def ranking(t,arms):
    fields='panel arm reference metric'
    parts=groups(t['clusters'],fields)
    pairs=index(t['paired'],fields)
    rank=index(t['ranking'],'panel arm')
    assert parts.keys()==pairs.keys() and len(rank)==len(N)*(len(BASE+NEW)+1)
    actual=index([r for r in t['cache'] if r['scope']=='native'],'panel arm')
    results,values,ns={},{},{}
    for k,rows in parts.items():
        p,a,ref,metric=k
        n=counts(rows,N[p])
        assert np.array_equal(ns.setdefault(p,n),n)
        x=values[k]=np.array([float(r['total']) for r in rows])
        v=results[k]=interval(n,x)
        if ref=='absolute':assert (x>=0).all() and (x<=n+1e-9).all()
        check(pairs[k],v)
        assert sum(int(pairs[k][f]) for f in ('wins','ties','losses'))==N[p]
        for j,row in enumerate(rows):
            same(row['omit'],(x.sum()-x[j])/(N[p]-n[j]) if len(rows)>1 else None)
    assert len(ns[FULL])==23
    expected=set()
    for p,size in N.items():
        for a in BASE+NEW+['ViT4TS']:
            r=rank[p,a]
            assert int(r['units'])==size
            if a not in BASE+arms:
                assert r['status']!='OK' and int(r['missing'])==size
                if a=='ViT4TS':assert r['status']=='NOT_RUN'
                continue
            assert r['status']=='OK'
            cache=actual[p,a]
            assert sum(int(cache[f]) for f in ('fresh','legacy','shared'))==size==int(cache['units'])
            assert 0<=float(cache['max_error'])<=1e-9
            for metric in METRICS:
                k=p,a,'absolute',metric
                expected.add(k)
                same(r[metric],results[k]['mean'])
                refs=[] if a=='J14' else ['J14']
                if a in PRIMARY:refs+=BASE[1:]+[u for u in arms if u.startswith(a+'_')]
                for ref in refs:
                    q=p,a,ref,metric
                    expected.add(q)
                    assert np.allclose(values[q],values[k]-values[p,ref,'absolute',metric],atol=1e-9,rtol=0)
            z=results[p,a,'absolute','VUS-PR']
            check(r,{f:z[f] for f in ('lo','hi','sources')})
            for j in (69,70):
                same(r[f'reach{j}'],int(z['mean']>=j/100))
                same(r[f'over{j}'],int(z['mean']>j/100))
                same(r[f'lower{j}'],int(z['lo']>j/100) if z['lo'] is not None else None)
        if 'S22' in arms:
            for f in METRICS:
                x,y,u,v=[values[p,a,'absolute',f] for a in ['R22','S22','R22_TAIL','S22_TAIL']]
                for a,d in dict(signed_distance=y-x,signed_tail=v-u,energy_readout=x-u,
                                signed_readout=y-v,interaction=y-x-v+u).items():
                    k=p,a,'contrast',f
                    expected.add(k)
                    assert np.allclose(values[k],d,atol=1e-9,rtol=0)
    assert expected==parts.keys()
    same(rank[FULL,'J14']['VUS-PR'],.6671333265465389)
    same(rank['U350','J14']['VUS-PR'],.6948496263364365)
    pvals={a:results[FULL,a,'J14','VUS-PR']['p'] if a in arms else 1. for a in PRIMARY}
    strata=index([r for r in t['strata'] if r['scope'] in ('pure_long','pure_short','mixed')],'arm scope')
    gates={}
    for a in PRIMARY:
        if a not in arms:continue
        def row(p=FULL,ref='J14',metric='VUS-PR'):return results[p,a,ref,metric]
        adj=min(1.,max(pvals[a],2*min(pvals.values())))
        same(pairs[FULL,a,'J14','VUS-PR']['holm2'],adj)
        inc=row()['mean']>=.003 and row(ref=a+'_WRONG')['mean']>0
        inc=inc and all(row(p)['mean']>0 for p in ('New472','New248','NoUCR','NoYAHOO'))
        slices=[strata[a,z] for z in ('pure_long','pure_short','mixed')]
        assert sum(int(r['units']) for r in slices)==822
        stable=inc and row()['lo']>0 and adj<.05 and row()['leave_min']>0 and row('U350')['mean']>=0
        stable=stable and all(row(metric=f)['mean']>=0 for f in METRICS[1:]) and all(float(r['delta'])>=0 for r in slices)
        gates[a]=dict(increment=bool(inc),stable=bool(stable))
    bounds=index([r for r in t['reference'] if r['scope']=='optimistic'],'panel arm')
    assert len(bounds)==len(arms)*len(N)
    for (p,a),r in bounds.items():
        h=int(r['h'])
        assert h+int(r['unchanged'])==N[p] and 0<=h<=N[p]
        same(r['actual'],float(rank[p,a]['VUS-PR']))
        same(r['required_mean'],(.7-float(rank[p,'J14']['VUS-PR']))*N[p]/h if h else None)
        assert float(r['actual'])<=float(r['ceiling'])+1e-9<=1+2e-9
        same(r['possible70'],int(float(r['ceiling'])>.70))
    return gates

def alarms(t,arms):
    fields='panel arm scope'
    base=index([r for r in t['alarm'] if r['reference']=='absolute'],fields)
    by=groups([r for r in t['f1'] if r['reference']=='absolute'],fields)
    assert len(base)==len(N)*6*(2+len(arms)) and base.keys()==by.keys()
    macro={}
    source=groups([r for r in t['clusters'] if r['arm']=='J14' and r['metric']=='VUS-PR'
                   and r['reference']=='absolute'],'panel')
    for k,rows in by.items():
        panel,a,scope=k
        assert scope in CELLS and a in ['J14','M2']+arms
        counts(rows,N[panel])
        same_groups(rows,source[panel,])
        r=base[k]
        assert int(r['units'])==N[panel]
        for field in ('boxes','events','points','truth_points','normal_total',*sum(F1.values(),())):
            same(r[field],sum(int(v[field]) for v in rows))
        for metric,names in F1.items():
            result=[]
            for v in rows:
                tp,fp,fn=[int(v[f]) for f in names]
                assert min(tp,fp,fn)>=0
                result.append(2*tp/(2*tp+fp+fn) if tp else 0.)
                same(v[metric],result[-1])
            same(r[metric],np.mean(result))
            macro[k,metric]=np.array(result)
        assert int(r['normal'])+int(r['tp_points'])==int(r['points'])
        assert int(r['tp11'])+int(r['fp11'])==int(r['boxes'])
        assert int(r['tp11'])+int(r['fn11'])==int(r['events'])
        if scope.endswith('points'):
            ref=base[panel,'M2',scope.split('/')[0]+'/0.1']
            assert r['points']==ref['points'] and int(r['same_points'])==N[panel]
            if scope.endswith('boxes_points'):assert r['boxes']==ref['boxes'] and int(r['same_boxes'])==N[panel]
    diff=index([r for r in t['f1'] if r['reference']!='absolute'],fields+' reference metric')
    deltas=index([r for r in t['alarm'] if r['reference']!='absolute'],fields+' reference kind')
    assert len(diff)==len(deltas)==6*(2+len(arms))*2*3
    ok=defaultdict(list)
    for scope in CELLS:
        for a in ['M2','J14']+arms:
            for ref in ['M2','J14']:
                k=FULL,a,scope
                old=FULL,ref,scope
                row,prior=base[k],base[old]
                estimates={}
                for f in F1:
                    x=macro[k,f]-macro[old,f]
                    assert len(x)==23
                    z=estimates[f]=interval(np.ones(len(x),int),x)
                    check(diff[k+(ref,f)],z)
                gain,dense,edge=[deltas[k+(ref,label)] for label in ('gain_loss','dense','parent_edges')]
                assert int(gain['normal_add'])-int(gain['normal_drop'])==int(row['normal'])-int(prior['normal'])
                assert edge['edges']==prior['edges'] and int(edge['lost_long'])>=int(gain['lost_contact_long'])
                if ref=='M2' and a in PRIMARY and not scope.endswith('boxes_points'):
                    safe=estimates['author']['lo']>0 and estimates['one']['mean']>=0 and estimates['point']['mean']>=0
                    safe=safe and int(row['normal'])<int(prior['normal']) and int(row['empty'])<=int(prior['empty'])
                    safe=safe and int(gain['less_long'])==int(edge['lost_long'])==0
                    for f in ('contact','peak','raw'):
                        safe=safe and all(int(gain['lost_'+f+'_'+g])==0 for g in ('single','short2','long'))
                        safe=safe and all(int(dense[f+g+'_lost'])==0 for g in ('','_gap1','_gap2_4','_gap5_59','_gap60_239'))
                    ok[a].append(safe)
    return {a:len(v)==4 and all(v) for a,v in ok.items()}

def bound(r,rows,baseline):
    counts(rows,int(r['units']))
    for f in ('net','joint','forced'):same(r[f],sum(int(x[f]) for x in rows))
    net=[int(x['net']) for x in rows]
    assert all(0<=int(x['joint'])<=int(x['forced']) and int(x['net'])>=0 for x in rows)
    assert int(r['joint'])==int(r['upper'])==baseline+sum(net)
    assert all(int(r[k])==0 for k in ('gap','infeasible','unresolved'))
    assert sum(int(r[k]) for k in ('unchanged','one','multiple'))==int(r['units'])
    pos=sum(n>0 for n in net)
    leave=sum(net)-max(net)
    check(r,dict(sources_positive=pos,leave_min=leave))
    if r['scope']=='strict':same(r['reachable'],int(sum(net)>=10 and pos>=3 and leave>0))

def flow(row,slots):
    assert int(row['units'])==822
    assert int(row['positions'])>=int(row['offered'])>=int(row['feasible'])>=int(row['paid'])>=0
    assert 0<=int(row['windows'])<=min(4110,int(row['positions']))
    assert int(row['common'])+int(row['extra'])==int(row['positions'])
    assert int(row['common'])+int(row['absent'])==slots
    assert min(int(row[f]) for f in ('common','extra','absent'))>=0
    if row['arm']=='LC1':assert int(row['common'])==slots

def locations(t):
    paid=index(t['paid'],'panel arm')
    guards=index(t['guard'],'panel arm')
    src=groups(t['source'],'panel arm scope')
    source=groups([r for r in t['clusters'] if r['arm']=='J14' and r['metric']=='VUS-PR'
                   and r['reference']=='absolute'],'panel')
    for (panel,_,_),rows in src.items():same_groups(rows,source[panel,])
    assert guards.keys()==paid.keys()
    for (p,a),r in paid.items():
        g=guards[p,a]
        parts=src[p,a,'paid']
        counts(parts,N[p])
        assert int(r['units'])==int(g['units'])==N[p]
        assert int(r['paid'])==25*N[p]==sum(int(r[f]) for f in ('normal','repeat_global','new'))
        assert int(r['single'])==int(r['within0'])<=int(r['within1'])<=int(r['within2'])
        for k,f in [('joint','single'),('gain','gain_single'),('loss','lost_single'),('normal','normal'),
                    ('repeat','repeat_global'),('net','net'),('paid','paid'),('edits','edits')]:
            same(r[f],sum(int(x[k]) for x in parts))
        assert int(r['net'])==int(r['single'])-int(paid[p,'O']['single'])==int(r['gain_single'])-int(r['lost_single'])
        assert r['lost_long_edges']==g['long_edges_lost'] and r['lost_single']==g['exact_loss']
        net=[int(x['net']) for x in parts]
        check(r,dict(leave_min=sum(net)-max(net),sources_positive=sum(x>0 for x in net)))
        assert int(g['unsafe'])==N[p]-int(g['safe'])
        if a in CONTROLS:assert r['edits']==paid[p,'LC1']['edits']
    for p in N:
        assert all((p,a) in paid for a in ('LC1','O','L0',*CONTROLS))
    check(paid[FULL,'O'],dict(single=671,visible_single=977,paid=20550))
    check(paid[FULL,'L0'],dict(single=675,gain_single=32,lost_single=28))
    capacity=index(t['capacity'],'arm scope')
    assert len(capacity)==55
    for (a,level),r in capacity.items():
        assert int(r['units'])==822 and level in ('free','long','all','cost','strict')
        bound(r,src[FULL,a,'bound/'+level],671)
    for a,n in [('offers',690),('score',706),('geometry',711)]:same(capacity[a,'cost']['joint'],n)
    for a,n in [('ten',838),('expanded',844),('four',714)]:
        r,=[r for r in t['transfer'] if r['arm']=='Z1/'+a and r['scope']=='prior_bound']
        same(r['joint'],n)
    for r in t['transfer']:
        if r['scope']=='actual' and r['status']=='OK':
            same(r['stop'],int(int(r['lost_edges'])>0))
            assert sum(int(v) for k,v in r.items() if '_to_' in k)==int(r['targets'])
    for label,n in [('pair',1525*822),('point',305*822),('miss',306)]:
        assert sum(int(r['count']) for r in t['reasons'] if r['scope']==label)==n
    flows=index(t['flow'],'arm')
    check(flows['L0',],dict(offered=69,feasible=38,paid=32))
    for (a,),r in flows.items():
        flow(r,int(flows['LC1',]['positions']))
        if not a.startswith('pool/'):same(r['paid'],int(paid[FULL,a]['gain_single']))
    for r in t['controls']:
        assert int(r['additional_requests'])==int(r['additional_tokens'])==0
        if int(r['matched']):assert r['edits']==paid[r['panel'],'LC1']['edits']
    z,g=paid[FULL,'LC1'],guards[FULL,'LC1']
    safe=int(g['unsafe'])==0
    if safe:
        assert not any(int(g[f]) for f in ('lost','union_lost','long_edges_lost','full_dense_lost','union_dense_lost',
            'normal_increase','repeat_global_increase','repeat_d0_increase','repeat_window_increase','repeated_increase'))
    return safe and int(z['net'])>=10 and int(z['sources_positive'])>=3 and int(z['leave_min'])>0 and all(
        int(z['single'])>int(paid[FULL,a]['single']) for a in ('L0',*CONTROLS))

def decisions(t,arms):
    rank=ranking(t,arms)
    alarm=alarms(t,arms)
    loc=locations(t)
    return dict(ranking=rank,alarm=alarm,location=loc,
                overall=loc and any(rank[a]['stable'] and alarm[a] for a in rank))

def timeline(locks):
    names='S0 device22 probe bank1_request hold1_json queue1_json queue2_json queue3_json resume1_request bank_done_json resume1_json directbank1 bank S1 S2'
    times=[locks[k]['utc'] for k in names.split()]
    assert all(t<u for t,u in zip(times,times[1:]))

def audit(files):
    assert __debug__ and set(files)==set(TEXT)|{f+'.csv' for f in TABLES}
    m=json.loads(files['manifest.json'],object_pairs_hook=unique)
    locks=json.loads(files['locks.json'],object_pairs_hook=unique)
    assert m['line']=='night22' and m['deployment'] is False and m['privacy_reviewed'] is True
    assert m['files']=={f:digest(x) for f,x in files.items() if f!='manifest.json'}
    assert m['panels']==N and m['version']=='22.1' and m['holm']==2
    assert locks['S0']['sha256']==S0 and locks['S2']['sha256']==m['opening']
    timeline(locks)
    assert locks['bank_done_json']['sha256']=='50d1f4ef066d62679389619749714502989b6d4d19989a5fcc84254059d1bbe9'
    assert locks['bank']['sha256']=='44d62d0a2baf8ee3127853d59d8550684941a3a1e9159802654f039838706026'
    for a,b in [('P22','S0'),('S0','LC1'),('LC1','joint'),('joint','S1'),('S1','S2'),('S2','ledger')]:
        assert locks[a]['utc']<locks[b]['utc']
    for v in locks.values():assert re.fullmatch('[0-9a-f]{64}',v['sha256']) and v['utc']>0
    t={k:parse(k,files[k+'.csv']) for k in TABLES}
    assert m['rows']=={k:len(v) for k,v in t.items()}
    assert m['arms']==[a for a in NEW if 'S22' not in m['omissions'] or a.startswith('R22') and a!='R22_REDRAW']
    join=index(t['join'],'panel')
    for p,n in [('All870',870),('Joint120',120)]:
        check(join[p,],dict(units=n,window_count=5*n,pairs=1525*n,unmatched=0))
    for r in t['top']:
        if r['scope'].startswith('top1/'):
            assert abs(float(r['exits'])-float(r['below'])-float(r['tied']))<1e-6
        elif r['pairs']!='NA':
            assert int(r['new_cost2'])-int(r['old_cost2'])==int(r['strict_delta2'])+int(r['tie_delta2'])
    for r in t['reference']:
        if r['changed']!='NA':
            assert int(r['kept'])+int(r['exits'])==int(r['before'])
            assert int(r['kept'])+int(r['entries'])==int(r['after'])
            assert int(r['changed'])<=int(r['points'])
    cases=defaultdict(int)
    for r in t['dense']:
        if r['panel']=='Synthetic' and r['paid']!='NA':
            assert int(r['submitted'])+int(r['rejected'])==int(r['cases'])==int(r['units'])
            assert 0<=int(r['normal'])<=int(r['paid'])<=2*int(r['cases'])
            assert 0<=int(r['exact'])<=int(r['within1'])<=int(r['within2'])<=int(r['singles'])
            if not r['scope'].endswith('/offer'):assert int(r['paid'])==2*int(r['cases'])
            cases[r['scope'].split('/')[0]]+=int(r['cases'])
    assert cases==dict(main=12600*84,length=240*66,position=300*66)
    for a,v,both in zip(('P21','T21'),(3,5),(63,81)):
        r,=[x for x in t['phase'] if x['arm']==a and x['scope']=='legacy/60/4/aligned']
        check(r,dict(units=42,first=v,frames=126,intersect_frames=both))
    jobs=index(t['jobs'],'arm')
    assert len(jobs)==16
    for r in jobs.values():assert int(r['completed'])+int(r['missing'])==int(r['units'])
    native=[r for r in t['cache'] if r['panel']=='All870' and r['scope']=='native']
    assert sum(int(r['units']) for r in native)==int(jobs['RANK',]['completed'])==870*26
    assert sum(int(r['repeats']) for r in native)==42*22
    for r in native:same(r['repeats'],42 if r['arm'] in ['J14',*NEW] else 0)
    replicas=index([r for r in t['cache'] if r['scope']=='cross_device'],'arm')
    check(replicas['bank',],dict(units=852,batches=46575,repeat=5619,images_different=0))
    assert 0<=float(replicas['bank',]['max_abs'])<=.001
    independent,=[r for r in t['cache'] if r['scope']=='independent']
    check(independent,dict(units=870,inputs=852,comparisons=870*18,curves=870*6,mismatches=0))
    for r in t['cost']:
        assert int(r['requests'])==int(r['tokens'])==0
        if r['frames']!='NA':assert int(r['frames'])+int(r['padding'])==32*int(r['batches'])
    outcome=decisions(t,m['arms'])
    assert m['decision']==outcome
    return outcome

def verify(path):
    with zipfile.ZipFile(path) as z:
        names={ROOT+f for f in [*TEXT,'SHA256SUMS',*(x+'.csv' for x in TABLES)]}
        assert len(z.namelist())==len(names) and set(z.namelist())==names
        assert all(0<i.file_size<100_000_000 for i in z.infolist()) and z.testzip() is None
        files={n[len(ROOT):]:z.read(n) for n in names}
    listing=files.pop('SHA256SUMS')
    integrity(files,listing)
    return audit(files)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    print('VERIFIED',json.dumps(verify(sys.argv[1]),sort_keys=True))
