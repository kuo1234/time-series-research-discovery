"""Post-S2 LC1 analysis. Private coordinates stay in the per-file proof ledger."""
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import H,OLD,load,arrays,sha,loc,np
from payment22 import l,LEVELS,JOINT
import capacity22,verify_capacity22

def pools(f,pay,z):
    paid=pay['arms']['LC1']
    assert set(pay['windows'])==set(map(str,f.starts))
    out={('L3b' if k=='slots' else k):{} for k in (*LEVELS,'paid_subset')}
    for i,a in enumerate(f.starts):
        v,u=(z[name][i].tolist() for name in ('z21','z15'))
        traced=list(l.trace(f,a,v))
        geo=[e for e,bad,_ in traced if not bad]
        score=[e for e,bad,better in traced if not bad and better]
        eligible=[e for e in score if e.r is not None]
        groups=l.shortlist(f,a,v,u)
        fixed=[g[0] for g in groups]
        accepted=[e for e in fixed if l.accept_visual(e,v,u)]
        moves=sorted({e for e in eligible for orig in fixed if e.d==orig.d and e.r==orig.r
                     and abs(e.p-orig.p)<=2 and (e.p-e.r)*(orig.p-e.r)>0})
        old=loc.offers(z['z21'][i],a)
        actual=[e for e in accepted if e.p in paid and e.d not in paid]
        row=dict(geometry=geo,score=score,r=eligible,slots=sum(groups,[]),fixed=fixed,
                 accepted=accepted,active=fixed if actual else [],move=moves,two=fixed,
                 offers=[e for e in score if e.p in old])
        rec=pay['windows'][str(a)]['all']
        assert set(row)==set(rec)==set(LEVELS)
        for name,edits in row.items():
            assert [l.Edit(*r) for r in rec[name]]==edits
            out['L3b' if name=='slots' else name][a]=edits
        out['paid_subset'][a]=actual
    assert l.choose(f,out['accepted'])==tuple(paid)==l.slate(f,sum(out['paid_subset'].values(),[]))
    return out

def bounds(f,e,sets):
    result={}
    for name,pool in sets.items():
        limit=2 if name=='two' else 1
        result[name]=capacity22.solve(f,e,pool,limit)
    for a,b in [('geometry','score'),('score','offers'),('score','r'),('r','L3b'),('L3b','fixed'),
                ('r','move'),('move','fixed'),('two','fixed'),('fixed','active'),('fixed','accepted'),
                ('accepted','paid_subset'),('active','paid_subset')]:
        for level,row in result[a].items():
            assert all(row[key]>=result[b][level][key] for key in ('value','forced','combinations'))
    return result

def reasons(f,e,z,sets):
    counts={k:Counter() for k in ('pair','point','miss','flags','windows')}
    labels=('old','gap','fixed','cover','score','r','not_nominated','joint','veto','paid')
    for i,a in enumerate(f.starts):
        fixed,approved,actual=(sets[name][a] for name in ('fixed','accepted','paid_subset'))
        k=len(f.part(a))
        counts['windows'].update(total=1,zero=int(k==0),slots=len(fixed),short=int(len(fixed)<2),
                                 approved=len(approved),edited=len(actual))
        stage={p:-1 for p in range(a,a+61)}
        for edit,bad,better in l.trace(f,a,z['z21'][i].tolist()):
            flags=set(bad)
            if 'near' in flags:
                flags.add('gap')
            if not better:
                flags.add('score')
            if edit.r is None:
                flags.add('r')
            if edit not in fixed:
                flags.add('not_nominated')
            elif edit not in approved:
                flags.add('veto')
            elif edit not in actual:
                flags.add('joint')
            counts['flags'].update(flags)
            j=next(j for j,name in enumerate(labels) if name in flags or name=='paid')
            counts['pair'][labels[j]]+=1
            stage[edit.p]=max(stage[edit.p],j)
        for p,j in stage.items():
            reason=labels[j] if k else 'zero'
            counts['point'][reason]+=1
            if p in e.targets and p not in f.original:
                counts['miss'][reason]+=1
    assert sum(counts['pair'].values())==1525 and sum(counts['point'].values())==305
    assert counts['pair']['paid']==counts['point']['paid']==counts['windows']['edited']
    return counts

def guard(e,o,r,groups):
    def state(row):
        parts=loc.ctx_windows(len(e.ids),row['marks'],row['starts'])
        hit=set()
        edges=set()
        repeat=[]
        for a in row['starts']:
            ids=[int(e.ids[p]) for p in parts[a] if e.ids[p]]
            repeat.append(len(ids)-len(set(ids)))
            hit.update(ids)
            edges.update((a,j) for j in ids if e.size[j]>=61)
        n=sum(not e.ids[p] for p in row['marks'])
        costs=dict(normal=n,repeat_global=25-n-len(hit-e.seen),repeated=25-n-len(hit),
                   repeat_d0=25-n-len(hit-e.initial),repeat_window=sum(repeat))
        exact=e.targets.intersection(row['marks'])
        assert len(exact)==sum(e.size[j]==1 for j in hit-e.seen)
        return hit,edges,exact,costs,repeat
    old,edges,base,cost,before=state(o)
    hit,after,exact,now,local=state(r)
    out=dict(lost=len(old-hit),union_lost=len(old-hit-e.initial),long_edges_lost=len(edges-after),
             exact_gain=len(exact-base),exact_loss=len(base-exact),
             windows_more=sum(x>y for x,y in zip(local,before)))
    for key in cost:
        out[key+'_increase']=int(now[key]>cost[key])
        out[key+'_change']=now[key]-cost[key]
    for name,fixed in [('full',set()),('union',e.initial)]:
        for group,items in groups.items():
            out[name+'_'+group+'_loss']=sum(g<=old|fixed and not g<=hit|fixed for g in items)
        out[name+'_dense_lost']=sum(out[name+'_'+g+'_loss'] for g in groups)
    out['safe']=int(not any(out[k] for k in ('lost','union_lost','long_edges_lost','full_dense_lost',
                       'union_dense_lost')) and all(now[k]<=cost[k] for k in cost))
    return out

def opportunities(e,f,pay,sets):
    targets=e.targets-set(f.original)
    windows=pay['windows']
    rows={}
    eligible={}
    def record(name,offers,approved,paid):
        new=targets.intersection(paid)
        pts={v.p for v in offers}
        allowed={v.p for v in approved}
        assert new<=allowed<=pts
        eligible[name]=pts
        rows[name]=dict(pairs=len(offers),positions=len(pts),windows=len({v.a for v in offers}),
                        offered=len(targets&pts),approved=len(allowed),feasible=len(targets&allowed),
                        paid=len(new),old_overlap=len(pts&set(f.original)))
    for name in windows[str(f.starts[0])]['offer']:
        def collect(field):
            return [l.Edit(*t) for a in f.starts for t in windows[str(a)][field][name]]
        record(name,collect('offer'),collect('approve'),pay['arms'][name])
    for label,pool in sets.items():
        edits=sum(pool.values(),[])
        record('pool/'+label,edits,edits,[])
    for name,pts in eligible.items():
        ref=eligible['LC1']
        rows[name].update(common=len(ref&pts),extra=len(pts-ref),absent=len(ref-pts),
                          unique_targets=len(targets&(pts-ref)),missed_targets=len(targets&(ref-pts)))
    return rows

def inputs(b,k):
    from location21 import loc18
    v=load(OLD/'geometry'/(k+'.json'),b.idx[k]['geometry'])
    o=v['o']
    d0=b.items[k]['centers']
    assert v['case']==b.prev.meta(k)['h']['case']
    e=loc18.Events(b.labels(k)[0].astype(bool),v['case']['boxes'],v['first'],d0)
    f=l.File(len(e.y),tuple(sorted(o['starts'])),tuple(sorted(o['marks'])),tuple(sorted(v['case']['anchors'])))
    z=arrays(JOINT/k/'maps.npz',b.books['joint_cache'][k]['maps'])
    pay=b.outputs('payments',k)
    return e,o,f,z,pay,pools(f,pay,z)

def inspect(b,k):
    import location21 as old
    e,o,f,z,pay,sets=inputs(b,k)
    groups=old.loc18.groups(e)
    slates={a:dict(starts=o['starts'],marks=pts) for a,pts in pay['arms'].items()}
    if 'W22' in b.books:
        w=b.outputs('W22',k)
        slates.update({'transfer/'+a:w[a] for a in b.cfg['transfer']})
    paid,guards={},{}
    for name,row in slates.items():
        q=paid[name]=old.measure(e,o,row,b.items[k]['centers'],groups)
        g=guards[name]=guard(e,o,row,groups)
        assert (q['lost_long_edges'],q['gain_single'],q['lost_single'],q['normal_delta'],q['repeat_delta'],
                q['d0_repeat_delta'])==(g['long_edges_lost'],g['exact_gain'],g['exact_loss'],g['normal_change'],
                                        g['repeat_global_change'],g['repeat_d0_change'])
        assert all(q[group+'_lost_full']==g['union_'+group+'_loss'] for group in groups)
    prev=load(OLD/'location'/(k+'.json'),b.location[k])['data']['paid']
    assert prev['Z0/O']==paid['O'] and prev['Z0/Z21']==paid['L0']
    why=reasons(f,e,z,sets)
    assert why['miss']['paid']==paid['LC1']['gain_single']
    return dict(paid=paid,guard=guards,reasons=why,flow=opportunities(e,f,pay,sets),capacity=bounds(f,e,sets))

def audit(b,k):
    e,o,f,z,pay,sets=inputs(b,k)
    r=load(H/'location'/(k+'.json'),b.receipts[k])
    assert (r['pin'],r['truth'],r['code'],r['key'])==(b.pin,b.items[k]['truth'],b.producer,k)
    data=r['data']['capacity']
    assert data.keys()==sets.keys()
    checked={a:verify_capacity22.inspect(f,e,pool,2 if a=='two' else 1,data[a])
             for a,pool in sets.items()}
    historic=load(OLD/'upper'/(k+'.json'),b.upper[k])['data']
    for a in ('offers','score','geometry'):
        for level in ('free','long','all','cost'):
            prior=historic[f'Z0/{a}/{level}']
            if prior['status']=='OPTIMAL':
                assert prior['value']==data[a][level]['value']
    return dict(receipt=b.receipts[k],checked=checked)

def setup(b):
    b.location=load(OLD/'location/done.json',b.audit['books']['location'])['files']
    return dict(prior=b.audit['books']['location'])

def proofs(b):
    book=load(H/'location/done.json',book_pin)
    assert book['pin']==b.pin and book['code']['capacity22.py']==sha(capacity22.__file__)
    assert book['code']['location22.py']==sha(__file__)
    b.receipts,b.producer=book['files'],book['code']
    b.upper=load(OLD/'upper/done.json',b.audit['books']['upper'])['files']
    assert b.receipts.keys()==b.upper.keys()==set(b.keys)
    return dict(location=book_pin,prior=b.audit['books']['upper'])

if __name__=='__main__':
    from open22 import evaluate
    action,pin,workers,*args=sys.argv[1:]
    if action=='solve':
        assert not args
        evaluate('location',inspect,pin,workers,setup,[capacity22.__file__])
    else:
        assert action=='verify'
        book_pin,=args
        evaluate('witness',audit,pin,workers,proofs,[verify_capacity22.__file__])
