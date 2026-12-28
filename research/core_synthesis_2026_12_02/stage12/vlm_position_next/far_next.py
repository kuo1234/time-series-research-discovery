"""Post-opening only: nested, cost-constrained position pools and far-site witnesses."""
from collections import defaultdict
from itertools import product
from open_next import *
from bounds import Optimizer, ordered, classify


def stats(c,ps,far):
    m=c.metrics(ps)
    x=set(ps)&c.outside
    return dict(S=m['single'],Z=len(x),F=len(x&far),normal=m['normal'],repeat=m['repeat'],
                new=m['new'],**classify(c,ps))


def relaxed(op,x,bits):
    """Independently test edit, quota, edge and cost relaxations for one site."""
    c=op.c
    edit,quota,edge,cost=bits
    k=25 if edit else 2
    edges=set() if edge else c.edges(c.o)
    required=c.hit(c.o)
    rows=op.base[:305]+op.base[310:]+[(dict.fromkeys(range(305),1),25,25),({op.ix[x]:1},1,1)]
    if not quota:
        rows+=op.base[305:310]
    rows+=op.rules(required,edges,k,2)
    if not cost:
        rows+=[(op.normal,0,op.o['normal']),(op.benefit,25-op.o['repeat'],25)]
    ps,value=op.linear(rows,np.zeros(op.size),1)
    if ps is not None:
        assert x in ps and len(ps)==25 and ctl.spaced(ps)
        assert edges<=c.edges(ps) and required<=c.hit(ps)
        if not quota:
            assert Counter(c.win[p] for p in ps)==c.quota
        if not edit:
            assert max(Counter(c.win[p] for p in set(ps)-set(c.o)).values())<=2
        m=c.metrics(ps)
        assert cost or m['normal']<=op.o['normal'] and m['repeat']<=op.o['repeat']
    op.log.append(dict(relax=bits,force=x,objective=value,bound=value,points=ps,
                       status='infeasible' if ps is None else 'optimal'))
    return ps is not None


def endpoint(op,subset,what,sense,S):
    """Fix one optimal margin in a second MILP; compare to lexicographic DP."""
    c=op.c
    m=op.o
    if not subset:
        return op.get(c.pos,mode='safe')['ps']
    req,edges=c.hit(c.o),c.edges(c.o)
    rows=op.base+op.rules(req,edges,2,2)+[(op.normal,0,m['normal']),(op.benefit,25-m['repeat'],25)]
    short={op.ix[x]:1 for x in c.visible_single}
    other={op.ix[x]:1 for x in subset}
    goal=np.zeros(op.size)
    goal[list(other)]=sense
    if what=='firstF':
        first,top=op.linear(rows,goal,1)
        assert len(set(first)&subset)==top
        op.log.append(dict(endpoint='F_alone',objective=top,bound=top,status='optimal',points=first))
        rows.append((other,top,top))
        goal[:]=0
        goal[list(short)]=1
        weights={x:1+26*int(x in subset) for x in c.visible_single}
    else:
        rows.append((short,S,S))
        weights={x:26+sense*int(x in subset) for x in c.visible_single}
    ps,value=op.linear(rows,goal,1)
    c.valid(ps,'P3')
    r=c.metrics(ps)
    assert r['normal']<=m['normal'] and r['repeat']<=m['repeat']
    v=ordered(c,set(c.pos),req,edges,2,2,(m['normal'],m['repeat']),None,weights)
    assert v==sum(weights.get(p,0) for p in ps)
    assert value==(r['single'] if what=='firstF' else sense*len(set(ps)&subset))
    assert r['single']==S if what!='firstF' else len(set(ps)&subset)==top
    op.checks['fixed_margin']+=1
    op.log.append(dict(endpoint=what,sense=sense,subset=digest(sorted(subset)),points=ps,objective=v,
                       secondary=value,bound=v,status='optimal'))
    return ps


def analyze(c,b,x,d):
    op=Optimizer(c)
    o=op.o
    prev=prior(d,'bounds')
    original=prev['summary']['capacity']
    full=set(c.pos)
    local={p for p in c.outside if all(abs(p-y)>2 for y in c.o if c.win[p]==c.win[y])}
    far=c.far
    outside=c.outside
    halo={p for p in full if any(c.win[p]==c.win[y] and abs(p-y)<=2 for y in c.o)}
    broad=c.u|halo
    global_near=c.u|{p for p in full if any(abs(p-y)<=2 for y in c.o)}
    pools=dict(U=c.u,near=broad,global_near=global_near,full=full,no_far=full-far,only_far=global_near|far,
               no_local_far=full-local,only_local_far=broad|local)
    for a,offers in x['offers'].items():
        for n in (1,2):
            add={p for row in offers for p in row[:n]}
            pools['O_'+a+str(n)]=set(c.o)|add
            pools['U_'+a+str(n)]=c.u|add
    caps={}
    evidence={}
    summary=Counter()
    hits=c.hit(c.o)
    for ov in [False,True]:
        for name in [*pools,'one_edit','one_out']:
            r=op.get(pools.get(name,full),ov=ov,mode='safe',edits=1 if name=='one_edit' else 2,
                     outer=1 if name=='one_out' else 2)
            tag=('OV/' if ov else 'O/')+name
            row=dict(feasible=int(r is not None),infeasible=int(r is None))
            if r is not None:
                ps=r['ps']
                row.update(stats(c,ps,far),base=o['single'],gain=r['single']-o['single'],
                           opportunity=int(r['single']>o['single']))
                assert c.d0|hits<=c.d0|c.hit(ps)
                assert all(not g<=c.d0|hits or g<=c.d0|c.hit(ps) for g in c.dense)
            caps[tag]=row
            old=('OV_safe/' if ov else 'O_safe/')+{'one_out':'U_free1','near':'U_near2'}.get(name,name)
            if old in original:
                assert row['feasible']==original[old]['feasible']
                assert row.get('S',0)==original[old].get('single',0)
    S=caps['O/full']['S']
    assert S==original['O_free/full']['single']
    for tag,r in caps.items():
        if tag.startswith('O/'):
            assert r['feasible'] and r['S']<=S
            r.update(remaining=S-r['S'],remaining_files=int(S>r['S']))
    # Parent cache used an identical O key whenever the visible singles were
    # already exhausted. Identify the actual saved full witness by pool hash.
    oldps=next(r['points'] for r in prev['proofs'] if r['mode']=='safe' and r['pool']==digest(c.pos)
               and r['guard']=='O' and r['goal']=='S' and r['edits']==2 and r['force'] is None and r['outer']==2)
    c.valid(oldps,'P3')
    assert all(c.metrics(oldps)[k]<=o[k] for k in ('normal','repeat'))
    evidence['parent']=stats(c,oldps,far)
    assert evidence['parent']['S']==S and evidence['parent']['Z']==original['O_safe/full']['z']
    for label,subset in [('Z',outside),('F',far),('same_window_F',local)]:
        for sense in [-1,1]:
            name=label+('_min' if sense<0 else '_max')
            ps=endpoint(op,subset,label,sense,S)
            evidence[name]=stats(c,ps,subset if label=='same_window_F' else far)
    evidence['firstF']=stats(c,endpoint(op,far,'firstF',1,S),far)
    assert evidence['F_min']['F']<=evidence['parent']['F']<=evidence['F_max']['F']<=evidence['firstF']['F']
    assert evidence['Z_min']['Z']<=evidence['parent']['Z']<=evidence['Z_max']['Z']
    cross=defaultdict(Counter)
    offers={p for pair in x['offers']['V'] for p in pair}
    protected={p for p in c.o if c.at[p] in c.groups[0]}
    for p in sorted(outside):
        near=min(abs(p-y) for y in c.o)
        label='far' if p in far else str(near)
        direct=any(abs(p-y)<3 for y in protected)
        for mode in ('free','safe'):
            hit=op.get(full,force=p,mode=mode)
            possible=hit is not None
            best=possible and hit['single']==S
            must=best and op.get(full-{p},mode=mode)['single']<S
            assert not possible or not direct
            z=dict(total=1,possible=int(possible),impossible=int(not possible),best=int(best),required=int(must),
                   optional=int(best and not must),below=int(possible and not best),direct=int(direct))
            for key in (mode+'_all',mode+'_'+label,mode+'_'+label+('_proposed' if p in offers else '_missed')):
                cross[key].update(z)
            if mode=='free' and not possible and not direct:
                outcome={}
                for bits in product((0,1),repeat=4):
                    ok=relaxed(op,p,bits)
                    outcome[bits]=ok
                    cross['relax_'+''.join(map(str,bits))].update(total=1,possible=int(ok),impossible=int(not ok))
                assert not outcome[0,0,0,1]
                assert all(not v or all(outcome[y] for y in outcome if all(i<=j for i,j in zip(bits,y)))
                           for bits,v in outcome.items())
                few=min([sum(k) for k,v in outcome.items() if v],default=5)
                summary['relax_min_'+str(few)]+=1
                summary['relaxed_cases']+=1
                summary['unresolved']+=int(few==5)
    assert cross['free_all']['possible']==prev['summary']['witness_checks']['solver'].get('possible',0)
    summary.update(op.checks)
    summary.update(files=1,timeout=0,seam_different=len(local^far),gap=0,
                   old_checks=1,full_witness_S=S,full_witness_Z=evidence['parent']['Z'])
    return dict(capacity=caps,far=evidence,conflicts=dict(cross),witness_checks=dict(main=summary)),op.log


def run(part,count):
    src,items=setup()
    stats=Counter()
    for k in sorted(items)[part::count]:
        d=items[k]
        path=WORK/'capacity'/(k+'.json')
        if path.exists():
            continue
        c,_,b,x=load(src,d)
        rows,proof=analyze(c,b,x,d)
        s.save(path,dict(reg=os.environ['REG_NEXT'],parent=d['current'],truth=d['truth'],
                         rows=rows,proof=proof,seal=digest(proof)))
        stats.update(rows['witness_checks']['main'])
    print(part,dict(stats))


if __name__=='__main__':
    run(*map(int,sys.argv[1:]))
