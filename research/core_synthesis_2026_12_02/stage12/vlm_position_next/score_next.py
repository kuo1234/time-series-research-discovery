"""Exact rollback and protected single-swap comparisons on historical envelopes."""
from itertools import product
from collections import defaultdict
from open_next import *
import flanks_next as flank


def supply(c,x,b):
    offers=x['offers']
    rows=defaultdict(Counter)
    empty=defaultdict(Counter)
    overlap=defaultdict(Counter)
    v=set(sum(offers['V'],[]))&c.outside
    for a,ranks in offers.items():
        y=set(sum(ranks,[]))&c.outside
        overlap[a].update(both=len(v&y),V_only=len(v-y),other_only=len(y-v),
                          neither=len(c.outside-v-y),union=len(y|v),far_union=len((y|v)&c.far))
        for j,((p,q),w) in enumerate(zip(ranks,b['windows'])):
            events=c.hit(w['positions'])
            kind='empty' if not events else 'fresh' if events-c.ignored else 'covered'
            gap=abs(q-p)
            band=str(gap) if gap<3 else '3_5' if gap<=5 else '6_15' if gap<=15 else '16plus'
            for tag,ps in [('1',[p]),('second',[q]),('2',[p,q])]:
                key=a+tag
                z=rows[key]
                fresh=c.outside.intersection(ps)
                count=sum(t not in c.u for t in ps)
                normal=sum(not c.at[t] for t in ps)
                valid=sum((w['sites']>>(t-w['start']))&1 for t in ps)
                z.update(windows=1,points=len(ps),valid=valid,known=len(ps)-count,outside=count,
                         normal=normal,single=len(c.visible_single.intersection(ps)),outside_single=len(fresh),
                         far=len(fresh&c.far),together=int(x['together'][a][j]) if len(ps)==2 else valid,
                         gap_sum=gap)
                z['gap_'+band]+=1
                z['outside_'+band]+=count
                z['hits_'+band]+=len(fresh)
                r=empty[key]
                for name,num in dict(windows=1,points=len(ps),normal=normal,outside=count,
                                     outside_single=len(fresh)).items():
                    r[kind+'_'+name]+=num
    return dict(supply=rows,empty=empty,overlap=overlap)


def compressed(c,o,options,selected):
    """Each representative has the same scores, decisions and seam compatibility."""
    groups={}
    for d,p in options:
        ps=tuple(sorted(set(o)-{d}|{p}))
        key=(frozenset(c.hit(ps)),frozenset(c.edges(ps)),sum(not c.at[y] for y in ps),
             p==selected,p not in c.u,p in c.outside,p in c.far,
             min(2,ps[0]-c.win[p]),min(2,c.win[p]+60-ps[-1]),
             tuple(min(3,min(abs(i-j) for j in ps)) for i in sorted(c.visible_single)))
        if key not in groups:
            groups[key]=[ps,p==selected,0]
        groups[key][2]+=1
    return list(groups.values())


def one_swap(c,old,opts,actual,base):
    """Condition on exact windows, exclude incompatible products, weight by multiplicity."""
    choices=[]
    for o,pairs in zip(old,opts):
        ins=set(actual).intersection(c.win[o[0]]+i for i in range(61))-set(o)
        if not ins:
            choices.append([(o,True,1)])
        else:
            chosen,=ins
            choices.append(compressed(c,o,pairs,chosen))
    points={}
    weights={}
    states={}
    rejected=0
    for i,rows in enumerate(product(*choices)):
        ps=sum((r[0] for r in rows),())
        count=1
        for r in rows:
            count*=r[2]
        if not ctl.spaced(ps):
            rejected+=count
            continue
        name=str(i)
        points[name]=ps
        weights[name]=count
        states[name]=all(r[1] for r in rows)
    m,g=flank.evaluate(c,points)
    def mean(z):
        return flank.average((r,weights[k]) for k,r in z.items())
    out=Counter(legal=sum(weights.values()),rejected=rejected)
    proof={}
    for label in ('donor','reselect'):
        eligible=[k for k in points if label=='reselect' or states[k]]
        safe=[k for k in eligible if not g[k]['unsafe']]
        assert eligible
        out[label+'_unprotected']=max(m[k]['single'] for k in eligible)
        out[label+'_feasible']=int(bool(safe))
        out[label+'_infeasible']=int(not safe)
        if safe:
            take=min(safe,key=lambda k:(-m[k]['single'],points[k]))
            proof[label]=points[take]
            out[label+'_S']=m[take]['single']
            out[label+'_base']=base['single']
            out[label+'_gain']=m[take]['single']-base['single']
            out[label+'_Z']=m[take]['outside_single']
        out[label+'_fallback']=base['single']+out[label+'_gain']
    assert out['donor_fallback']<=out['reselect_fallback']
    return mean(m),mean(g),out,proof


def score(c,b,x,d):
    old=ctl.partition(c.starts,c.o)
    prev=prior(d,'score')
    data=supply(c,x,b)
    data['fixed']=prev['summary']['fixed']
    totals,guards=flank.evaluate(c,x['paid'])
    for arm in ('O','V','L','U_V2'):
        assert all(totals[arm][k]==v for k,v in prev['summary']['paid'][arm].items())
    a,totals['matched'],guards['matched'],proof=flank.analyze(c,b,x,prev)
    data.update(a)
    adoption={}
    proof['swaps']={}
    cache={}
    for arm,pairs in x['valid'].items():
        policy,tag=arm.split('_')
        ps=x['paid'][arm]
        n=int(tag[-1])
        offered=[r[:n] for r in x['offers'][tag[:-1]]]
        actual=set(ps)-set(c.o)
        fallback=x['states'][arm]=='seam_fallback'
        proposed={p for _,_,p in x['attempts'][arm]}
        assert actual==(set() if fallback else proposed)
        legal={p for row in pairs for _,p in row}
        assert proposed<=legal
        row=Counter(proposals=5*n,eligible=len(legal),legal_pairs=sum(map(len,pairs)),
            eligible_Z=len(legal&c.outside),attempts=len(proposed),attempted_Z=len(proposed&c.outside),
            accepted=len(actual),accepted_Z=len(actual&c.outside),accepted_F=len(actual&c.far),
            first=sum(v[0] in actual for v in offered),second=sum(p in actual for v in offered for p in v[1:]),
            fallback=int(fallback),unchanged=int(not actual),no_option=sum(not v for v in pairs),
            same_as_V=int(ps==x['paid']['V']),requests=0)
        if policy=='far':
            assert all(min(abs(p-q) for q in c.o)>=3 for p in legal)
        for w,z,offer in zip(b['windows'],pairs,offered):
            events=c.hit(w['positions'])
            kind='empty' if not events else 'fresh' if events-c.ignored else 'covered'
            picked=set(offer)&actual
            row[kind+'_swaps']+=len(picked)
            row[kind+'_normal']+=sum(not c.at[p] for p in picked)
            row[kind+'_paid_normal']+=sum(not c.at[p] for p in set(w['positions'])&set(ps))
        key=(tuple(ps),tuple(tuple(map(tuple,v)) for v in pairs))
        if key not in cache:
            cache[key]=one_swap(c,old,pairs,ps,totals['O'])
        random='expect_'+arm
        totals[random],guards[random],joint,proof['swaps'][arm]=cache[key]
        row.update(joint)
        adoption[arm]=row
        assert row['accepted']==row['first']+row['second']==totals[random]['edits']==totals[arm]['edits']
        assert row['donor_unprotected']>=totals[arm]['single']
    data.update(adoption=adoption,paid=totals,guards=guards)
    return data,proof


def run(part,count):
    src,items=setup()
    stats=Counter()
    for k in sorted(items)[part::count]:
        d=items[k]
        path=WORK/'score'/(k+'.json')
        if path.exists():
            continue
        c,_,b,x=load(src,d)
        rows,proof=score(c,b,x,d)
        s.save(path,dict(reg=os.environ['REG_NEXT'],parent=d['current'],truth=d['truth'],
                         rows=rows,proof=proof,seal=digest(proof)))
        if 'Full822' in d['panels']:
            stats.update({a:rows['paid'][a]['single'] for a in ('O','V','A3','matched','far_V2','any_V2')})
    print(part,dict(stats))


if __name__=='__main__':
    run(*map(int,sys.argv[1:]))
