"""After opening: distinct events, one-slot enumeration and fixed-budget window bounds."""
from collections import Counter
from itertools import pairwise
from hashlib import sha256
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
import opening as op

ARMS='stay other raw smooth local near far early late'.split()
LEVELS=('free','long','all')
KINDS=('single','short2','long')


class Events:
    def __init__(self,y,r):
        self.id=y*np.cumsum(np.diff(np.r_[0,y])==1)
        self.span=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2)
        self.length=np.bincount(self.id)
        self.length[0]=0
        assert np.array_equal(np.diff(self.span).ravel(),self.length[1:])
        self.groups=[set(np.flatnonzero(g)) for g in (self.length==1,(self.length>1)&(self.length<=60),self.length>60)]
        self.short=self.groups[0]|self.groups[1]
        case=r['strict']['case']
        self.keep=self.at(case['keep'])
        self.boxes=case['boxes']
        self.cover=[set(self.id[l:b])-{0} for l,b in self.boxes]
        self.covered=set().union(*self.cover)
        self.base_edges={(l,int(self.id[i])) for l,b in self.boxes for i in case['keep']
                         if l<=i<b and self.length[self.id[i]]>60}
        self.pairs=[set() for _ in range(4)]
        for i,((_,a),(b,_)) in enumerate(pairwise(self.span),1):
            if i in self.short and i+1 in self.short and b-a<240:
                self.pairs[sum(b-a>t for t in (1,4,59))].add((i,i+1))

    def at(self,points):
        return set(self.id[list(points)])-{0}

    def counts(self,es):
        return {name:len(es&group) for name,group in zip(KINDS,self.groups)}

    def intersections(self,r):
        tab=op.open18.cells(len(self.id),self.span,r['d0']['centers'],r['raw'],r['smooth'],r['strict']['case']['keep'])
        sets=[self.at(p) for p in [r['d0']['centers'],r['raw'],r['smooth'],r['strict']['case']['keep']]]
        for (kind,*bits),n in tab.items():
            ids=self.groups[KINDS.index(kind)].copy()
            for bit,track in zip(bits,sets):
                ids=ids&track if bit=='1' else ids-track
            assert n==len(ids)
        assert sum(tab.values())==len(self.span)
        return {'/'.join(k):v for k,v in tab.items()}

    def handoff(self,r,lane):
        item=r[lane]
        case=item['case']
        rows=item['rows']
        options=case['options']
        k=case['k']
        assert bool(k)==bool(options) and case['keep']==r['strict']['case']['keep']
        first=options[0] if k else None
        allpos={i:t for t in rows for i,_ in t['pool']}
        def evaluate(x):
            if x is None:
                return dict(k=0,normal=0,repeat=0,new=0,single=0,short2=0,long=0,short=0,first=0,second=0,
                            same_anchor=0,anchor_hit=0,near_miss=0,same_long=0),set(),set()
            t=allpos[x]
            e,p=int(self.id[x]),int(self.id[t['anchor']])
            new={e}-self.keep-{0}
            edges={(t['lo'],e)}-self.base_edges if e in self.groups[2] else set()
            near=not e and bool(self.id[max(0,x-2):x+3].any())
            d=dict(k=1,normal=int(e==0),repeat=int(e in self.keep),new=len(new),**self.counts(new),
                   short=len(new&self.short),first=int(bool(new) and not p),second=int(bool(new) and bool(p)),
                   same_anchor=int(e==p!=0),anchor_hit=int(bool(p)),near_miss=int(near),
                   same_long=int(e==p and e in self.groups[2]))
            assert d['normal']+d['repeat']+d['new']==1
            return d,new,edges
        values={x:evaluate(x) for x in ([None] if not k else allpos)}
        stay=item['choices'].get('stay')
        other=item['choices'].get('other')
        ref,seen,edges=values[stay]
        def safe(x,level):
            _,now,links=values[x]
            return (level=='free' or (edges<=links and (seen&self.groups[2])<=now
                    and (level=='long' or seen<=now)))
        arms={}
        for a in ARMS:
            x=item['choices'].get(a)
            if k:
                assert x in (stay,other) and x!=first['anchor']
            d,new,links=values[x]
            out=dict(d,changed=int(x!=stay),edge_loss=len(edges-links),edge_gain=len(links-edges))
            for name,es in [('gain',new-seen),('loss',seen-new)]:
                out.update({name+'_'+key:v for key,v in self.counts(es).items()})
            for i,group in enumerate(self.pairs):
                complete=lambda es:{p for p in group if set(p)<=self.keep|es}
                out[f'dense{i}']=len(complete(new))
                out[f'lost_dense{i}']=len(complete(seen)-complete(new))
            assert out['new']-ref['new']==ref['normal']+ref['repeat']-out['normal']-out['repeat']
            arms[a]=out
        arms['half']={e:(arms['other'][e]+x)/2 for e,x in arms['stay'].items()}
        other_hit=values[other][1]
        opportunity=int(bool(k and self.id[first['anchor']] and other_hit&self.short and safe(other,'all')
                        and other_hit-seen))
        funnel=dict(n=1,k=k,zero=1-k,boxes=len(rows),eligible=len(options),positions=len(allpos),
                    none=sum(not t['pool'] for t in rows),one=sum(len(t['pool'])==1 for t in rows),
                    stay_only=int(bool(seen) and not other_hit),other_only=int(bool(other_hit) and not seen),
                    both=int(bool(seen and other_hit)),same=int(bool(seen) and seen==other_hit),
                    neither=int(bool(k and not seen and not other_hit)),opportunity=opportunity,
                    locked_short=len(self.short&self.keep),sent=0,parsed=0,switched=0)
        assert sum(funnel[q] for q in ('stay_only','other_only','both','neither'))==k
        sets={'all':list(allpos),'double':[x for t in options for x,_ in t['pool']],
              'first':[x for x,_ in first['pool']] if k else [],'two':[stay,other] if k else []}
        if lane=='strict':
            sets['before']=[x for v in r['peaks'] for x in v]
        for stage,positions in sets.items():
            hits=self.at(positions)-self.keep
            for key,count in self.counts(hits).items():
                funnel[stage+'_'+key]=count
        bound={}
        for name in ('all','double','first','two','stay'):
            pool=sets.get(name,[stay]) if k else [None]
            for level in LEVELS:
                valid=[x for x in pool if safe(x,level)]
                assert stay in valid
                def score(x):
                    d,new,_=values[x]
                    return dict(single=d['single'],short2=d['short2'],long=d['long'],short=d['short'],new=d['new'],
                                second_short=int(bool(new&self.short) and bool(d['anchor_hit'])),
                                switch_second=int(bool((new-seen)&self.short) and bool(d['anchor_hit'])),
                                nonnormal=k-d['normal'])
                tests=[score(x) for x in valid]
                best={col:max(d[col] for d in tests) for col in tests[0]}
                joint=any(t==best for t in tests)
                bound[name+'/'+level]=dict(best,witnesses=len(valid),joint=int(joint),k=k,
                                            min_normal=k-best['nonnormal'])
        assert bound['two/all']['switch_second']==opportunity
        return dict(arms=arms,funnel=funnel,bound=bound)


def flexible(points,ids,target,required,witness):
    """305 ordered points; every constraint is a consecutive interval of columns."""
    pos=np.asarray(points)
    if not required<=set(ids):
        return None
    if not target.any() and required<=set(ids[np.isin(pos,witness)]):
        return 0
    if not required:
        take=[]
        for i in pos[target]:
            if not take or i-take[-1]>=3:
                take.append(i)
        # Earliest finish maximizes separated singletons. Any set of <25 points
        # blocks at most 5*24 out of 305 sites; it can be extended to exactly 25.
        return min(len(take),25)
    n=len(pos)
    row=[list(range(n))]
    for i,t in enumerate(pos):
        row.append(list(range(i,pos.searchsorted(t+3))))
    row.extend(np.flatnonzero(ids==e).tolist() for e in sorted(required))
    a=csr_matrix(([1.]*sum(map(len,row)),([i for i,v in enumerate(row) for _ in v],
                  [j for v in row for j in v])),shape=(len(row),n))
    result=milp(-target.astype(float),bounds=Bounds(0,1),integrality=1,
                constraints=LinearConstraint(a,[25]+[0]*n+[1]*len(required),[25]+[1]*n+[25]*len(required)),
                options={'mip_rel_gap':0.})
    if result.status==2:
        return None
    assert result.success
    take=result.x>.5
    assert take.sum()==25 and np.all(np.diff(pos[take])>=3) and required<=set(ids[take])
    assert abs(result.fun+target[take].sum())<1e-7
    return int(target[take].sum())


def outside(ev,r):
    baseline=r['options'][0]
    ignored=ev.covered|ev.at(range(r['first'],r['first']+61))
    paid=ev.at(baseline['marks'])
    ref=paid-ignored
    locked={'free':set(),'long':ref&ev.groups[2],'all':ref}
    results=[]
    for z in r['options']:
        pos=np.array(sorted(i for a in z['starts'] for i in range(a,a+61)))
        assert len(set(pos))==305 and z['starts'][:4]==baseline['starts'][:4]
        assert len(z['marks'])==25 and set(z['marks'])<=set(pos) and min(np.diff(sorted(z['marks'])))>=3
        visible=ev.at(pos)-ignored
        hit=ev.at(z['marks'])-ignored
        normal=int((ev.id[z['marks']]==0).sum())
        singles=hit&ev.groups[0]
        mask=np.isin(ev.id[pos],list(visible&ev.groups[0]))
        assert mask.sum()==len(visible&ev.groups[0])
        results.append(dict(k=25,visible=int(mask.sum()),single=len(singles),new=len(hit),
                       normal=normal,repeat=25-normal-len(hit),gain=len(singles-ref),
                       loss=len((ref&ev.groups[0])-hit),long_loss=len((ref-hit)&ev.groups[2]),
                       missing=len(ref-hit),hit=hit,mask=mask,pos=pos))
    out={}
    for name,i in [('ctx',0),('six',1),('vote',r['which'])]:
        out[name]=dict(changed=int(i>0),**{k:v for k,v in results[i].items() if k not in ('hit','mask','pos')})
    assert out['ctx']['gain']==out['ctx']['loss']==0
    for level,required in locked.items():
        valid=[t for t in results if required<=t['hit']]
        values=[flexible(t['pos'],ev.id[t['pos']],t['mask'],required,baseline['marks']) for t in results]
        fixed=max(t['single'] for t in valid)
        free=max(v for v in values if v is not None)
        visible=max(t['visible'] for t,v in zip(results,values) if v is not None)
        assert out['ctx']['single']<=fixed<=free<=visible and values[0]>=out['ctx']['single']
        out[level]=dict(fixed=fixed,flexible=free,visible=visible,ctx_flexible=values[0],
                        fixed_valid=len(valid),flexible_valid=sum(v is not None for v in values))
    return out


def score():
    src,items,c=op.setup()
    results={}
    for k,d in sorted(items.items()):
        r,y,w=op.load(src,k,d)
        ev=Events(y,r)
        case=r['strict']['case']
        covered=sum(b-l for l,b in ev.boxes)
        outside_view=outside(ev,r)
        data=dict(boxes=len(ev.boxes),empty=ev.cover.count(set()),points=covered,
                  normal=covered-sum(int(y[l:b].sum()) for l,b in ev.boxes),d0=len(d['centers']),
                  keep=len(case['keep']),ctx=25,p0=len(case['anchors']),events=len(ev.span),
                  covered=len(ev.covered),edges=sum(map(len,ev.cover)),dense=sum(map(len,ev.pairs)),
                  mixed=int(bool(ev.short and ev.groups[2])),n=1,**ev.counts(ev.keep))
        for i,g in enumerate(ev.pairs):
            data[f'pairs{i}']=len(g)
        data['boundary_single']=sum(any(j in ev.groups[2] and ev.span[max(j,i)-1,0]-ev.span[min(j,i)-1,1]<=2
                                        for j in (i-1,i+1)) for i in ev.groups[0])
        results[k]=dict(source=d['source'],scope=d['scope'],base=data,cells=ev.intersections(r),
                        outer=outside_view,truth=sha256(y.astype(np.int8).tobytes()).hexdigest(),
                        **{mode:ev.handoff(r,mode) for mode in ('strict','alt')})
    print('measured',op.s.save(op.W/'measured.json',results))
    main=[v for v in results.values() if v['scope']!='tune']
    for mode in ('strict','alt'):
        print(mode,sum(t[mode]['funnel']['k'] for t in main),sum(t[mode]['funnel']['opportunity'] for t in main))
        print([sum(t[mode]['bound'][a+'/all']['switch_second'] for t in main) for a in ('all','double','first','two')])
    print('outer',sum(v['outer']['ctx']['single'] for v in main))


if __name__=='__main__':
    score()
