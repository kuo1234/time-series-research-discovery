"""Private post-opening bounds. Integer optimization plus a separate ordered DP."""
from collections import Counter
import sys
import warnings
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
from position import ARMS, digest, q, P, s, read, os


def ordered(c,pool,required,edges,edits,outer,limits,force,weights):
    """Only the current event can persist past a cut, even across a seam."""
    if not required<=c.hit(pool) or not edges<=c.edges(pool):
        return None
    pos=sorted(pool)
    states={(0,0,0,0,False,False,0,0):0}
    for i,p in enumerate(pos):
        a,e=c.win[p],c.at[p]
        after=pos[i+1] if i+1<len(pos) else p+99
        end=c.win.get(after)!=a
        close=c.at.get(after)!=e
        need=close and e in required
        edge=(end or close) and (a,e) in edges
        fresh=e and e not in c.ignored
        k=c.quota[a]
        add=int(p not in c.o)
        outside=int(outer<2 and p not in c.u)
        nxt={}
        for (gap,n,r,z,hit,link,norm,rep),value in states.items():
            if p!=force and (not need or hit) and (not edge or link) and (not end or n==k):
                key=(max(0,gap+p-after),0 if end else n,0 if end else r,0 if end else z,
                     hit and not close,link and not (close or end),norm,rep)
                if value>nxt.get(key,-10**6):
                    nxt[key]=value
            if gap or n>=k or r+add>edits or z+outside>outer or (end and n+1!=k):
                continue
            x,y=norm,rep
            if limits:
                x+=int(e==0)
                y+=int(bool(e) and (not fresh or hit))
                if x>limits[0] or y>limits[1]:
                    continue
            key=(max(0,3+p-after),0 if end else n+1,0 if end else r+add,0 if end else z+outside,
                 not close,not (close or end),x,y)
            val=value+weights.get(p,0)
            if val>nxt.get(key,-10**6):
                nxt[key]=val
        states=nxt
    return max(states.values(),default=None)


class Optimizer:
    def __init__(self,c):
        self.c=c
        self.o=c.metrics(c.o)
        self.cache={}
        self.checks=Counter()
        self.log=[]
        self.ix={p:i for i,p in enumerate(c.pos)}
        self.events={e:305+j for j,e in enumerate(sorted(c.target))}
        self.size=305+len(self.events)
        self.base=[]
        for p,i in self.ix.items():
            self.base.append(({self.ix[x]:1 for x in range(p,p+3) if x in self.ix},0,1))
        for a in c.starts:
            self.base.append(({self.ix[p]:1 for p in range(a,a+61)},c.quota[a],c.quota[a]))
        for e,j in self.events.items():
            cols=[i for p,i in self.ix.items() if c.at[p]==e]
            self.base.append(({**dict.fromkeys(cols,1),j:-1},0,25))
            self.base.extend(({i:1,j:-1},-1,0) for i in cols)
        self.normal={i:1 for p,i in self.ix.items() if not c.at[p]}
        self.benefit={**self.normal,**dict.fromkeys(self.events.values(),1)}

    def linear(self,rows,goal,allowed):
        mat=csr_matrix(([v for row,_,_ in rows for v in row.values()],
                        [j for row,_,_ in rows for j in row],
                        np.cumsum([0]+[len(row) for row,_,_ in rows])),shape=(len(rows),self.size))
        con=LinearConstraint(mat,[lo for _,lo,_ in rows],[hi for _,_,hi in rows])
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
            r=milp(-goal,integrality=1,bounds=Bounds(0,allowed),constraints=con,
                   options={'threads':1,'time_limit':30,'mip_rel_gap':0.})
        self.checks['milp']+=1
        if r.status==2:
            self.checks['infeasible']+=1
            return None,None
        if not r.success:
            raise RuntimeError((r.status,r.message,r.mip_dual_bound))
        assert abs(r.fun-r.mip_dual_bound)<1e-6 and np.max(abs(r.x-np.rint(r.x)))<1e-6
        ps=tuple(p for p,i in self.ix.items() if r.x[i]>.5)
        assert self.c.hit(ps)&self.c.target=={e for e,i in self.events.items() if r.x[i]>.5}
        return ps,int(round(-r.fun))

    def normal_check(self):
        # Independently check the parent's zero-normal shortcut, including
        # its secondary objective. If O exhausted all targets, it is optimal.
        if self.o['normal']:
            return dict(zero_normal=0,secondary_changed=0)
        c=self.c
        out=dict(zero_normal=1,secondary_changed=0)
        for level in ('P0','P1','P2','P3a','P3'):
            rows=self.base[:305]+self.base[310:]+[(dict.fromkeys(range(305),1),25,25),(self.normal,0,0)]
            if level not in ('P0','P1'):
                rows+=self.base[305:310]
            rows+=self.rules(c.hit(c.o),set() if level=='P0' else c.edges(c.o),
                             1 if level=='P3a' else 2 if level=='P3' else 25,2)
            goal=np.zeros(self.size)
            goal[list(self.events.values())]=1
            ps,n=self.linear(rows,goal,1)
            c.valid(ps,level)
            assert c.metrics(ps)['normal']==0 and n==c.metrics(ps)['new']>=self.o['new']
            out[level+'_extra']=n-self.o['new']
            out['secondary_changed']+=int(n>self.o['new'])
        return out

    def rules(self,required,edges,edits,outer):
        c=self.c
        rows=[]
        for e in sorted(required):
            rows.append(({i:1 for p,i in self.ix.items() if c.at[p]==e},1,25))
        for a,e in sorted(edges):
            rows.append(({i:1 for p,i in self.ix.items() if c.win[p]==a and c.at[p]==e},1,25))
        for a in c.starts:
            w=range(a,a+61)
            rows.append(({self.ix[p]:1 for p in w if p not in c.o},0,edits))
            if outer<2:
                rows.append(({self.ix[p]:1 for p in w if p not in c.u},0,outer))
        return rows

    def get(self,pool,*,ov=False,mode='free',edits=2,outer=2,force=None,goal='S'):
        c=self.c
        pool=frozenset(pool)
        assert set(c.o)<=pool<=set(c.pos) and (force is None or force in pool)
        needs=set(c.o)|(set(c.vit) if ov else set())
        required,edges=c.hit(needs),c.edges(needs)
        o=self.o
        limits=None if mode=='free' else (o['normal']-int(mode=='strict'),o['repeat'])
        key=(pool,frozenset(required),frozenset(edges),limits,edits,outer,force,goal)
        if key in self.cache:
            return self.cache[key]
        self.checks['unique']+=1
        sw,zw={'S':(1,0),'min':(26,-1),'max':(26,1),'Z':(1,26)}[goal]
        weights={p:sw+zw*int(p not in c.u) for p in c.visible_single&pool}
        if (set(weights)<=set(c.o) and required<=c.hit(c.o) and edges<=c.edges(c.o)
                and mode!='strict' and force is None):
            ps=c.o
            score=sw*o['single']
            proof='O_attains_bound'
        elif mode=='strict' and (not o['normal'] or len(c.target)==o['new']):
            ps=score=None
            proof='strict_impossible'
        else:
            rows=self.base+self.rules(required,edges,edits,outer)
            if limits:
                rows+=[(self.normal,0,limits[0]),(self.benefit,25-limits[1],25)]
            if force is not None:
                rows.append(({self.ix[force]:1},1,1))
            objective=np.zeros(self.size)
            for p,v in weights.items():
                objective[self.ix[p]]=v
            upper=np.ones(self.size)
            upper[:305]=[int(p in pool) for p in c.pos]
            ps,score=self.linear(rows,objective,upper)
            alt=ordered(c,pool,required,edges,edits,outer,limits,force,weights)
            self.checks['dp']+=1
            assert score==alt,(goal,score,alt,mode,edits,outer)
            proof='dp_milp'
        result=None
        if ps is not None:
            c.valid(ps,'P3a' if edits==1 else 'P3')
            assert required<=c.hit(ps) and edges<=c.edges(ps) and set(ps)<=pool
            assert force is None or force in ps
            assert max(Counter(c.win[p] for p in ps if p not in c.u).values(),default=0)<=outer
            m=c.metrics(ps)
            assert not limits or (m['normal']<=limits[0] and m['repeat']<=limits[1])
            z=len((set(ps)-c.u)&c.visible_single)
            assert score==sw*m['single']+zw*z
            result=dict(**m,z=z,ps=ps)
        self.log.append(dict(pool=digest(sorted(pool)),guard='OV' if ov else 'O',mode=mode,edits=edits,
                  outer=outer,force=force,goal=goal,objective=score,bound=score,proof=proof,
                  status='optimal' if ps is not None else 'infeasible',points=ps))
        self.cache[key]=result
        return result


def pools(c,b):
    yield 'O',c.o,{}
    yield 'U',c.u,{}
    yield 'full',c.pos,{}
    yield 'one_edit',c.pos,dict(edits=1)
    for n in (1,2):
        nearby={p for p in c.pos if any(c.win[x]==c.win[p] and abs(x-p)<=n for x in c.o)}
        yield f'O_near{n}',nearby,{}
        yield f'U_near{n}',nearby|c.u,{}
        yield f'U_free{n}',c.pos,dict(outer=n)
        for arm in ARMS:
            add={p for w in b['windows'] for p in w['proposals'][arm][:n]}
            yield f'O_{arm}{n}',set(c.o)|add,{}
            yield f'U_{arm}{n}',c.u|add,{}


def whole(c):
    # Exhaust every combination, with an independent replay of O and OV.
    req,edges=c.hit(c.o),c.edges(c.o)
    v,ve=c.hit(c.vit),c.edges(c.vit)
    o=c.metrics(c.o)
    best={}
    for _,ps in q.feasible(c.v['rows']):
        hits,links=c.hit(ps),c.edges(ps)
        if not req<=hits or not edges<=links:
            continue
        m=c.metrics(ps)
        for guard in ('O','OV'):
            if guard=='OV' and (not v<=hits or not ve<=links):
                continue
            for mode in ('free','safe'):
                if mode=='safe' and (m['normal']>o['normal'] or m['repeat']>o['repeat']):
                    continue
                key=guard,mode
                if key not in best or m['single']>best[key]['single']:
                    best[key]=dict(m,ps=ps,z=0)
    return best


def classify(c,ps):
    hits=c.hit(set(ps)&c.u)
    result=Counter()
    for p in sorted(set(ps)-c.u):
        e=c.at[p]
        if not e:
            name='normal'
        elif e in hits or e in c.ignored:
            name='repeat'
        else:
            name='single' if e in c.groups[0] else 'short2' if e in c.groups[1] else 'long'
        hits.add(e)
        result['out_'+name]+=1
    return result


def analyze(c,b,d):
    op=Optimizer(c)
    o=op.o
    checks=Counter(op.normal_check())
    rows={}
    groups=whole(c)
    def record(tag,r):
        out=dict(feasible=int(r is not None),infeasible=int(r is None))
        if r is not None:
            out.update({key:r[key] for key in ('single','normal','repeat','z','new')})
            out.update(base=o['single'],gain=r['single']-o['single'],
                       opportunity=int(r['single']>o['single']),base_v=c.metrics(c.vit)['single'])
            out.update(classify(c,r['ps']))
        rows[tag]=out
    for guard in ('O','OV'):
        for mode in ('free','safe'):
            prefix=guard+'_'+mode+'/'
            record(prefix+'whole',groups.get((guard,mode)))
            for name,pool,args in pools(c,b):
                r=op.get(pool,ov=guard=='OV',mode=mode,**args)
                if guard=='O':
                    assert r is not None
                record(prefix+name,r)
            if mode=='free':
                parent=d['audit']['P4_'+guard]
                assert rows[prefix+'whole']['feasible']==parent['feasible']
                assert rows[prefix+'whole'].get('single',0)==parent['single']
    free=rows['O_free/full']['single']
    assert free==d['audit']['P3']['single']==rows['O_free/U_free2']['single']
    assert rows['O_free/one_edit']['single']==d['audit']['P3a']['single']
    assert rows['O_free/U']['single']==d['sites']['regroup']
    for a in ('U',*[f'U_{arm}2' for arm in ARMS]):
        left=rows['O_safe/full']['single']-rows['O_safe/'+a]['single']
        assert left>=0
        rows['O_safe/'+a].update(remaining=left,remaining_files=int(left>0))
    strict=op.get(c.pos,mode='strict')
    record('O_strict/full',strict)
    record('O_strict/fallback',strict or op.get(c.o))
    for goal in ('min','max','Z'):
        sol=op.get(c.pos,goal=goal)
        record('outside/'+goal,sol)
        if goal!='Z':
            assert sol['single']==free
        else:
            checks['cost_of_max_Z']=free-sol['single']
    assert rows['outside/min']['z']<=rows['outside/max']['z']<=rows['outside/Z']['z']
    # Solve also at the fixed endpoint, to check whether positions are
    # possible or necessary in *some* or *every* maximizer respectively.
    for x in sorted(c.visible_single-c.u):
        forced=op.get(c.pos,force=x)
        at_best=forced is not None and forced['single']==free
        must=at_best and op.get(set(c.pos)-{x})['single']<free
        checks.update(outside=1,individually_impossible=int(forced is None),possible=int(forced is not None),
                      at_optimum=int(at_best),required=int(must),optional=int(at_best and not must),
                      only_below=int(forced is not None and not at_best))
    assert checks['required']<=rows['outside/min']['z']<=checks['at_optimum']
    assert rows['outside/Z']['z']<=checks['possible']
    checks.update(op.checks)
    checks.update(files=1,timeout=0,parent_replays=1,whole_replays=1)
    return dict(capacity=rows,witness_checks=dict(solver=dict(checks))),op.log


def run(part,count):
    from join import case,ready
    src,items=ready()
    stats=Counter()
    for k in sorted(items)[part::count]:
        path=P/'bounds'/(k+'.json')
        d=items[k]
        if path.exists():
            continue
        c,_,b=case(src,k,d)
        summary,log=analyze(c,b,d)
        s.save(path,dict(blind=d['blind'],truth=d['truth'],reg=os.environ['REG'],
                         summary=summary,proofs=log,proof_digest=digest(log)))
        stats.update(summary['witness_checks']['solver'])
    print(part,dict(stats))


if __name__=='__main__':
    run(*map(int,sys.argv[1:]))
