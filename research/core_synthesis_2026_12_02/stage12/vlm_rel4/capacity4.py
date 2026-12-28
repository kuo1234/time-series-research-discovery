"""Post-opening exact bounds with separate witnesses for each objective."""
from collections import Counter
from pathlib import Path
import warnings
import sys
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
from open4 import W,s,setup,load,fixed,KINDS

LEVELS=('P0','P1','P2','P3a','P3')
GOALS=(*KINDS,'normal','repeat','waste')


def solve(c,level):
    o=c.metrics(c.o)
    visible=sorted(c.target)
    pos=c.pos
    total=len(pos)+len(visible)
    ids={e:len(pos)+i for i,e in enumerate(visible)}
    mat=[]
    lo=[]
    hi=[]
    def add(row,lower,upper):
        mat.append(row)
        lo.append(lower)
        hi.append(upper)

    def require(ix):
        v={i:1 for i in ix}
        assert v
        add(v,1,len(v))

    add(dict.fromkeys(range(len(pos)),1),25,25)
    for i,p in enumerate(pos):
        add({j:1 for j in range(i,min(i+3,len(pos))) if pos[j]-p<3},0,1)
    for e in c.hit(c.o):
        require(i for i,p in enumerate(pos) if c.at[p]==e)
    if level!='P0':
        for a,e in sorted(c.edges(c.o)):
            require(i for i,p in enumerate(pos) if c.win[p]==a and c.at[p]==e)
    for a in c.starts:
        if level not in ('P0','P1'):
            window={i:1 for i,p in enumerate(pos) if c.win[p]==a}
            add(window,c.quota[a],c.quota[a])
            if level.startswith('P3'):
                add({i:1 for i in window if pos[i] not in c.o},0,1 if level=='P3a' else 2)
    for e,j in ids.items():
        ix={i:1 for i,p in enumerate(pos) if c.at[p]==e}
        add({**ix,j:-1},0,25)
        for i in ix:
            add({i:1,j:-1},-1,0)
    def vector(indices):
        a=np.zeros(total)
        a[list(indices)]=1
        return a
    single,short,long=[vector(ids[e] for e in g&c.target) for g in c.groups]
    normal=vector(i for i,p in enumerate(pos) if not c.at[p])
    new=single+short+long
    benefit=normal+new
    objectives=dict(single=single,short2=short,long=long,normal=new-26*normal,repeat=benefit,waste=new)
    nrows=len(mat)
    sparse=csr_matrix(([x for row in mat for x in row.values()],
                       [i for row in mat for i in row],
                       np.cumsum([0]+list(map(len,mat)))),shape=(nrows,total))
    constraints=LinearConstraint(sparse,lo,hi)
    proofs={}
    def best(name,goal,extra=()):
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
            r=milp(-goal,integrality=1,bounds=Bounds(0,1),constraints=[constraints,*extra],
                   options={'mip_rel_gap':0.,'threads':1,'time_limit':30})
        if r.status==2:
            assert name=='joint'
            proofs[name]='infeasible'
            return None
        assert r.success and abs(r.fun-r.mip_dual_bound)<1e-6
        x=np.rint(r.x)
        assert np.max(abs(x-r.x))<1e-6 and abs(r.fun+x@goal)<1e-6
        ps=[p for i,p in enumerate(pos) if x[i]]
        c.valid(ps,level)
        assert c.hit(ps)&c.target=={e for e,i in ids.items() if x[i]}
        proofs[name]=dict(objective=int(round(-r.fun)),bound=int(round(-r.mip_dual_bound)))
        return ps
    candidates={}
    caps={name:min(25,len(group&c.target)) for name,group in zip(KINDS,c.groups)}
    caps.update(normal=0,repeat=0,waste=25-min(25,len(visible)))
    for name,goal in objectives.items():
        if o[name]==caps[name] or not c.available:
            candidates[name]=c.o
            proofs[name]='attained trivial bound'
        else:
            candidates[name]=best(name,goal)
    m={a:c.metrics(ps) for a,ps in candidates.items()}
    joint=None
    if m['single']['single']>o['single'] and m['normal']['normal']<o['normal']:
        limits=LinearConstraint(np.vstack((single,normal,benefit)),
                                [o['single']+1,0,25-o['repeat']],[25,o['normal']-1,25])
        joint=best('joint',single,[limits])
    else:
        proofs['joint']='excluded by marginal bound'
    return dict(witness=dict(**candidates,joint=joint),proof=proofs)


def one_move(c):
    pos=c.visible_single-set(c.o)
    opts=set()
    for drop in c.o:
        rest=set(c.o)-{drop}
        if c.hit(rest)!=c.hit(c.o):
            continue
        for p in pos:
            if all(abs(p-t)>=3 for t in rest):
                opts.add('one')
                if c.win[p]==c.win[drop]:
                    opts.add('same')
                    marks=[t for t in c.o if c.win[t]==c.win[p]]
                    if min(marks)<drop<max(marks) and min(marks)<p<max(marks):
                        opts.add('inside')
    return {key:int(key in opts) for key in ('one','same','inside')}


def main(part,count):
    src,items=setup()
    root=W/'bounds'
    root.mkdir(exist_ok=True)
    stats=Counter()
    for k in sorted(items)[part::count]:
        d=items[k]
        path=root/(k+'.json')
        if path.exists():
            continue
        case,t=load(src,k,d)
        baseline=case.metrics(case.o)
        assert all(d['previous']['outer']['ctx'][x]==baseline[x] for x in ('k','normal','repeat','single','new'))
        checks=fixed(src,k,d,case,t)
        values={a:solve(case,a) for a in LEVELS}
        bound=case.metrics(values['P0']['witness']['single'])['single']
        assert bound==d['previous']['outer']['all']['ctx_flexible']
        reg=dict(original=baseline['single'],flexible=bound,**one_move(case))
        s.save(path,dict(slate=d['slate'],truth=d['truth'],values=values,regression=reg,checks=checks))
        if d['scope']!='tune':
            stats.update(reg)
    print(part,dict(stats))


if __name__=='__main__':
    main(*map(int,sys.argv[1:]))
