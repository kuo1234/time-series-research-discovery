"""Private post-opening CPU diagnostics. Never used by the blind side."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
import os,sys,time
import history as h
import pilot

ROOT=Path.cwd()
os.chdir(h.NEXT)
from open_next import setup,load,fixed,read,s,digest,np,parent
from bounds import Optimizer,ordered
os.chdir(ROOT)
P=ROOT/'private'
LEDGER='681f39bc2e19dd9daa6c11f16ccc7463a3c64c8fe81f1165041eefa046a486ac'


def inputs():
    src,items=setup()
    os.chdir(ROOT)
    ledger=read(h.NEXT/'private/analysis.json',LEDGER)
    assert items.keys()==ledger['ledgers'].keys()
    for k,d in items.items():
        d['prev']=ledger['ledgers'][k]
    return src,items


def prior(d,name):
    r=read(h.NEXT/'private'/name/(d['k']+'.json'),d['prev'][name])
    assert (r['parent'],r['truth'],r['reg'])==(d['current'],d['truth'],os.environ['REG_NEXT'])
    assert digest(r['proof'])==r['seal']
    return r


def restore(src,d):
    c,t,b,x=load(src,d)
    old=prior(d,'capacity')
    c.P={p for ps in x['offers'].values() for row in ps for p in row}
    c.Fs={r['force'] for r in old['proof'] if r.get('mode')=='safe' and r['force'] in c.far and r['points']}
    c.must={p for p in c.Fs if any(r.get('mode')=='safe' and r.get('guard')=='O' and
           r.get('pool')==digest(sorted(set(c.pos)-{p})) and r['edits']==r['outer']==2 and
           r['objective']<old['rows']['capacity']['O/full']['S'] for r in old['proof'])}
    c.M=c.Fs-c.P
    c.p0=set(read(parent.OLD/'private/slates'/(d['k']+'.json'),d['old'])['d0']['p0'])
    c.n=b['n']
    return c,t,b,x,old


def regression():
    src,items=inputs()
    stats=Counter()
    by=Counter()
    checks={}
    for k,d in sorted(items.items()):
        c,t,b,x,old=restore(src,d)
        score=prior(d,'score')['rows']
        checks[k]=fixed(src,k,d,c,t)
        assert checks[k]==score['fixed']['receipts']
        for a in ('O','V','A3','far_V2'):
            assert c.metrics(x['paid'][a])['single']==score['paid'][a]['single']
        if 'Full822' in d['panels']:
            by[d['anon']]+=len(c.M)
            stats.update({a:score['paid'][a]['single'] for a in ('O','A3','far_V2')})
            stats.update({a:old['rows']['capacity']['O/'+a]['S'] for a in ('U','U_V2','full')})
            stats.update(n=1,F=len(c.far),Fs=len(c.Fs),M=len(c.M),must=len(c.must))
    print(dict(stats),+by)
    assert stats==dict(O=671,A3=634,far_V2=667,U=727,U_V2=743,full=796,n=822,F=129,Fs=89,M=84,must=26)
    assert +by==Counter(S17=70,S18=7,S19=7)
    print(h.save(P/'regression.json',dict(utc=time.time(),parent=LEDGER,stats=stats,checks=checks)))


def measure(c,ps):
    c.valid(ps,'P3')
    base=c.metrics(c.o)
    m=c.metrics(ps)
    assert all(m[k]<=base[k] for k in ('normal','repeat'))
    assert c.d0|c.hit(c.o)<=c.d0|c.hit(ps)
    assert all(not g<=c.d0|c.hit(c.o) or g<=c.d0|c.hit(ps) for g in c.dense)
    return dict(S=m['single'],Z=len(c.outside.intersection(ps)),F=len(c.far.intersection(ps)),
                M=len(c.M.intersection(ps)),normal=m['normal'],repeat=m['repeat'],short2=m['short2'],
                long=m['long'],edits=len(set(ps)-set(c.o)),windows=len({c.win[p] for p in set(ps)-set(c.o)}))


class Solver:
    def __init__(self,c):
        self.c=c
        self.op=Optimizer(c)
        self.log=[]
        self.cache={}
        self.checks=Counter(files=1,gap=0,timeout=0)

    def solve(self,pool,goal='S',one=False,protect=False,force=None):
        c=self.c
        op=self.op
        pool=frozenset(pool)
        key=pool,goal,one,protect,force
        if key in self.cache:
            return self.cache[key]
        assert set(c.o)<=pool and (force is None or force in pool)
        b=op.o
        needs,edges=c.hit(c.o),c.edges(c.o)
        limits=b['normal'],b['repeat']
        units=c.visible_single&pool
        targets=c.M&pool
        swaps=1 if one else 2
        # For one swap the one removed anchor uniquely determines the donor.
        # Forbid (p selected, d absent) exactly when that pair fails coverage.
        rows=op.base+op.rules(needs,edges,swaps,2)+[(op.normal,0,limits[0]),(op.benefit,25-limits[1],25)]
        if protect:
            assert one
            for p in sorted(pool-set(c.o)):
                for d in c.o:
                    if c.win[d]!=c.win[p]:
                        continue
                    keep=[z for z in c.o if c.win[z]==c.win[p] and z!=d]+[p]
                    if not pilot.ctl.covered61(d,keep,c.p0,c.n):
                        rows.append(({op.ix[p]:1,op.ix[d]:-1},-1,0))
        if force is not None:
            rows.append(({op.ix[force]:1},1,1))
        upper=np.ones(op.size)
        upper[:305]=[int(p in pool) for p in c.pos]
        def linear(sites,sign=1):
            objective=np.zeros(op.size)
            cols={op.ix[p]:1 for p in sites}
            objective[list(cols)]=sign
            ps,n=op.linear(rows,objective,upper)
            if ps is not None:
                assert len(sites.intersection(ps))==sign*n
                rows.append((cols,sign*n,sign*n))
            return ps
        a,z={'S':(1,0),'min':(26,-1),'max':(26,1),'first':(1,26)}[goal]
        weights={p:a+z*(p in c.M) for p in units}
        if not (units-set(c.o)) and force is None:
            ps=c.o
            self.checks['attained']+=1
        else:
            ps=linear(targets if goal=='first' else units)
            if ps is not None and goal!='S':
                ps=linear(units if goal=='first' else targets,-1 if goal=='min' else 1)
            if not protect:
                alt=ordered(c,pool,needs,edges,swaps,2,limits,force,weights)
                assert alt==(None if ps is None else sum(weights.get(p,0) for p in ps))
                self.checks['dp']+=1
        result=None
        if ps is not None:
            assert set(ps)<=pool and (force is None or force in ps)
            m=measure(c,ps)
            if one:
                c.valid(ps,'P3a')
            if protect:
                for d in set(c.o)-set(ps):
                    legal=c.p0|{p for p in ps if c.win[p]==c.win[d]}
                    if d not in legal:
                        assert min(p for p in legal|{c.n} if p>d)-max(p for p in legal|{-1} if p<d)<=61
            result=dict(**m,objective=a*m['S']+z*m['M'],bound=a*m['S']+z*m['M'])
        self.cache[key]=result
        self.log.append(dict(pool=digest(sorted(pool)),goal=goal,one=one,protect=protect,force=force,
                             points=ps,result=result,status='optimal' if result else 'infeasible'))
        return result

    def suite(self,tag,pool,one=False,protect=False):
        rows={}
        for goal in ('S','min','max','first'):
            rows[tag+'/'+goal]=self.solve(pool,goal,one,protect)
        primary,lo,hi,first=rows.values()
        assert primary['S']==lo['S']==hi['S']>=first['S']
        assert lo['M']<=primary['M']<=hi['M']<=first['M']
        con=Counter(targets=len(pool&self.c.M),feasible=1,opportunity=int(primary['S']>self.op.o['single']))
        for p in sorted(pool&self.c.M):
            r=self.solve(pool,'S',one,protect,p)
            best=r is not None and r['S']==primary['S']
            must=best and self.solve(pool-{p},'S',one,protect)['S']<primary['S']
            con.update(possible=int(bool(r)),impossible=int(not r),at_best=int(best),required=int(must))
        assert con['required']<=lo['M']<=hi['M']<=con['at_best'] and first['M']<=con['possible']
        return rows,con


def enumerate_single(c,protect):
    choices=[]
    for a in c.starts:
        o={p for p in c.o if c.win[p]==a}
        w=[tuple(sorted(o))]
        for p in sorted(c.M):
            if c.win[p]!=a:
                continue
            for d in sorted(o):
                keep=o-{d}|{p}
                if protect and not pilot.ctl.covered61(d,keep,c.p0,c.n):
                    continue
                if c.hit(o)-c.hit(keep)-c.hit(set(c.o)-o) or c.edges(o)-c.edges(keep):
                    continue
                w.append(tuple(sorted(keep)))
        choices.append(w)
    best=0
    possible=set()
    o=c.metrics(c.o)
    for option in product(*choices):
        points=sum(option,())
        if not pilot.ctl.spaced(points) or c.hit(c.o)-c.hit(points):
            continue
        m=c.metrics(points)
        if m['normal']>o['normal'] or m['repeat']>o['repeat']:
            continue
        found=c.M.intersection(points)
        possible.update(found)
        best=max(best,len(found))
    return best,len(possible)


def run():
    reg=h.read(P/'regression.json',os.environ['BRIDGE_REG'])
    src,items=inputs()
    stats=defaultdict(Counter)
    files={}
    for k,d in sorted(items.items()):
        path=P/'bridge'/(k+'.json')
        if not path.exists():
            c,t,b,x,old=restore(src,d)
            solver=Solver(c)
            W=set(c.pos)
            A=set(c.o)
            far=A|{p for p in W if all(abs(p-y)>=3 for y in A)}
            rows,cons={},{}
            for label,pool in [('W',W),('without',W-c.M),('UP',c.u|c.P),('UPM',c.u|c.P|c.M)]:
                z,cons[label]=solver.suite(label,pool)
                rows.update(z)
            for name,pool in [('OM',A|c.M),('remote',far)]:
                for guard in [False,True]:
                    label=name+('_61' if guard else '_raw')
                    z,cons[label]=solver.suite(label,pool,True,guard)
                    rows.update(z)
                    if name=='OM':
                        assert enumerate_single(c,guard)==(z[label+'/first']['M'],cons[label]['possible'])
                        solver.checks['enumerated']+=1
            for label in cons:
                cons[label]['loss']=rows['W/S']['S']-rows[label+'/S']['S']
                cons[label]['loss_files']=int(cons[label]['loss']>0)
            one=next(r for r in old['proof'] if r.get('guard')=='O' and r.get('edits')==1 and r['pool']==digest(c.pos))
            rows['original_one']=measure(c,one['points'])
            fs=next((r for r in old['proof'] if r.get('endpoint')=='F' and r['sense']==1),None)
            rows['original_Fmax']=measure(c,fs['points'] if fs else one['points'])
            if not fs:
                # A zero F subset can still have a better two-edit optimum.
                parent_full=next(r for r in old['proof'] if r.get('guard')=='O' and r.get('edits')==2 and
                    r['pool']==digest(c.pos) and r['outer']==2 and r['force'] is None)
                rows['original_Fmax']=measure(c,parent_full['points'])
            assert rows['W/S']['S']==old['rows']['capacity']['O/full']['S']==rows['original_Fmax']['S']
            solver.checks.update(solver.op.checks)
            solver.checks.update(F=len(c.far),Fs=len(c.Fs),M=len(c.M),must=len(c.must))
            data=dict(bridge=rows,constraints=cons,witness_checks=dict(main=solver.checks),
                      fixed=dict(receipts=reg['checks'][k]))
            h.save(path,dict(rows=data,proof=solver.log,reg=os.environ['BRIDGE_REG'],key=k))
        files[k]=h.sha(path)
        r=h.read(path,files[k])
        assert r['reg']==os.environ['BRIDGE_REG'] and r['key']==k
        if 'Full822' in d['panels']:
            for name,row in r['rows']['bridge'].items():
                stats[name].update(row)
    assert stats['W/min']['M']>=23 and stats['original_Fmax']['F']==59 and stats['original_Fmax']['M']>=54
    assert stats['original_one']['F']==32 and stats['original_one']['M']>=27
    print([(k,v['S'],v['M']) for k,v in stats.items()])
    print(h.save(P/'bridge.json',dict(files=files,reg=os.environ['BRIDGE_REG'],utc=time.time())))


if __name__=='__main__':
    regression() if sys.argv[1]=='regress' else run()
