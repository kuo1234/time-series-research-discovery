"""Check the saved witnesses and exhaust the uncompressed matched controls."""
from collections import defaultdict
from itertools import product
import csv
import math
from open_next import *

OUT=HERE/os.environ['OUT']


def replay_swaps(c,b,x,rows,p0):
    old=ctl.partition(c.starts,c.o)
    base=c.metrics(c.o)
    oldhits=c.hit(c.o)
    required=c.edges(c.o)
    count=Counter()
    memo={}
    for arm,options in x['valid'].items():
        actual=x['paid'][arm]
        swap=set(actual)-set(c.o)
        key=digest([options,actual])
        if key not in memo:
            ws=[]
            for o,pairs in zip(old,options):
                active=bool(set(o)-set(actual))
                choices=[]
                for d,p in pairs:
                    ps=tuple(sorted(set(o)-{d}|{p}))
                    assert ctl.covered61(d,ps,p0,b['n'])
                    assert ctl.spaced(sorted(set(c.o)-{d}|{p}))
                    count['intervals']+=1
                    if active:
                        choices.append((ps,p in swap))
                if not active:
                    choices=[(o,True)]
                assert choices
                ws.append(choices)
            n=score=normal=repeat=lost=0
            best=[-1,-1]
            for seq in product(*ws):
                ps=sum((r[0] for r in seq),())
                if not ctl.spaced(ps):
                    continue
                hit={c.at[p] for p in ps}-{0}
                norm=sum(not c.at[p] for p in ps)
                rep=25-norm-len(hit-c.ignored)
                single=len(c.visible_single.intersection(ps))
                n+=1
                score+=single
                normal+=norm
                repeat+=rep
                lost+=len(oldhits-hit)
                if (norm<=base['normal'] and rep<=base['repeat'] and oldhits<=hit
                        and required<=c.edges(ps)):
                    best[1]=max(best[1],single)
                    if all(r[1] for r in seq):
                        best[0]=max(best[0],single)
            count['products']+=n
            memo[key]=n,score,normal,repeat,lost,best
        n,score,normal,repeat,lost,best=memo[key]
        paid=rows['paid']['expect_'+arm]
        guarded=rows['guards']['expect_'+arm]
        a=rows['adoption'][arm]
        assert n==a['legal'] and math.isclose(lost/n,guarded['lost_paid'])
        assert all(math.isclose(t/n,paid[k]) for k,t in [('single',score),('normal',normal),('repeat',repeat)])
        for mode,v in zip(('donor','reselect'),best):
            assert v==a.get(mode+'_S',-1)
        count['matched_arms']+=1
        count['weighted_products']+=n
    return count


def inspect(c,d,b,x,rows,log):
    p0=read(parent.OLD/'private/slates'/(d['k']+'.json'),d['old'])['d0']['p0']
    count=replay_swaps(c,b,x,rows,p0)
    for arm,ps in x['paid'].items():
        ctl.check_file(c.starts,c.o,ps)
        count['readouts']+=1
        assert all(rows['paid'][arm][k]==v for k,v in c.metrics(ps).items())
    for arm in ORDER:
        for n in (1,2):
            count['U_equals_V']+=int(x['paid'][f'U_{arm}{n}']==list(c.vit))
    for entry in log:
        ps=entry['points']
        if entry['status']=='infeasible':
            assert ps is None and entry['bound'] is None
            count['no_solution']+=1
        else:
            assert entry['status']=='optimal' and entry['bound']==entry['objective']
            assert len(ps)==25 and ctl.spaced(ps)
            if 'relax' not in entry:
                c.valid(ps,'P3')
            if entry.get('force') is not None:
                assert entry['force'] in ps
            count['optimal']+=1
        if entry.get('relax')==[1,1,1,1] and ps is None:
            # Greedy earliest feasible mark in each disjoint event leaves
            # maximum space for all later events, even without a payment cap.
            x0=entry['force']
            sites={e:[p for p in c.pos if c.at[p]==e] for e in c.hit(c.o)}
            sites[c.at[x0]]=[x0]
            def possible(keys):
                prev=-3
                for e in sorted(keys):
                    pos=next((p for p in sites[e] if p>=prev+3),None)
                    if pos is None:
                        return False
                    prev=pos
                return True
            core=set(sites)
            assert not possible(core)
            for e in sorted(sites):
                if not possible(core-{e}):
                    core.remove(e)
            assert not any(ctl.spaced(seq) for seq in product(*(sites[e] for e in sorted(core))))
            assert all(possible(core-{e}) for e in core)
            count['conflict_'+'_'.join(str(len(sites[e])) for e in sorted(core))]+=1
    assert count['no_solution']==rows['witness_checks']['main'].get('infeasible',0)
    all_offers={y for pairs in x['offers'].values() for pair in pairs for y in pair}
    possible={r['force'] for r in log if r.get('mode')=='safe' and r['force'] is not None and r['points']}
    count.update(files=1,all_Z=len(all_offers&c.outside),all_F=len(all_offers&c.far),
                 possible_F=len(c.far&possible),missed_possible_F=len(c.far&possible-all_offers))
    for arm in ORDER:
        ps={p for pair in x['offers'][arm] for p in pair}
        count[arm+'_possible_F']=len(ps&possible&c.far)
    return count


def collect():
    src,items=setup()
    sizes=Counter()
    totals=defaultdict(Counter)
    fields=defaultdict(set)
    ledgers={}
    audit=Counter()
    for k,d in sorted(items.items()):
        c,t,b,x=load(src,d)
        rows={}
        ledgers[k]={}
        for name in ('score','capacity'):
            path=WORK/name/(k+'.json')
            pin=ledgers[k][name]=s.digest(path)
            z=read(path,pin)
            assert (z['reg'],z['parent'],z['truth'])==(os.environ['REG_NEXT'],d['current'],d['truth'])
            assert digest(z['proof'])==z['seal'] and not rows.keys()&z['rows'].keys()
            rows.update(z['rows'])
        counts=inspect(c,d,b,x,rows,z['proof'])
        rows['verification']={'checks':counts}
        audit.update(counts)
        for panel in d['panels']:
            key=panel,d['anon']
            sizes[key]+=1
            for table,arms in rows.items():
                for arm,row in arms.items():
                    fields[table,arm].update(row)
                    totals[key,table,arm].update(row)
    with (OUT/'source.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['panel','source','n','table','arm','measure','total'])
        for key,n in sorted(sizes.items()):
            for (table,arm),cols in sorted(fields.items()):
                for col in sorted(cols):
                    w.writerow([*key,n,table,arm,col,totals[key,table,arm][col]])
    print(dict(audit))
    print(s.save(WORK/'analysis.json',dict(reg=os.environ['REG_NEXT'],ledgers=ledgers,audit=audit,
                                          utc=time.time(),source=s.digest(OUT/'source.csv'))))


if __name__=='__main__':
    collect()
