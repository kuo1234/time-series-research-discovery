"""Verify both private ledgers, then emit only additive, anonymous aggregates."""
from collections import Counter,defaultdict
import csv
import os
import time
from position import ROOT,P,read,s,digest
from join import ready

OUT=ROOT/os.environ['OUT']
BOUND='20cf48133a4dd5ad5be8cb1025ab2087bb247b976622ad0e1a0d864508c929f9'


def collect():
    src,items=ready()
    bounds=read(P/'bounds.json',BOUND)
    scores={k:s.digest(P/'score'/(k+'.json')) for k in items}
    totals=defaultdict(Counter)
    sizes=Counter()
    columns=defaultdict(set)
    arms=defaultdict(set)
    for k,d in sorted(items.items()):
        rows={}
        for group,ledger,field in [('bounds',bounds,'proofs'),('score',scores,'forced')]:
            r=read(P/group/(k+'.json'),ledger[k])
            assert (r['blind'],r['truth'],r['reg'])==(d['blind'],d['truth'],os.environ['REG'])
            assert digest(r[field])==r['proof_digest']
            assert not set(rows)&r['summary'].keys()
            rows.update(r['summary'])
        assert rows['paid']['V']['loss_single']==rows['ties']['forced'].get('tested',0)
        for panel in d['panels']:
            key=(panel,d['anon'])
            sizes[key]+=1
            for name,table in rows.items():
                for arm,row in table.items():
                    arms[name].add(arm)
                    columns[name].update(row)
                    totals[key,name,arm].update(row)
    # Zero-event and zero-feasible cells remain explicit. Feasibility is a
    # separate count, so an infeasible file never enters the paired base.
    with (OUT/'source.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['panel','source','n','table','arm','measure','total'])
        for key,n in sorted(sizes.items()):
            for name in sorted(arms):
                for arm in sorted(arms[name]):
                    row=totals[key,name,arm]
                    for m in sorted(columns[name]):
                        w.writerow([*key,n,name,arm,m,row[m]])
    print('source',s.digest(OUT/'source.csv'))
    print('ledgers',s.save(P/'analysis.json',dict(bounds=BOUND,reg=os.environ['REG'],scores=scores,
         source=s.digest(OUT/'source.csv'),utc=time.time())))


if __name__=='__main__':
    collect()
