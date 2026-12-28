"""Write sanitized metadata after the decisions, checks and source tables are frozen."""
import csv
from datetime import datetime,timezone
import json
import os
import sys
import shutil
import scipy
from blind4 import D,T,W,PINS,s,read,np
from collect4 import PUB,BOUNDS,OPTIONS,AUDIT,SITES


def write(name,rows):
    with (PUB/(name+'.csv')).open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main(commit):
    assert len(commit)==40 and all(c in '0123456789abcdef' for c in commit)
    utc=lambda t:datetime.fromtimestamp(t,timezone.utc).isoformat()
    op=read(W/'opened.json',os.environ['OPEN4'])
    seals={}
    for key,h in zip(('freeze','candidates','decisions','opened'),[*op['pins'],os.environ['OPEN4']],strict=True):
        obj=read(W/(key+'.json'),h)
        seals[key]=dict(sha256=h,utc=utc(obj['utc']))
    digests=dict(bounds=BOUNDS,options=OPTIONS,audit=AUDIT,sites=SITES)
    for name,pin in digests.items():
        s.check(W/(name+'.json'),pin)
    meta=dict(version='REL4 v1',commit=commit,blind='7d3afb4781641f24357cb2e462e2205552930146',
              parent='644e861d7d343b544b5cd418f16339b379f63910',plan='84476de49a68968a81d0389b1a17c19f71d4fe5a',
              python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,nice=19,gpu=False,
              seals=seals,parents=PINS,private_ledgers=digests,post=op['post'],post_time=utc(op['published']),
              primary='Full822 V minus O exact unseen-by-box-or-first singleton count',
              paired_seed=4218430,draws=10000,view_seed=4218432,drop_seed=4218431,
              T4='PASS',P4='PASS',Q4='STOP_GUARD',E4='STOP_GUARD',O4='STOP_SUPPLY',
              relaxed_O4='STOP_GUARD',V4='NOT_RUN',D4='NOT_RUN',requests=0,
              model=None,planned_only=dict(revision='4d35041fcd017a5608bd83bb65388757919d029c',
              name='Qwen4-35B-A3B-FP8',temperature=0,top_p=1,seed=4218429,thinking=False,max_new_tokens=24))
    with (PUB/'manifest.json').open('x') as f:
        json.dump(meta,f,indent=2,sort_keys=True)
        f.write('\n')
    blocked='no authorized new U questions; O and V cannot both be protected on all files'
    independent='no independent unexposed cohort with channel-level annotations'
    write('views',[dict(stage='V4',treatment=t,status='NOT_RUN',reason=blocked,scheduled=0,received=0,
                        abstentions='NA',fallback='NA',switches='NA',inconsistency='NA')
                   for t in ('FULL','close','wrong_background')])
    write('natural',[dict(stage='D4',status='NOT_RUN',reason=independent,comparison='FULL-V',estimate='NA')])
    write('cost',[dict(stage=a,status='NOT_RUN',reason=r,logical_questions=0,images=0,requests=0,
                       retries=0,tokens=0,gpu_seconds=0,cost_per_gain='NA') for a,r in [('V4',blocked),('D4',independent)]])
    write('timings',[dict(job=name,elapsed_clock=(W/(name+'.time')).read_text().split('elapsed')[0].split()[-1])
                    for name in ('blind','reverse','bound0','bound1','bound2','options','audit','sites','collect3','derive3')])
    for name in ('README.md','commands.md','decision.md','deviations.md','protocol.md','tests.txt','verify_public.py'):
        shutil.copyfile(D/name,PUB/name)
    modules='audit4 blind4 capacity4 choices4 collect4 geometry4 open4 package4 sites4 test_blind'.split()
    for file in [*(D/(n+'.py') for n in modules),T/'slate4.py',T/'check_host.py']:
        shutil.copyfile(file,PUB/'code'/file.name)
    assert not any(p.name.startswith('.') for p in PUB.rglob('*'))


if __name__=='__main__':
    main(sys.argv[1])
