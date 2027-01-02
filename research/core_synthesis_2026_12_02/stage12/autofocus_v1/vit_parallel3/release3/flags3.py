"""Report risk uncertainty separately from non-inferiority of observed point estimates."""
import csv,gzip,sys
from collections import defaultdict,Counter
from pathlib import Path
p=Path(sys.argv[1]);counts=defaultdict(Counter)
with gzip.open(p/'stats/paired.csv.gz','rt') as f,(p/'stats/protection.csv').open('x') as out:
 w=csv.writer(out,lineterminator='\n');w.writerow('panel family mode arm ref metric observed_nonnegative protection'.split())
 for x in csv.DictReader(f):
  direction=int(x['direction']);valid=x['stable']!='INSUFFICIENT';nonnegative=valid and direction*float(x['delta'])>=0;bad=direction*float(x['lower' if direction>0 else 'upper'])<0
  w.writerow([*(x[k] for k in 'panel family mode arm ref metric'.split()),int(nonnegative),'INSUFFICIENT' if not valid else 'OBSERVED_LOSS' if not nonnegative else 'RISK_UNCERTAIN' if bad else 'NO_LOSS_IN_INTERVAL'])
for x in csv.DictReader(open(p/'stats/bootstrap_order.csv')):counts[x['panel']][x['source']]+=int(x['files'])
ro={x['key']:x for x in csv.DictReader(open(p/'roster.csv'))};groups=defaultdict(list)
for x in csv.DictReader(gzip.open(p/'stats/counts.csv.gz','rt')):
 k=x['key'];v=ro[k];s=v['scope'];src=v['source'];ok=v['overlap']=='0'
 if s=='old':groups[k]=['U350']+(['U279','Old129' if int(x['T'])<=20000 else 'REST150'] if ok else [])+(['Other327'] if src not in ['Stock','TAO','TODS'] else [])+(['Minus3'] if src not in ['YAHOO','Exathlon','WSD'] else [])+(['NoYahoo'] if src!='YAHOO' else [])
 elif s=='extra':groups[k]=['New472']+(['New248'] if ok else [])
 elif s=='tune':groups[k]=['Tuning48']
 elif s=='STRESS3':groups[k]=['STRESS3_'+'_'.join(v['variant'].split('_')[2:])]
 else:groups[k]=[s]
assert all(Counter(ro[k]['source'] for k in ro if g in groups[k])==v for g,v in counts.items())
raw=defaultdict(int)
with gzip.open(p/'alarm/alarms.csv.gz','rt') as f:
 for x in csv.DictReader(f):
  if x['alpha'].startswith('K'):continue
  for g in groups[x['key']]:
   tag=g,ro[x['key']]['source'],x['arm'],x['sm'],x['alpha'];raw[tag]+=2*int(x['TP'])+int(x['FP'])+int(x['FN']);assert bool(int(x['TP11'])+int(x['FP11'])+int(x['FN11']))==bool(int(x['TP'])+int(x['FP'])+int(x['FN']))
with (p/'stats/f1_zero.csv').open('x') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow('panel source arm sm alpha F1_zero_denominator'.split());w.writerows([*k,1] for k,n in sorted(raw.items()) if not n)
print('zero denominator',sum(not n for n in raw.values()),len(raw))
