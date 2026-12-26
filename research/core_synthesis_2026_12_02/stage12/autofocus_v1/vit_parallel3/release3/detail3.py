"""Additional post-seal strata computed only from anonymized data, no position recovery."""
from collections import Counter,defaultdict
from pathlib import Path
import sys,csv,gzip,json,statistics as st
p=Path(sys.argv[1]);out=p/'stats'
def read(name):
 with (gzip.open(p/name,'rt') if name.endswith('.gz') else open(p/name)) as f:yield from csv.DictReader(f)
def write(name,columns,rows):
 with open(out/(name+'.csv'),'x') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(columns.split());w.writerows(rows)
r={x['key']:x for x in read('roster.csv')};d={x['key']:x for x in read('stats/counts.csv.gz')};score=defaultdict(dict);stress=defaultdict(dict);armset={'M2','W2_L4','R1','MASS','UP4'}
for v in read('rank/rank.csv.gz'):
 k=v['key'];a=v['arm'];u=r[k];s=v['split']
 if a not in armset or v['smooth']!='NONE' or v['status']!='OK':continue
 z=float(v['VUS-PR']);score[k][a]=z
 if s=='STRESS3':
  tex,kind,length,shared=u['variant'].split('_');stress[a,tex,kind,u['block']][length+'_'+shared]=z
assert len(stress)==5*2*4*16
write('stress','arm texture type block short short_same_scale long scale_delta long_minus_short_same_scale',([*k,t['4800_0'],t['4800_1'],t['30000_0'],t['4800_1']-t['4800_0'],t['30000_0']-t['4800_1']] for k,t in sorted(stress.items())))
strata=defaultdict(Counter);bins=defaultdict(Counter);pop={};discount=defaultdict(Counter);cost=defaultdict(Counter)
def sparse(v):return Counter({int(b):int(n) for b,n in (s.split(':') for s in v.split(';') if s)})
for v in read('stats/cost.csv.gz'):
 t=cost[v['split']];t.update({k:float(v[k]) for k in ['prediction_s','rank_unique_cpu_s','event_s','images','forward_s','global_images','global_s']});t['peak_bytes']=max(t['peak_bytes'],int(v['peak_bytes']))
write('cost_summary','split files prediction_s rank_unique_cpu_s event_s images forward_s global_images global_s peak_bytes',([s,sum(x['split']==s for x in r.values()),*t.values()] for s,t in cost.items()))
for v in read('rank/risk.csv.gz'):
 k=v['key'];u=r[k];p0=sparse(v['population']);assert sum(p0.values())==int(d[k]['T']) and pop.setdefault(k,p0)==p0
 if v['level']=='0':discount[u['scope']].update({j:float(v[j]) for j in ('total','valid','zero')})
write('discount','scope total valid zero fraction_removed',([n,*v.values(),1-v['valid']/v['total']] for n,v in discount.items()))
for v in read('rank/exchange.csv.gz'):
 k=v['key'];u=r[k];a=v['arm'];src=u['source'];sc=u['scope'];lev=int(v['budget']);gain=sparse(v['gain_bins']);loss=sparse(v['loss_bins']);assert sum(gain.values())==sum(loss.values())==int(v['swap']) and not ((gain+loss)-pop[k])
 if lev==1 and sc in ['old','extra']:
  if src=='UCR':assert d[k]['N']=='1'
  g=strata[sc,src,int(int(d[k]['T'])>24000),int(int(d[k]['long'])>0),int(int(d[k]['one'])>0),a];g.update(n=1,B=int(v['cap']),swap=int(v['swap']),tpin=int(v['in_true']),tpout=int(v['out_true']),farin=sum(gain[j] for j in range(30,36)),innerout=sum(loss[j] for j in range(6,12)),vus_sum=score[k].get(a,0)-score[k]['M2'] if a in armset else 0)
 if a in armset:
  for b,n in pop[k].items():bins[sc,a,lev,b].update(n=n,g=gain[b],l=loss[b])
write('exchange_strata','scope source gt24k has_long has_one arm files B swaps tp_in tp_out far_in inner_out mean_vus_delta',([*k,*list(v.values())[:-1],v['vus_sum']/v['n'] if k[-1] in armset else ''] for k,v in sorted(strata.items())))
write('exchange_bins','scope arm budget bin N gain loss gain_rate loss_rate',([*k,v['n'],v['g'],v['l'],v['g']/v['n'],v['l']/v['n']] for k,v in sorted(bins.items())))
normal=[];den={(v['scope'],v['variant']):v for v in read('stats/variant_denoms.csv')}
for v in read('stats/by_variant.csv'):
 if v['variant'] not in ['T0','D2','X0'] or not v['active']:continue
 s=v['scope'];t=v['variant'];n=int(den[s,t]['T']);nfiles=sum(1 for u in r.values() if u['scope']==s and u['variant']==t);normal.append([s,t,v['arm'],nfiles,int(float(v['active'])),float(v['active'])/nfiles,1e4*float(v['FP'])/n,float(v['wrong'])/n])
write('normal','split variant arm files active activation empty_per_10k normal_rate',normal)
trans=defaultdict(Counter);outcomes=defaultdict(Counter);locs={};last=None
for v in read('local/windows.csv.gz'):
 if not(v['curve']=='M2' and v['sm']=='Bi' and v['budget']=='K' and v['arm'] in ('A','B','B_LAST','C','D','L2_GUARD_LOCK2','L1_SAFE')):continue
 k=v['key'];locs[k,v['arm']]=set(v['hit_ids'].split(';'))-{''}
classes={v['eid']:int(v['size_bin']) for v in read('alarm/events.csv.gz')}
for k,u in r.items():
 A,B,C,D,G=[locs[k,n] for n in ['A','B','C','D','L2_GUARD_LOCK2']];uniq=D-C
 for name,ref,cmp in [('B_LAST:B',B,locs[k,'B_LAST']),('B_LAST:A',A,locs[k,'B_LAST']),('GUARD:D_only_vs_C',uniq,G&uniq),('GUARD:A',A,G),('L1_SAFE:A',A,locs[k,'L1_SAFE'])]:
  for kind in ['short','long']:
   t=outcomes[u['scope'],u['source'],u['variant'],name,kind];f=lambda e:sum((classes[z]==3)==(kind=='long') for z in e);t.update(before=f(ref),retained=f(ref&cmp),lost=f(ref-cmp),new=f(cmp-ref))
write('retention','scope source variant test kind before retained lost new',([*k,*v.values()] for k,v in sorted(outcomes.items())))
with gzip.open(p/'local/slots.csv.gz','rt') as f:
 for row in csv.reader(f):
  if row[2:5]!=['M2','Bi','K'] or row[5] not in ['D','L2_GUARD_LOCK2']:continue
  k=row[1];n=row[5];j=tuple(row[6:8]);v='NORMAL' if row[10]=='NORMAL' else 'REPEAT' if row[11]=='1' else 'LONG' if classes[row[10]]==3 else 'SHORT'
  if k!=last:vals={};last=k
  vals[n,j]=v;op=('D' if n!='D' else 'L2_GUARD_LOCK2')
  if (op,j) in vals:trans[r[k]['scope'],row[8],row[7],vals['D',j]][vals['L2_GUARD_LOCK2',j]]+=1
write('transitions','scope K order D_state NORMAL REPEAT SHORT LONG',([*k,*(v[x] for x in ['NORMAL','REPEAT','SHORT','LONG'])] for k,v in sorted(trans.keys() and trans.items())))
print('strata',len(strata),len(bins),len(trans))
