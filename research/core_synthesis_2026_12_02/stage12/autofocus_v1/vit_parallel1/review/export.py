"""Private host only. Validate receipts before writing de-identified tables to fresh output directories."""
import csv,datetime as dt,gzip,hashlib,json,os,re,sys,time
from collections import Counter,defaultdict
from pathlib import Path as P
import numpy as np
import pandas as pd
from contextlib import ExitStack

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(P(p).read_bytes())
def utc(t):return (dt.datetime.fromtimestamp(t,dt.timezone.utc) if isinstance(t,(float,int)) else dt.datetime.fromisoformat(t)).isoformat()
def save(p,x):
 with open(p,'x') as f:json.dump(x,f,sort_keys=True,allow_nan=False,indent=1)
freeze=load('out/freeze.json');pins=freeze['artifacts_to_fill_before_freeze'];run=pins['run_id'];assert sha('out/freeze.json')=='f1ab9f565f79a863a66f958fc09113a45b5b548e0998166fae394576809f20d9'
for d,items in [('code',pins['code_hashes']),('plan',pins['plan_hashes'])]:assert all(sha(P(d)/n)==h for n,h in items.items())
assert sha('out/real_pred_seal.json')=='5e8225026b5c22b9f9ed19ed84def95ea28db68c69eb234ab90c6825d3bccfd4'
assert sha('../vec870/private/list.csv')==load('../vec870/out/roster.json')['list_sha']
real={r['key']:{n:r[n] for n in ('T','source','overlap','scope')} for r in csv.DictReader(open('../vec870/private/list.csv'))};old=load('out/input_129.json')['files'];panels={'old':'U350','extra':'New472','tune':'Tuning48'}
SPLITS={'REAL':870,'DEV':224,'CHECK':896,'SHIFT':448}
fields={'transitions':'arm smooth alpha event_id single short covered primary multi split_next double_next', 'peak_slots':'arm smooth parent_id order_in_output mod4 primary distance_bin right same_mod4_block hit repeated short_hit single_hit before_hit', 'cuts':'curve smooth alpha arm parent_id depth reason width_bin positive_removed normal_removed endpoints_in_distinct_events endpoints_in_same_event_cut', 'suppression':'curve smooth alpha arm parent_id reason width_before width_after positive_removed normal_removed had_event'}
metrics='AUC-PR AUC-ROC VUS-PR VUS-ROC Standard-F1 PA-F1 Event-based-F1 R-based-F1 Affiliation-F AP full check'.split()
class Table:
 def __init__(self,name,columns):
  self.keys=columns;self.n=0;self.name=name;f=stack.enter_context(gzip.open(dest/(name+'.csv.gz'),'xt',compresslevel=3,newline=''));self.w=csv.writer(f,lineterminator='\n');self.w.writerow(['run','split','panel','key','row_id']+columns)
 def write(self,common,j,values):
  assert len(values)==len(self.keys);self.w.writerow([*common,j,*values]);self.n+=1

def rows(d):
 with open(d) as f:yield from csv.DictReader(f)
def export_tables(kind,dest):
 root=P('private');pred={};scores={};cost=[];roster=[];counts=Counter();rank_check=0.;result={};outside=Counter();n_input=0
 if kind=='rank':
  assert load('post/status/PACK.json')['state']=='REVIEW_REQUIRED';review=load('post/pack_review/review_receipt.json');assert review['blocked']==[] and review['state']=='STOP_UNSAFE' and all(v['state']=='DONE' for v in review['jobs'].values());fast={}
  for name in ['eva','rest']:
   p=root/'priority1'/(name+'.json');assert sha(p)==load(p.with_name(name+'_verified.json'))['source'];fast.update(load(p)['files'])
  assert len(fast)==870
 for stage,size in SPLITS.items():
  print('EXPORT',stage,kind,flush=True);isreal=stage=='REAL';records={};open_times=[];rp=root/stage
  if not isreal:
   cert=load('out/'+stage+'_input.json');assert sha(rp/'truth.json')==cert['truth'];meta=load(rp/'truth.json');m=load('out/'+stage+'_maps.json')['files'];assert len(meta)==len(m)==size
   if stage!='DEV':assert utc(cert['time'])>pins['utc']
  folders=[root/('shard'+str(i)) for i in range(2)] if isreal else [rp/'experiment'];allpred=load('out/real_pred_seal.json' if isreal else rp/'experiment/out/pred_seal.json');assert len(allpred['files'])==size;sealed=utc(allpred['time']);pred[stage]=dict(utc=sealed,files={})
  for q in folders:
   base=q if isreal else q/'out';s=load(base/'pred_seal.json');j=load(q/'score_input.json');r=load(base/(kind+'.json'));t0=utc(j['time']);assert j['seal']==sha(base/'pred_seal.json') and sealed<=t0 and set(j['truth'])==set(r['files'])==set(s['files']);assert r['code']==pins['code_hashes']['alarms.py' if kind=='alarm' else 'rank_eval.py'];open_times.append(t0)
   for k,sig in sorted(s['files'].items()):
    assert k not in records and re.fullmatch(r'u\d{4}|s\d{5}',k);file=q/'pred'/k/'seal.json';assert sha(file)==allpred['files'][k]==sig;info=load(file);assert info['code']==s['code'] and utc(info['time'])<=t0
    pred[stage]['files'][k]=dict(seal=sig,arms=info['arms'],input=info['input'],**info['files']);p=q/kind/k/'result.json.gz';assert sha(p)==r['files'][k];o=json.loads(gzip.decompress(p.read_bytes()));assert o['code']==r['code'];records[k]=r['files'][k];tables=o['tables'];n_input+=1
    if isreal:
     meta1=real[k];panel=panels[meta1['scope']];row=dict(source=meta1['source'],family='',base='',variant='',overlap=meta1['overlap'],T=meta1['T']);images=seconds=''
    else:
     panel=stage;row=dict(source='',family=meta[k]['family'],base=meta[k]['base'],variant=meta[k]['variant'],overlap='',T=m[k]['T']);images=m[k]['images'];seconds=m[k]['seconds']
    common=[run,stage,panel,k];roster.append(dict(run=run,split=stage,panel=panel,key=k,**row,dual=int(k in old),N0=int(not isreal or panel=='U350'),role='exposed' if isreal else stage));cost.append(dict(run=run,split=stage,key=k,task=kind,seconds=o['seconds'],worker_maxrss_KiB=o['maxrss'],end_utc=utc(o['time']),predict_seconds=info['seconds'] if kind=='alarm' else '',M2_views=images if kind=='alarm' else '',M2_seconds=seconds if kind=='alarm' else ''))
    assert set(tables)<=set(fields)|{'alarms','pairs','outside','files','rank_changes'}
    for n,entries in tables.items():
     if not entries:continue
     if n not in result:
      if n in fields:cols=fields[n].split()
      elif n=='files':cols='arm smooth constant hash w T status error'.split()+metrics
      else:
       cols=list(entries[0]);cols+=dict(alarms=['five','win_points'],outside='extra_cells add_peaks add_pts add_hits add_empty add_tp11 add_tp add_fp_points'.split(),rank_changes=['quota']).get(n,[])
       cols=list(dict.fromkeys(cols))
      result[n]=Table(n,cols+['seed_rep'])
     table=result[n];cols=table.keys[:-1];quota=Counter()
     for i,e in enumerate(entries):
      if n in fields:
       vals=e;arm=e[3] if n in ('cuts','suppression') else e[0]
       if n=='cuts':vals[7]='0' if not e[7] else '1' if e[7]==1 else '2-4' if e[7]<=4 else '5-8' if e[7]<=8 else '9+'
      else:
       arm=e['arm'];assert e.keys()<=set(cols)
       if n=='rank_changes':e['quota']=('B/2','B','ALL')[quota[arm]];quota[arm]+=1
       if n=='files':
        counts[e['status']]+=1
        if e['status']!='NO_CLASS':
         assert e['check']<=1e-9 and e['VUS-PR'] is not None
         if isreal and arm in ('M2','V4_BOTH') and e['smooth']!='F':
          a=fast[k][arm+'_'+e['smooth']];assert a['curve']==e['hash'];diff=abs(a['score']-e['VUS-PR']);rank_check=max(rank_check,diff);assert diff<=1e-9;counts['priority_checks']+=1
       if n=='alarms':assert e['covered']+e['fn']==e['N'] and e['tp11']+e['fn11']==e['N'] and e['tp11']+e['fp11']==e['boxes'] and e['points']<=int(row['T'])
       if n=='outside' and e['budget']=='K' and arm=='ABSTAIN':outside[panel]+=e['S_net1'];outside['New248']+=e['S_net1']*int(panel=='New472' and int(row['overlap'])==0)
       vals=[e.get(c,'') for c in cols]
      rep=re.search(r'RAND(\d{2})',arm);table.write(common,i,[*vals,rep[1] if rep else ''])
  assert len(records)==size;scores[stage]=dict(files=records,open_utc=open_times,code=r['code'])
 assert n_input==2438
 pd.DataFrame(cost).to_csv(dest/(kind+'_cost.csv'),index=False)
 if kind=='alarm':
  pd.DataFrame(roster).to_csv(dest/'roster.csv',index=False);save(dest/'pred_seal.json',pred);ceiling(dest,outside)
 else:assert pred==load(dest.parent/'alarm/pred_seal.json')
 save(dest/(kind+'_scores.json'),scores);return dict(time=time.time(),inputs=n_input,counts=counts,priority_max_error=rank_check,rows={k:v.n for k,v in result.items()})

def ceiling(dest,observed):
 a=P('../m3_38/out/files.csv');b=P('../m3_34/out/ceiling.csv');assert sha(a)=='a7af7825743fa00ae30aec3896ab2568b4647a03012c04e8941e85b93c85c7a3' and sha(b)=='1b29bb406cd515337e1b50345647c030a67fbfeae2af0485b52fcb88528c3d1c';c={t['key']:int(t['soneK']) for t in rows(b)};g=Counter();v=Counter()
 for t in rows(a):
  if t['stratum']!='ALL' or t['arm']!='BASE':continue
  k=t['key'];p=panels[real[k]['scope']];s=int(t['S1'])
  for n in [p]+(['New248'] if p=='New472' and t['overlap']=='0' else []):g[n]+=int(t['flag']=='1' and c[k]>s and t['lossS1']=='0');v[n]+=s
 out=[]
 for n,expected in [('U350',13),('New472',13),('New248',0)]:
  assert g[n]==expected and observed[n]<=expected;out.append(dict(panel=n,M2_S1=v[n],fixed_donor_upper_gain=g[n],V5_K_net=observed[n]))
 pd.DataFrame(out).to_csv(dest/'posthoc_ceiling.csv',index=False)

if __name__=='__main__':
 kind=sys.argv[1];assert kind in ('rank','alarm');dest=P(sys.argv[2])/kind;dest.mkdir()
 with ExitStack() as stack:summary=export_tables(kind,dest)
 summary['digests']={p.name:sha(p) for p in dest.iterdir()};summary['code']=sha(__file__);save(dest/'receipt.json',summary);print('READY',summary['rows'])
