"""Collect only reviewed measurement products; never recursively copy a research directory."""
from pathlib import Path as P
import sys,os,hashlib,gzip,csv,datetime as dt,shutil,json,time
import pandas as pd
import numpy as np
from export import sha,load,save,utc,SPLITS,freeze,pins,run
base=P(sys.argv[1]);dest=base/'review_data';dest.mkdir();(dest/'logs').mkdir()
def copy(p,name=None):
 p=P(p);assert p.is_file() and not p.is_symlink();q=dest/(name or p.name);assert not q.exists();shutil.copyfile(p,q);assert sha(q)==sha(p)

def joined(name,files):
 fields=[];n=0
 with (dest/name).open('x',newline='') as f:
  wr=csv.writer(f,lineterminator='\n')
  for p in files:
   with p.open() as g:
    rd=csv.reader(g);head=next(rd)
    if not fields:fields=head;wr.writerow(fields)
    assert head==fields
    for row in rd:assert len(row)==len(fields);wr.writerow(row);n+=1
 assert n

for stage in ['alarm','summary','rank']:
 rec=load(base/stage/'receipt.json');dig=rec if stage=='summary' else rec['digests'];assert all(sha(base/stage/f)==h for f,h in dig.items())
for folder,files in [('alarm','alarms.csv.gz transitions.csv.gz pairs.csv.gz peak_slots.csv.gz cuts.csv.gz suppression.csv.gz outside.csv.gz roster.csv pred_seal.json posthoc_ceiling.csv'),('summary','summary.csv source.csv f1_by_source.csv layer_phase.csv.gz events.csv.gz outside_summary.csv'),('rank','files.csv.gz rank_changes.csv.gz')]:
 for n in files.split():copy(base/folder/n)
for n in ['freeze.json','handoff_checks.json']:copy(P('out')/n)
copy('out/environment.json','env.txt');assert sha(dest/'env.txt')==pins['environment_sha256'];copy('out/replay.csv.gz','baseline_replay.csv.gz')
check=load('out/checks.json');assert check['status']=='PASS' and check['maxerr']<=1e-9 and check['f1rows']==1056
status=load('post/status/PACK.json');review=load('post/pack_review/review_receipt.json');assert status['seal']==sha('post/pack_review/review_receipt.json') and not review['blocked'];assert sorted(review['unsafe'])==['CHECK_alarm','SHIFT_alarm'];assert all(t['state']=='DONE' for t in review['jobs'].values())
post=[]
for s in SPLITS:
 for k in ['alarm','rank']:
  q=P('post')/(s+'_'+k);post.append(q);r=load(q/'receipt.json');assert sha(q/'receipt.json')==review['jobs'][q.name]['receipt'];assert all(sha(q/n)==h for n,h in r['files'].items())
  if s!='REAL' and k=='alarm':
   assert sha(q/'safety.json')==review['jobs'][q.name]['audit'];copy(q/'safety.json',s+'_safety.json');copy(q/'variant_counts.csv',s+'_variants.csv')
for n in ['paired.csv','leave_one.csv']:joined(n,[q/n for q in post])
joined('cost.csv',[base/k/(k+'_cost.csv') for k in ['alarm','rank']]);cost=pd.read_csv(dest/'cost.csv');assert len(cost)==4876
input_seal={s:load('out/'+s+'_input.json') for s in ['DEV','CHECK','SHIFT','OLD']};input_seal['REAL']=dict(archive=sha('out/input_870.json'),time=load('out/input_870.json')['time'],files=870);save(dest/'input_seal.json',input_seal)
score={k:load(base/k/(k+'_scores.json')) for k in ('alarm','rank')};score['V7']=load('out/score7.json');score['V7_pred']=load('out/probe_pred.json');score['V7_open']=load('out/score7_lock.json');score['aggregation']=review['jobs'];save(dest/'score_seal.json',score)
checks={k:load(base/k/'receipt.json') for k in ('alarm','rank')};checks['synthetic']={s:load('out/'+s+'_validation.json') for s in SPLITS if s!='REAL'};checks.update(baseline=check,baseline_alarm_rows=load('post/REAL_alarm/receipt.json')['checks'],handoff=load('out/handoff_checks.json'),dev_smoke=load('out/dev_smoke.json'),V7_impulse=240,real_lock=sha('out/real_lock.json'),real_pred=sha('out/real_pred_seal.json'),freeze=sha('out/freeze.json'));assert checks['baseline_alarm_rows']==4200 and checks['rank']['counts']['priority_checks']==5220
# Private index contains only digests; cross-check both curves and the JSON for each handoff.
index=load('private/handoff/index.json');assert len(index)==870
for k,d in index.items():
 for name,r in d.items():
  assert name in ('M2','V6_FULL');q=P('private/handoff')/name/(k+'.json.gz');assert sha(q)==r['sha'];j=json.loads(gzip.decompress(q.read_bytes()));assert j['manifest']['key']==k and j['manifest']['contract_sha256']==pins['plan_hashes']['PROTOCOL.md']
  for curve,x in j['curves'].items():assert x['ref']==k+'.'+curve+'.npy' and sha(q.parent/x['ref'])==x['sha256']
manifest=base/'private_manifest.json';save(manifest,dict(handoff=sha('private/handoff/index.json'),pred=sha(dest/'pred_seal.json'),score=sha(dest/'score_seal.json'),source=sha(dest/'input_seal.json'),gpu={s:sha('private/gpu/'+s+'.json') for s in ('DEV','OLD','CHECK','SHIFT')}));checks['private_manifest_sha256']=sha(manifest);save(dest/'checks.json',checks)
# Reconstruct rank sensitivity, including whole-source and remove-two diagnostics.
x=pd.read_csv(dest/'files.csv.gz',float_precision='round_trip');assert not x.duplicated(['split','key','arm','smooth']).any();assert x['check'].max()<=1e-9
roster=pd.read_csv(dest/'roster.csv',dtype={'overlap':str},keep_default_na=False);x=x.merge(roster[['split','key','source','family','overlap','dual']],on=['split','key'],validate='many_to_one');x.loc[x.split!='REAL','source']='F'+x.family.astype(str);y=x[x.split=='REAL'];clean=y.overlap=='0';u=y.panel=='U350';e=y.panel=='New472';rank=pd.concat([x,y[u&clean].assign(panel='U279'),y[e&clean].assign(panel='New248'),y[u|e].assign(panel='Full822'),y[(u|e)&clean].assign(panel='Full527'),y[y.dual==1].assign(panel='Old129'),y[u&~y.source.isin(['Stock','TAO','TODS'])].assign(panel='Other327'),y[u&(y.source!='YAHOO')].assign(panel='U_noYAHOO')]);agg=['panel','arm','smooth'];metrics=['VUS-PR','AP','full','AUC-PR','AUC-ROC','VUS-ROC'];g=rank.groupby(agg);summary=g[metrics].mean();summary['files']=g.size();summary['eligible']=g['VUS-PR'].count();summary.reset_index().to_csv(dest/'rank_summary.csv',index=False);rank.groupby(agg+['source'])[metrics].mean().reset_index().to_csv(dest/'rank_source.csv',index=False)
sensitivity=[]
for (panel,sm),v in rank[rank.arm.isin(['M2','N0','V4_BOTH'])].groupby(['panel','smooth']):
 for metric in ['VUS-PR','AP','full']:
  wide=v.pivot(index=['source','key'],columns='arm',values=metric)
  for name in ('M2','N0'):
   if name not in wide or 'V4_BOTH' not in wide or wide[name].count()!=wide.V4_BOTH.count():continue
   diff=(wide.V4_BOTH-wide[name]).dropna().sort_values(ascending=False);src=diff.groupby(level=0).mean()
   if len(src):sensitivity.append(dict(panel=panel,smooth=sm,metric=metric,baseline=name,n=len(diff),delta=diff.mean(),source_mean=src.mean(),worst=src.idxmin(),worst_delta=src.min(),without_top_two=diff.iloc[2:].mean()))
pd.DataFrame(sensitivity).to_csv(dest/'rank_sensitivity.csv',index=False)
paired=pd.read_csv(dest/'paired.csv');primary=paired[(paired.panel.isin(['U350','U279']))&(paired.rule!='sensitivity')];assert len(primary) and (primary.verdict=='FAIL').any();assert (primary[(primary.left=='V4_BOTH')&(primary.right=='M2')&(primary.smooth=='NONE')&(primary.metric=='VUS-PR')].delta<0).sum()==2
save(dest/'decision.json',dict(run=run,primary='V6_FULL',gate='STOP_UNSAFE',baseline='M2-P0',promotion=False,join='NOT_RUN',real_exposed=True,required_rows=primary.verdict.value_counts().to_dict(),reason=['CHECK & SHIFT long-event fragmentation and additional empty children','U350 and U279 raw VUS-PR declined vs M2','See paired.csv and individual safety files for all tests'],detail='No splicing of ablation results. DEV not used to pass the gate.'))
# Timing is shared per pipeline. Do not multiply by the number of arms.
starts={'V0':load('out/inventory_lock.json')['time'],'SYN':input_seal['DEV']['time'],'V7L':input_seal['OLD']['time'],'V7P':input_seal['OLD']['time'],'V8':load('out/received_pred.json')['time'],'PACK':review['jobs']['REAL_rank']['state'] and load('post/REAL_rank/receipt.json')['time']};end_alarm=cost.loc[cost.task=='alarm','end_utc'].max();end_rank=cost.loc[cost.task=='rank','end_utc'].max();jobs=[]
for r in csv.DictReader(open('plan/jobs.csv')):
 j=r['job'];start=starts.get(j,load('out/real_lock.json')['time']);end=dict(V0=check['time'],SYN=end_rank,V7L=score['V7']['time'],V7P=score['V7']['time'],V8=checks['handoff']['time'],PACK=time.time(),V4=end_rank,V6=end_rank).get(j,end_alarm);n=129 if j in ('V1B','V7L','V7P') else 870 if j in ('V5K','V5X','V8') else 350 if j=='V0' else 1568 if j=='SYN' else 1 if j=='PACK' else 2438
 jobs.append(dict(**r,run=run,planned=n,actual=n,start_utc=utc(start),end_utc=utc(end),status='STAGED' if j=='PACK' else 'DONE',restriction=dict(V1B='Old129 token subset',V6='STOP_UNSAFE',V8='Private only; no JOIN',V7L='Not bit exact',V7P='Extra views',V0='Full N0 replay U350; M2 reconstruction 870',PACK='Data staging only; archive verification external').get(j,'')))
pd.DataFrame(jobs).to_csv(dest/'jobs.csv',index=False)
errors=[['V0','replay.py','KeyError M2 input','replay2.py'],['V0','replay2.py','source aggregates included','replay3.py'],['DEV','safety.py','empty cut list omitted','safety2.py'],['diagnostic','priority_input.py','isolated NumPy not available','configured environment'],['diagnostic','GPU parity','DEV scores differed across both devices','retained original N0']]
for r in x[x.status!='OK'].itertuples():errors.append([r.split,r.key+':'+r.arm+':'+r.smooth,r.status, r.error if isinstance(r.error,str) else 'risk counts retained'])
pd.DataFrame(errors,columns=['stage','item','reason','action']).to_csv(dest/'errors.csv',index=False)
# Generate sanitized job receipts instead of copying stdout, SSH banners or tracebacks.
with (dest/'logs/verified.jsonl').open('x') as f:
 for k,j in sorted(review['jobs'].items()):print(json.dumps(dict(job=k,**j),sort_keys=True),file=f)
 for s in ['OLD','DEV','CHECK','SHIFT']:
  meta=load('out/'+s+'_maps.json');gpu=load('private/gpu/'+s+'.json');assert meta['gpu']==sha('private/gpu/'+s+'.json');print(json.dumps(dict(stage=s,images=sum(v['images'] for v in meta['files'].values()),gpu_seconds=sum(v['seconds'] for v in meta['files'].values()),peak_bytes=gpu['peak'],map_seal=sha('out/'+s+'_maps.json'))),file=f)
 for s in ['DEV','CHECK','SHIFT']:
  n0=load('private/'+s+'/n0/seal.json');assert len(n0['files'])==SPLITS[s];print(json.dumps(dict(stage=s,model='N0',files=len(n0['files']),end=utc(n0['time']),digest=sha('private/'+s+'/n0/seal.json'))),file=f)
files={p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*') if p.is_file()};save(base/'transfer.json',files);print('DATA_READY',len(files),sha(base/'transfer.json'))
