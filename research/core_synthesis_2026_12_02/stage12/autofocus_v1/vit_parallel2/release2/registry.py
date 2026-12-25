from base import *
from infer import panels
from datetime import datetime,timezone
w0=load(O/'W0.json');pf=load(O/'preflight.json');assert w0['baseline']==sha(O/'preflight.json') and w0['status']=='REPLAY_PASS';assert (len(w0['files']),w0['replay']['DUAL'])==(870,285)
r=pub/'receipts';r.mkdir(exist_ok=True);fr=pin['required_before_freeze'];assert fr['code_commit']=='f9c49c6e556e2a69ce0572c58d884d64925df5a8';assert all(sha(O/n)==h for n,h in fr['input_roster_sha256'].items());assert sha(O/'arm_registry.csv')==fr['arm_registry_sha256'];assert sha(O/'qrule.json')==fr['calibration_receipt_or_exclusion'];assert sha(O/'env.json')==fr['environment_sha256']
cal=load(O/'calibration.json');samples=load(B/'cal_samples.json');assert len(samples)==64 and sorted(x[2] for x in samples)[61]==cal['Q'] and cal['time']<fr['utc'];assert all(load(O/(s+'_input.json'))['time']>fr['utc'] for s in ('CHECK2','SHIFT2'))
for name in ['freeze.json','qrule.json','calibration.json','arm_registry.csv','env.json']:shutil.copyfile(O/name,pub/name)
for name in ['audit_terminal.json','review_pending.json']:shutil.copyfile(O/name,r/name)
for stage in (*stages,'OLD'):
 for q in ('event','rank'):
  if stage=='OLD' and q=='rank':continue
  for suffix in ('','_audit'):
   name=stage+'_'+q+suffix+'.json';shutil.copyfile(O/name,r/name)
assert load(O/'audit_terminal.json')['failed']==load(O/'audit_terminal.json')['pending']==[]
reports=[]
for f in sorted(O.glob('*.json')):
 j=load(f);reports.append(dict(record=f.name,sha256=sha(f),time=j.get('time',j.get('opened','NA')),files=len(j['files']) if isinstance(j.get('files'),dict) else j.get('n','NA')))
pd.DataFrame(reports).to_csv(r/'registry.csv',index=False)
meta=loadmeta();pan=panels('REAL');pan['Tuning48']=meta.loc[pf['groups']['TUNE']];rows=[];cost=[];bridge=[];n0={};roster=[];realmap={k:g for g,keys in pf['groups'].items() for k in keys};maps={g:load(O/(g+'_maps.json'))['files'] for g in [*set(realmap.values()),*stages[1:],'CAL2']};xx=0
for s,n in sizes.items():
 if s!='REAL':
  pp=B/s/'truth.json';assert sha(pp)==load(O/(s+'_input.json'))['truth'];syn=load(pp);keys=syn.keys();rec=load(B/s/'n0/seal.json');assert rec['files'].keys()==syn.keys() and rec['code']==sha('code/frozen_n0.py') and rec['weights']==fr['model_hashes'][1];assert all(sha(B/s/'n0'/(k+'.npy'))==h for k,h in rec['files'].items());n0[s]=dict(status='POST_SEAL_NOT_SCORED' if s!='CAL2' else 'CALIBRATION_ONLY_NOT_SCORED',n=n,sha=sha(B/s/'n0/seal.json'),utc=datetime.fromtimestamp(rec['time'],timezone.utc).isoformat(),weights=rec['weights']);assert s=='CAL2' or not load(O/(s+'_pred.json'))['n0']
 else:keys=realmap.keys()
 assert len(keys)==n;counts=collections.Counter()
 for k in sorted(keys,key=lambda k:key(s,k)):
  uid=key(s,k);tag=realmap[k] if s=='REAL' else s;t=maps[tag][k];z=t['cost'];assert z['code']==sha('code/gpu3.py');counts.update(images=z['images'],bytes=t['bytes'],seconds=z['seconds']);
  if s=='REAL':src=meta.at[k,'source'];group='NA';var='EXPOSED';over=int(meta.at[k,'overlap']);member='|'.join(name for name,frame in pan.items() if k in frame.index)
  else:src='family'+str(syn[k]['family']);group=anon(s,src,syn[k]['base']);var=syn[k]['variant'];over='NA';member=s
  roster.append([s,uid,src,group,var,over,member,tag]);rows.append([s,uid,t['T'],t['views'],z['images'],z['seconds'],z['peak'],t['bytes'],anon(uid,t['indices']),anon(uid,t['sha'])])
  if tag=='OLD':
   for nm,d in {**t['same_device'],'native':t['native'],'dual':t['dual'],'stable':t['stable']}.items():bridge.append([uid,nm,int(d['exact']),d['maximum'],d['mae'],d['corr'],t['slots'],t['shift_disagree']])
 cost.append(dict(split=s,files=n,images=counts['images'],gpu_elapsed_seconds=counts['seconds'],map_bytes=counts['bytes'],peak_bytes=max(maps[realmap[k] if s=='REAL' else s][k]['cost']['peak'] for k in keys)))
cols='split key source mother variant overlap panel cache_part'.split();ro=pd.DataFrame(roster,columns=cols);assert ro.key.is_unique and len(ro)==4390;ro.to_csv(pub/'roster.csv',index=False);pd.DataFrame(rows,columns='split key T W60 images gpu_seconds peak_bytes bytes indices_id map_id'.split()).to_csv(pub/'cache.csv',index=False)
pd.DataFrame(bridge,columns='key signal exact max_error mae corr slots disagreements'.split()).to_csv(r/'device.csv',index=False);pd.DataFrame(cost).to_csv(pub/'stats/cost.csv',index=False);dump(r/'supplemental_N0.json',n0);dump(r/'W0.json',dict(status=w0['status'],former=w0['native'],first_final='876ac341751235311a834122ed1f55e8e7db4b2a',baseline=pf['baseline'],f1=w0['f1'],replay=w0['replay'],files=len(w0['files'])))
assert all(k in set(ro.loc[(ro.split=='CAL2')&(ro.variant=='X0'),'key']) for k in [key('CAL2',x[-1]) for x in samples]);pd.DataFrame(sorted([[key('CAL2',k),t,v,q,d,z] for t,v,q,d,z,k in samples]),columns='key T views Q D Q60'.split()).to_csv(r/'X0.csv',index=False)
w=Writer(root/'w0');num=0
for k in sorted(realmap,key=lambda a:key('REAL',a)):
 uid=key('REAL',k);p=next((B/f'ledger{i}/ledger'/(k+'.json.gz') for i in range(2) if (B/f'ledger{i}/ledger'/(k+'.json.gz')).exists()));assert sha(p)==w0['files'][k];j=json.loads(gzip.decompress(p.read_bytes()));num+=1
 for row in j['capacity']:w.add('receipts/W0_capacity','arm kind slots exact radius3 radius2 window5 all_natural','REAL',uid,*row,j['all_natural'][int(row[1]=='all')])
 for n,counts,items in j['cuts']:
  w.add('receipts/W0_split','arm boxes empty matched unmatched cuts','REAL',uid,n,*counts,len(items))
  for i,*vals in items:w.add('receipts/W0_cuts','arm box events left right shared lost positive width retained reselected','REAL',uid,n,anon(uid,'w0',i),*vals)
 for row in j['rank']:w.add('receipts/W0_rank','arm up down up_pos down_pos far_up top_decile_up single_shift half_in half_normal half_far half_lost B_in B_normal B_far B_lost Bi_delta CAP_delta','REAL',uid,*row)
w.close();dump(root/'w0Counts.json',merge([w.folder]));print(num,cost)
