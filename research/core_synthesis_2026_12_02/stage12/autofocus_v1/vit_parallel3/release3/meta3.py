from base import *
rec=pub/'receipts';rec.mkdir();meta=loadmeta();roster=[];audit={}
for n in ['freeze.json','arm_registry.csv','env.json']:shutil.copyfile(O/n,pub/n)
for n in ['B0.json','batch_terminal.json','dev.json','old_exchanges.csv','old_panels.csv','old_loss_bins.csv']:shutil.copyfile(O/n,rec/n)
shutil.copyfile('plan/jobs.csv',pub/'jobs.csv')
for p in pin['files']:
 dest=pub/p;dest.parent.mkdir(exist_ok=True);shutil.copyfile(p,dest)
for s in stages:
 a,b=sealed(s);inp=load(O/(s+'_input.json'));audit[s]=dict(input=sha(O/(s+'_input.json')),prediction=a['seal'],started=b['start'],sealed=b['time'],opened=a['opened'],freeze=b['freeze'],files=len(a['truth']),opening=sha(O/(s+'_opened.json')))
 for lab in ('input','audit','rank','send','event'):
  p=O/(s+'_'+lab+'.json');shutil.copyfile(p,rec/p.name)
 if s=='REAL':
  f=B/s/'mapping.json';assert sha(f)==inp['mapping'];mapping=load(f)
 else:
  f=B/s/'truth.json';assert sha(f)==inp['truth'];truths=load(f);blocks=load(B/s/'block_order.json');audit[s]['blocks']=sha(B/s/'block_order.json');gpu=load(B/'gpu3'/(s+'.json'));audit[s]['gpu']={n:v for n,v in gpu.items() if n in ('images','seconds','peak','code','torch','clip')};audit[s]['maps']=sha(O/(s+'_maps.json'));audit[s]['gpu_receipt']=sha(B/'gpu3'/(s+'.json'))
 for k in a['truth']:
  if s=='REAL':
   m=meta.loc[mapping[k]];src=m.source;scope=m.scope;overlap=int(m.overlap);block=-1;var='REAL'
  else:
   v=truths[k];src='family'+str(v['family']);scope=s;overlap=0;block=blocks.index([v['family'],v['base']]);var=v['variant']
  roster.append([s,key(s,k),src,scope,overlap,block,var])
assert len(set(r[1] for r in roster))==len(roster)==3590
with (pub/'roster.csv').open('x') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow('split key source scope overlap block variant'.split());w.writerows(sorted(roster))
dump(rec/'seals.json',audit);dump(rec/'timing.json',{p.stem:{k:v for k,v in load(p).items() if k in ['start','end','rc','status']} for p in O.glob('task*.json')})
j=load(B/'global3/DEV3.json');dump(rec/'visual.json',{n:j[n] for n in ('images','seconds','peak','blank','blank_bands','periodic')});print(collections.Counter(r[3] for r in roster));print(audit['CHECK3'])
