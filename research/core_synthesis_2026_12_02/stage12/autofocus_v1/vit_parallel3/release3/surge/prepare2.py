"""Private event-side inputs for paired statistics. No native ranking rows are imported."""
from verified import *
import collections
assert sha(O/'freeze.json')=='bceeac44f0a452a270554e4637dd49b86c071eb5d4f101fe311f27eeb38fd1a2'
root=P(sys.argv[1]);root.mkdir(mode=0o700);start=stamp();stages=dict(REAL=870,CHECK3=1280,SHIFT3=640,STRESS3=480,DEV3=320);tasks=[];pins={}
for s,size in stages.items():
 a,b=sealed(s);seen=set();assert len(a['truth'])==size;src=B/s
 pins[s]=dict(event=sha(O/(s+'_event.json')),opened=sha(O/(s+'_opened.json')),seal=a['seal'],order=sha(src/'block_order.json') if s!='REAL' else None)
 for i,h in enumerate(load(O/(s+'_event.json'))['shards']):
  d=src/'jobs'/str(i);f=d/'manifest.json';m=load(f);ticket=d/'event/receipt.json';r=load(ticket)
  assert sha(ticket)==h and r['status']=='DONE' and not r['errors'] and r['manifest']==sha(f)==load(O/(s+'_send.json'))['shards'][i] and m['parent']==a['seal']
  assert r['code']==sha('post/events.py') and m['files'].keys()==r['files'].keys()
  for k,q in r['files'].items():
   assert k not in seen and m['truth'][k]==a['truth'][k] and m['files'][k]==b['files'][k];seen.add(k);tasks.append((s,k,d/'event'/k/'result.json.gz',q,a['truth'][k],b['files'][k]))
 assert seen==set(a['truth'])
dump(root/'inputs.json',pins)
def one(job):
 s,k,path,h,hy,hp=job;cool();assert sha(path)==h;v=json.loads(gzip.decompress(path.read_bytes()));assert v['code']==sha('post/events.py')
 t=v['tables'];f=B/s/'labels'/(k+'.npz');p=B/s/'pred'/k/'seal.json';assert sha(f)==hy and sha(p)==hp
 y=readz(f)['y'];T=len(y);assert T==t['T']==load(p)['T'] and np.isin(y,[0,1]).all();ev=intervals(y);N=len(ev);assert N==t['N']==t['short']+t['long'];assert sum(b-a<=60 for a,b in ev)==t['short']
 alarms={tuple(j[:3]):j[3:] for j in t['alarms']};assert len(alarms)==len(t['alarms']);arms=sorted({x[0] for x in alarms});modes=['0.1','0.01','0.001','K_M2']+(['K_N0'] if 'N0' in arms else []);sm=['Bi','CAP240']
 x=np.array([[[alarms[n,u,a] for a in modes] for u in sm] for n in arms],dtype='i8');assert x.shape==(len(arms),2,len(modes),17) and np.all(x>=0) and np.all(x[...,3]+x[...,5]==N) and np.all(x[...,2]+x[...,9]+x[...,11]==N)
 assert np.all(x[:,:,3,6]==x[arms.index('M2'),:,0,6]);
 if 'N0' in arms:assert np.all(x[:,:,4,6]==x[arms.index('N0'),:,0,6])
 dense={(n,u):z for n,u,z in t['dense']};g=np.array([[dense[n,u] for u in sm] for n in arms],dtype='i8');assert g.shape==(len(arms),2,61,3) and np.all(g>=0) and np.array_equal(g[:,:,0:60:20,:],x[:,:,:3,:][...,[1,7,9]])
 slots={};
 for row in t['local']:
  assert row[6]+row[8]+row[10]+row[11]==row[4] and len(set(row[13]))==row[6]+row[8]
  assert slots.setdefault(tuple(row[:3]),row[4:6])==row[4:6]
 return s,k,arms,[T,int(T-y.sum()),N,t['short'],t['long']],x,g,len(alarms),len(t['local'])
items=collections.defaultdict(dict);totals=collections.Counter()
with get_context('fork').Pool(6) as pool:
 for i,(s,k,n,c,x,g,m,l) in enumerate(pool.imap_unordered(one,tasks,chunksize=4),1):
  items[s][k]=(n,c,x,g);totals.update(files=1,alarms=m,slots_checked=l,dense_points=len(n)*122)
  if i%300==0 or i==len(tasks):print('CHECK',i,stamp())
artifacts={}
for s,data in items.items():
 assert len(data)==stages[s];sets=sorted(set(tuple(z[0]) for z in data.values()))
 for i,arms in enumerate(sets):
  keys=sorted(k for k,z in data.items() if tuple(z[0])==arms);f=root/(s+'_'+str(i)+'.npz');assert not f.exists();np.savez(f,keys=keys,arms=arms,base=[data[k][1] for k in keys],alarms=[data[k][2] for k in keys],dense=[data[k][3] for k in keys]);artifacts[f.name]=sha(f)
dump(root/'verified.json',dict(start=start,end=stamp(),program=sha(__file__),counts=totals,files=artifacts,inputs=sha(root/'inputs.json')));print('VERIFIED',totals,stamp())
