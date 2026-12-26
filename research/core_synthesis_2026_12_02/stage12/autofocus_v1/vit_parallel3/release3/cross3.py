from base import *
from collections import Counter
from ranking import isolated
import riskgrid,location,runpy
runpy.run_path('code/test3.py',run_name='__main__');runpy.run_path('post/riskgrid.py',run_name='__main__')
ledger=P('surge/replay1');j=load(ledger/'ledger.json');assert sha('surge/audit.py')==j['code'];report={};prev=set();invalid=Counter();synth={};loads={}
for s in stages:
 a,b=sealed(s);cnt=Counter();worst=0;checks=Counter()
 if s!='REAL':
  ds=load(B/s/'digests.json');allhash=set(ds['exact']+ds['rounded']);assert not prev&allhash;prev|=allhash
  truth0=load(B/s/'truth.json');blocks=load(B/s/'block_order.json');inp=load(O/(s+'_input.json'));assert sha(B/s/'truth.json')==inp['truth'];assert len(blocks)==4*pin['bases_per_family'][s]
  for fam,bb in blocks:
   group={v['variant']:k for k,v in truth0.items() if (v['family'],v['base'])==(fam,bb)}
   if s=='STRESS3':
    for texture in [0,1]:
     for kind in [0,1,5,600,601]:
      aa,bb0,cc=[readz(B/s/'truth'/(group[f'{texture}_{kind}_{l}']+'.npz')) for l in ['4800_0','4800_1','30000_0']];assert np.array_equal(aa['original'],bb0['original']) and np.array_equal(aa['original'],cc['original'][12600:17400]) and np.array_equal(aa['y'],cc['y'][12600:17400]);checks['matched_center']+=1
   else:
    assert set(group)==set(pin['core_variants']);d={name:(np.load(B/s/'x'/(k+'.npy')),truth(s,k,a)[0]) for name,k in group.items()}
    for l,r in [('T4','T5'),('D0','D1'),('D4','D5'),('X2','X3')]:assert np.array_equal(d[l][0]!=d[r][0],d[l][1]!=d[r][1]);checks[l+'_'+r]+=1
    origin=d['X0'][0]
    for name in ['X4','X5']:
     shift=d[name][0]-origin;signs=[int(np.sign(shift[l])) for l,r in intervals(d[name][1])];assert len(signs)==4 and np.all(np.diff(signs)!=0);checks['polarity']+=1
    assert [r[0]-l[0] for l,r in zip(intervals(d['X4'][1]),intervals(d['X5'][1]))]==[1,-1,1,-1];checks['X_shift']+=1
    for name,(x,y) in d.items():
     for l,r in intervals(y):checks['cross60']+=int(l//60!=(r-1)//60);checks['last_window']+=int(r>len(y)-60);checks['on_boundary']+=int(l%60==0 or r%60==0)
  synth[s]=checks
 for k,t in tables(s,'rank'):
  f=ledger/s/(k+'.json');assert sha(f)==j['files'][s][k];q=load(f);assert q['seal']==b['files'][k] and q['truth']==a['truth'][k];expected={(n,u):(h,ap) for n,u,h,ap in q['rows']}
  for row in t['files']:
   h,ap=expected.pop((row['arm'],row['smooth']));cnt['rows']+=1;cnt[row['smooth']+'_hash_diff']+=int(h!=row['hash']);assert (ap is None)==(row['status']=='NO_CLASS')
   if ap is not None:worst=max(worst,abs(ap-row['AP']));cnt['AP']+=1
  assert not expected and worst<=1e-9
 report[s]=dict(counts=cnt,max_AP_error=worst);print(s,report[s],checks)
 for k,rh in b['files'].items():
  p=B/s/'pred'/k;seal=load(p/'seal.json');v=p/'views.pkl.gz';assert sha(v)==seal['files'][v.name] and sha(p/'seal.json')==rh
  data=pickle.loads(gzip.decompress(v.read_bytes()));hand=data['handoff'];detail=data['detail']['M2','Bi','K'];assert hand['answers']=='NOT_RUN' and len(hand['selected'])<=64
  if s=='REAL':
   bp=B/s/'index'/(k+'.json.gz');base= json.loads(gzip.decompress(bp.read_bytes()));assert hand==location.handoff(base,detail)
  for arm,rows in hand['groups'].items():
   seeds={q[2] for q in rows};assert len(rows)==len(seeds)==len({q[7] for q in rows});invalid[s]+=len(rows)
   for _,order,seed,x,l,r,ready,ad,opt in rows:
    assert (ad==seed or ready and order and opt and l<=ad<r and ad==x and abs(ad-seed)<=2 and ad not in seeds)
    if not (opt and order and l<=x<r):assert not ready and ad==seed
 assert invalid[s]>0
assert sum(r['counts']['rows'] for r in report.values())==j['total'];dump(pub/'receipts/device.json',dict(cross=report,code=j['code'],ledger=sha(ledger/'ledger.json'),policy='Compare AP at 1e-9; no score substitution. Hashes need not match across devices.'));dump(pub/'receipts/syn.json',synth);dump(pub/'handoff_invalid.json',dict(status='PASS',slots=invalid,cases=['None','bool','float','reject','-3','+3','below','above','occupied','expired'],real='re-evaluate frozen location.handoff, identical',synthetic='frozen embedded assertions plus sealed structural checks',grid=7,riskgrid=2928,VLM='NOT_RUN',JOIN='NOT_RUN'))
