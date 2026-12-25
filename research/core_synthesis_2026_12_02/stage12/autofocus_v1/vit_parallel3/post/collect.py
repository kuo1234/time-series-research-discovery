"""Audit terminal receipts; hard fail on missing keys, partial scores or mismatched arms."""
from common import *
from collections import Counter
stage=sys.argv[1];u=B/stage;p=O/(stage+'_pred.json');seal=load(p);o=load(O/(stage+'_opened.json'));assert o['seal']==sha(p) and o['opened']>=seal['time'] and o['truth'].keys()==seal['files'].keys();seen=set();rows=Counter();worst=0.;t=stamp();perf=0
if stage!='DEV3':assert seal['freeze']==sha(O/'freeze.json') and seal['code']==load(O/'freeze.json')['required_before_freeze']['code_hashes']
for i in (0,1):
 d=u/'jobs'/str(i);f=d/'manifest.json';m=load(f);assert sha(f)==load(O/(stage+'_send.json'))['shards'][i] and m['parent']==o['seal'];assert not seen.intersection(m['files']);seen.update(m['files']);receipts={}
 for name in ['rank','event']:
  q=d/name/'receipt.json';assert sha(q)==load(O/(stage+'_'+name+'.json'))['shards'][i];r=load(q);assert r['manifest']==sha(f) and r['status']=='DONE' and not r['errors'] and r['files'].keys()==m['files'].keys();receipts[name]=r
 for k in m['files']:
  assert o['truth'][k]==m['truth'][k]==sha(u/'labels'/(k+'.npz')) and sha(u/'pred'/k/'seal.json')==m['files'][k]==seal['files'][k]
  def table(kind):
   q=d/kind/k/'result.json.gz';r=receipts[kind];assert sha(q)==r['files'][k];v=json.loads(gzip.decompress(q.read_bytes()));assert v['code']==r['code'] and isinstance(v['seconds'],float) and v['seconds']>=0;return v['tables']
  j=load(u/'pred'/k/'seal.json');a=table('rank');b=table('event');assert b['T']==j['T'] and b['N']==b['short']+b['long'];assert all(l[6]+l[8]+l[10]+l[11]==l[4] for l in b['local']);assert all(l[6]+l[8]==b['N'] for l in b['alarms']);arms=set(j['arms']);assert {'R1','W2_L4','M2','MASS','SHIFT','UP4'}<=arms
  core={n for n in arms if not n.startswith('PERM')};expected={(n,s) for n in arms for s in (['NONE','Bi','CAP240'] if n in core else ['NONE'])};assert len(a['files'])==len(expected) and len(b['dense'])==2*len(core) and len(b['exchange'])==6*len(arms);has_class=bool(np.ptp(readz(u/'labels'/(k+'.npz'))['y']))
  for z in a['files']:
   expected.remove((z['arm'],z['smooth']));assert z['status']==('NO_CLASS' if not has_class else 'OK' if z['arm'] in core else 'DIAGNOSTIC_ONLY');rows[z['status']]+=1;worst=max(worst,z.get('check',0));assert worst<=1e-9 and z['T']==j['T']
  perf+=a['worker_seconds']
assert seen==seal['files'].keys();dump(O/(stage+'_audit.json'),dict(status='DONE',files=len(seen),scores=rows,worker_seconds=perf,max_error=worst,opened=sha(O/(stage+'_opened.json')),receipts={a:sha(O/(stage+'_'+a+'.json')) for a in ['send','event','rank']},start=t,end=stamp()));print('VERIFIED',stage,len(seen),rows,worst)
