"""Detached verification and PACK staging only. No network publishing, no raw records in outgoing receipts."""
from pathlib import Path as P
import hashlib,json,time,subprocess as sp,sys,os,datetime,traceback,csv,gzip
from concurrent.futures import ThreadPoolExecutor,as_completed
load=lambda p:json.loads(P(p).read_bytes());sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
post=P('post');status=post/'status';status.mkdir(exist_ok=True);assert sha('out/freeze.json')=='f1ab9f565f79a863a66f958fc09113a45b5b548e0998166fae394576809f20d9'
def store(name,data):
 tmp=status/(name+'.tmp');tmp.write_text(json.dumps(dict(timestamp=time.time(),**data),sort_keys=True));os.replace(tmp,status/(name+'.json'))
def wait(path,session,stage,kind):
 while not path.is_file():
  if sp.run(['tmux','has-session','-t','='+session],capture_output=True).returncode and not path.is_file():raise RuntimeError('producer exited before seal')
  if stage!='REAL' and stage!='V7' and not P(f'private/{stage}/n0/seal.json').is_file() and sp.run(['tmux','has-session','-t','=vp1n0'],capture_output=True).returncode:raise RuntimeError('N0 dependency missing')
  if stage in ('CHECK','SHIFT') and time.time()-P('out/freeze.json').stat().st_mtime>86400 and not P('private/gpu/'+stage+'.json').exists():raise RuntimeError('GPU archive pending for 24h; manual check')
  time.sleep(60)
def execute(name,kind):
 tag=name+'_'+kind;store(tag,dict(state='WAITING'));print('WAIT',tag)
 if name=='V7':
  p=P('out/score7.json');wait(p,'vp1s7',name,kind);j=load(p);assert len(j['files'])==129 and all(sha(P('private/OLD/score7')/(k+'.json'))==h for k,h in j['files'].items());return dict(state='DONE',seal=sha(p))
 real=name=='REAL';p=P('out/received_'+kind+'.json') if real else P('private')/name/'experiment/out'/(kind+'.json');wait(p,'vp1rcollect' if real else 'vp1'+name,name,kind)
 store(tag,dict(state='VERIFYING',seal=sha(p)));dest=post/tag;receipt=dest/'receipt.json';script=post/('paired_rank.py' if kind=='rank' else 'paired.py')
 with open('logs/post_'+tag,'x') as f:
  if not receipt.exists():sp.run([sys.executable,'-u',str(script),name,kind],check=True,stdout=f,stderr=sp.STDOUT)
  rec=load(receipt);assert rec['code']==sha(script) and all(sha(dest/n)==h for n,h in rec['files'].items());result=dict(state='DONE',receipt=sha(receipt),seal=sha(p))
  if not real:
   root=P('private')/name/'experiment';assert load(root/'score_input.json')['seal']==sha(root/'out/pred_seal.json') and load(root/'score_input.json')['time']>=load(root/'out/pred_seal.json')['time'];result['pred']=sha(root/'out/pred_seal.json')
   if kind=='alarm':
    if not (dest/'safety.json').exists():sp.run([sys.executable,'-u','post/safety2.py',name],check=True,stdout=f,stderr=sp.STDOUT)
    r=load(dest/'safety.json');assert r['code']==sha('post/safety2.py');result['safety']=r['necessary'];result['audit']=sha(dest/'safety.json')
 return result

def prepare(results):
 freeze=load('out/freeze.json');assert all(sha(P('code')/k)==h for k,h in freeze['artifacts_to_fill_before_freeze']['code_hashes'].items());pack=post/'pack_review';pack.mkdir();checks=load('out/handoff_checks.json');assert checks['count']==870 and checks['hash']==sha('private/handoff/index.json');files={}
 for name,r in results.items():
  if r['state']!='DONE':continue
  for f in (post/name).glob('*.csv'):files[name+'/'+f.name]=sha(f)
 for name in ['real_pred_seal','freeze','handoff_checks','checks','DEV_input','CHECK_input','SHIFT_input','probe_pred']:files['out/'+name+'.json']=sha('out/'+name+'.json')
 fails=[k for k,v in results.items() if v['state']!='DONE'];unsafe=[k for k,v in results.items() if k in ('CHECK_alarm','SHIFT_alarm') and v.get('safety')=='STOP_UNSAFE'];gate='STOP_UNSAFE' if unsafe else 'INSUFFICIENT' if fails else 'REVIEW_REQUIRED'
 with (pack/'review_receipt.json').open('x') as f:json.dump(dict(state=gate,blocked=fails,unsafe=unsafe,files=files,jobs=results,join='NOT_RUN',published=False,baseline='M2-P0'),f,sort_keys=True)
 store('PACK',dict(state='REVIEW_REQUIRED',seal=sha(pack/'review_receipt.json'),gate=gate));print('STAGED',gate)
if __name__=='__main__':
 tasks=[(n,k) for n in ['REAL','DEV','CHECK','SHIFT'] for k in ['alarm','rank']]+[('V7','probe')];results={};store('PACK',dict(state='WAITING',tasks=len(tasks),code=sha(__file__)))
 with ThreadPoolExecutor(len(tasks)) as pool:
  futures={pool.submit(execute,*t):'_'.join(t) for t in tasks}
  for fut in as_completed(futures):
   name=futures[fut]
   try:v=fut.result()
   except Exception as exc:traceback.print_exc();v=dict(state='BLOCKED',cause=type(exc).__name__)
   store(name,v);results[name]=v;print(name,v['state'])
 try:prepare(results)
 except Exception as exc:store('PACK',dict(state='BLOCKED',cause=type(exc).__name__));raise
