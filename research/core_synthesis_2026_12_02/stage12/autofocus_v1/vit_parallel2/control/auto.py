from common import *
import subprocess as sp,traceback,csv,platform,concurrent.futures as cf
hosts=sys.argv[1:];assert len(hosts)==2
run=P('control');pin=load(run/'pin.json');stages=['REAL','CHECK2','SHIFT2']
def check():
 for p,v in pin['files'].items():assert sha(p)==v,p
 assert {p.name:sha(p) for p in P('code').glob('*.py')}==load(O/'DEV2_pred.json')['code']==load(O/'OLD_pred.json')['code']
 for s,n in [('OLD',129),('DEV2',320)]:
  a=load(O/(s+'_opened.json'));b=load(O/(s+'_pred.json'));assert a['seal']==sha(O/(s+'_pred.json')) and a['opened']>=b['time'] and len(a['truth'])==n
 assert load(O/'W0.json')['status']=='REPLAY_PASS' and load(O/'preflight.json')['status']=='PASS'
 hist=load(O/'OLD_maps.json')['files'];assert sum(v['slots'] for v in hist.values())==1772 and sum(v['shift_disagree'] for v in hist.values())==0
 print('PINNED',pin['commit'],stamp())
def call(label,*args):
 print('START',label,stamp());log=P('logs')/('auto_'+label)
 with log.open('ab') as f:sp.run(['bash','code/run.sh',*args],stdout=f,stderr=sp.STDOUT,check=True,timeout=8*86400)
 print('FINISH',label,stamp())
def freeze():
 check();cal=wait(O/'calibration.json');check();assert cal['n']==64 and cal['lock']==sha(O/'cal_lock.json') and cal['cache']==sha(O/'CAL2_maps.json');rows=load(B/'cal_samples.json');assert len(rows)==64 and sorted(t[2] for t in rows)[61]==cal['Q'];cal['q60_tie']=sorted((t[4],hashlib.sha256(t[5].encode()).hexdigest()) for t in rows)[61];dump(O/'qrule.json',cal)
 gpu=load(B/'gpu3/OLD.json');env=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,torch=gpu['torch'],clip=gpu['clip'],precision='FP16 autocast; frozen',upstream='2d7471eb05d94061bdb5ffbbc38741201124e9e9');dump(O/'env.json',env)
 with (O/'arm_registry.csv').open('x') as stream:
  writer=csv.writer(stream);writer.writerow(['job','role','arm']);
  for row in csv.DictReader(open('plan/jobs.csv')):
   writer.writerow([row['job'],'candidate',row['candidate']]);writer.writerows([row['job'],'control',a] for a in row['controls'].split('|'))
  k=next(iter(load(O/'DEV2_pred.json')['files']));p=B/'DEV2/pred'/k;r=load(p/'seal.json');assert sha(p/'views.pkl.gz')==r['files']['views.pkl.gz'];v=pickle.loads(gzip.decompress((p/'views.pkl.gz').read_bytes()));writer.writerows(['W1-W3','local',a] for a in v['detail']['Bi','0.1','K']);writer.writerows(['W2-W5R','curve',a] for a in readz(p/'scores.npz'));writer.writerows(['W4','shadow',a] for a in v['cuts']['Bi']['DONLY'][0]);writer.writerows(['W6','cell',a] for a in v['external']['ALL']['selected'])
 j=load('plan/freeze.template.json');j.update(status='FROZEN',limits=dict(bases=176,real=870,workers_per_host=24,timeout_days=7,views='one pass per scale, real W60 only'),exposure='REAL EXPOSED; OLD bridge; no auto promotion',exceptions=['N0 only if original sealed before prediction; no substitute','Hardware differences exploratory; fixed indices digests, not full patch arrays','VLM and JOIN NOT_RUN']);u=j['required_before_freeze'];u.update(run_id='vp2-'+pin['commit'][:12],utc=stamp(),code_commit=pin['commit'],code_hashes=signature(),plan_hashes={p.name:sha(p) for p in P('plan').iterdir()},commands=['gpu3 OLD DEV2 CAL2 REST OVER NEW EXTRA TUNE CHECK2 SHIFT2','maps3','cal','predict STAGE','open_batch STAGE','dispatch STAGE send/rank/event'],environment_sha256=sha(O/'env.json'),model_hashes=['f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840','8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba'],renderer_sha256='e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee',input_roster_sha256={p.name:sha(p) for p in O.glob('*_input.json')},generator_sha256=sha('code/syn.py'),calibration_receipt_or_exclusion=sha(O/'qrule.json'),arm_registry_sha256=sha(O/'arm_registry.csv'),job_dependencies_and_exclusions=list(csv.DictReader(open('plan/jobs.csv'))),prior_hash_registry_sha256=load(O/'CAL2_input.json')['history']['hash']);assert all(u.values());dump(O/'freeze.json',j);print('FROZEN',stamp())
def work(s):
 try:
  for op,suffix in [('predict','pred'),('open_batch','opened')]:
   if not (O/(s+'_'+suffix+'.json')).exists():call(s+op,op,s)
  if not (O/(s+'_send.json')).exists():call(s+'send','../post/dispatch',s,'send',*hosts)
  with cf.ThreadPoolExecutor(2) as pool:
   fs=[pool.submit(call,s+m,'../post/dispatch',s,m,*hosts) for m in ['rank','event'] if not (O/(s+'_'+m+'.json')).exists()]
   for f in fs:f.result()
  return 'COLLECTED'
 except Exception:traceback.print_exc();return 'FAILED'
check()
if sys.argv[0] and os.environ.get('DRY'):sys.exit()
try:
 if not (O/'freeze.json').exists():freeze()
 for s in stages[1:]:
  if not (O/(s+'_input.json')).exists():call(s+'generate','syn',s)
 with cf.ThreadPoolExecutor(3) as pool:status=dict(zip(stages,pool.map(work,stages)))
 dump(O/'review_pending.json',dict(stages=status,time=stamp(),status='VERIFY_RECEIPTS'));print('TERMINAL',status)
except Exception:traceback.print_exc();print('AUTO_STOPPED',stamp());raise
