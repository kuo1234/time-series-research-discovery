"""Detached coordinator. A split can be opened only after its complete seal."""
from common import *
import subprocess as sp,concurrent.futures as cf,traceback
hosts=sys.argv[1:];assert len(hosts)==2
scopes=['DEV3','REAL','CHECK3','SHIFT3','STRESS3'];pin=load('control/pin.json');assert all(sha(f)==h for f,h in pin['paths'].items())
def run(tag,script,*args,n=1):
 log=P('logs')/tag;status=O/('task_'+tag+'.json')
 if status.exists():assert load(status)['status']=='DONE',tag;return
 start=stamp();print('START',tag,start,flush=True);rc=-1
 try:
  with log.open('xb') as f:
   rc=sp.call(['python3','-I','post/budget.py',str(n),'8','bash','code/run.sh',script,*args],stdout=f,stderr=sp.STDOUT)
 finally:dump(status,dict(status='DONE' if rc==0 else 'FAILED',rc=rc,start=start,end=stamp(),log=sha(log) if log.exists() else None))
 assert rc==0,tag;print('DONE',tag,stamp(),flush=True)
def runpred(s):
 if s=='DEV3':
  for i in range(720):
   if (O/'DEV3_pred.json').exists():break
   if sp.call(['tmux','has-session','-t','=vp3devpred'],stderr=sp.DEVNULL):assert (O/'DEV3_pred.json').exists(),'DEV3 failed';break
   time.sleep(10)
  assert (O/'DEV3_pred.json').exists()
 else:run(s+'predict','predict',s,n=3 if s=='REAL' else 4)
 assert len(load(O/(s+'_pred.json'))['files'])==load(O/(s+'_input.json'))['files'];run(s+'open','open_batch',s)
def submit(s):
 run(s+'send','../post/dispatch',s,'send',*hosts)
 with cf.ThreadPoolExecutor(2) as pool:
  # Waiting on remote tmux does not consume a compute slot.
  def dispatch(kind):
   tag=s+kind;log=P('logs')/tag;a=stamp();print('DISPATCH',tag,a)
   with log.open('xb') as f:rc=sp.call(['bash','code/run.sh','../post/dispatch',s,kind,*hosts],stdout=f,stderr=sp.STDOUT)
   dump(O/('task_'+tag+'.json'),dict(status='DONE' if rc==0 else 'FAILED',rc=rc,start=a,end=stamp(),log=sha(log)));assert rc==0,tag
  list(pool.map(dispatch,['rank','event']))
 run(s+'audit','../post/collect',s)
def synthetic():
 for s in scopes[2:]:
  try:
   if s=='STRESS3':run('gen'+s,'stress')
   else:run('gen'+s,'syn',s)
  except Exception:traceback.print_exc()
def process(s):
 try:
  if s not in scopes[:2]:
   if not (O/(s+'_input.json')).exists():raise RuntimeError('no synthetic receipt')
   run(s+'maps','confirmmaps',s)
  if s!='DEV3':runpred(s)
  submit(s);return 'DONE'
 except Exception:
  traceback.print_exc();print('FAILED',s,stamp(),flush=True);return 'FAILED'
try:
 runpred('DEV3');run('freeze','../control/freeze',*hosts)
 with cf.ThreadPoolExecutor(5) as pool:
  tasks={s:pool.submit(process,s) for s in scopes[:2]};synthetic()
  for s in scopes[2:]:tasks[s]=pool.submit(process,s)
  state={s:f.result() for s,f in tasks.items()}
 dump(O/'batch_terminal.json',dict(splits=state,time=stamp(),status='DONE' if set(state.values())=={'DONE'} else 'FAILED',next='paired statistics and independent review archive'));print('TERMINAL',state)
except Exception as exc:
 traceback.print_exc();dump(O/'blocked.json',dict(status='BLOCKED',cause=type(exc).__name__,time=stamp()));raise
