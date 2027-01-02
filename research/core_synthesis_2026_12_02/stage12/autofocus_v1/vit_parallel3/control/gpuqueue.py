"""Single GPU queue. Do not reserve GPU memory until a sealed input exists."""
import sys,time,subprocess as sp,os,hashlib,json,pathlib
P=pathlib.Path
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
host,expected=sys.argv[1:];work=P('code/confirmgpu.py');source=host+':vit_parallel3/';cap=8*3600;spent=0
for stage in ('CHECK3','SHIFT3','STRESS3'):
 print('WAIT',stage,time.time(),flush=True);tmp=P('data')/('queue_'+stage+'.json')
 for _ in range(4320):
  try:
   q=sp.run(['scp','-q','-oBatchMode=yes','-oConnectTimeout=10',source+'out/'+stage+'_input.json',str(tmp)],timeout=45,capture_output=True)
   if not q.returncode and json.loads(tmp.read_bytes())['stage']==stage:break
  except (sp.TimeoutExpired,ValueError):pass
  time.sleep(15)
 else:print('BLOCKED',stage);continue
 t=time.monotonic()
 try:
  assert hashlib.sha256(work.read_bytes()).hexdigest()==expected and spent<cap
  sp.run([sys.executable,'-I','-u',str(work),host,stage],check=True,timeout=cap-spent)
 except Exception as exc:
  fail=P('out3')/(stage+'.failed.json')
  if not fail.exists():
   fail.write_text(json.dumps(dict(status='FAILED',cause=type(exc).__name__)));sp.run(['scp','-q',str(fail),source+'private/gpu3/'+fail.name],timeout=60)
  print('FAIL',stage,repr(exc))
 spent+=time.monotonic()-t;print('END',stage,spent,flush=True)
