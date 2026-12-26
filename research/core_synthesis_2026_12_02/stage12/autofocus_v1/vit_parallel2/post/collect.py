from common import *
import traceback,subprocess as sp
from collections import Counter

def validate(s,m):
 j=load(O/(s+'_'+m+'.json'));seen=set();errors={};stats=Counter();samples=[]
 for i,h in enumerate(j['shards']):
  p=B/s/'jobs'/str(i)/m;assert sha(p/'receipt.json')==h;r=load(p/'receipt.json');errors.update(r['errors']);assert not seen.intersection(r['files']);seen.update(r['files'])
  for k,v in r['files'].items():
   f=p/k/'result.json.gz';assert sha(f)==v;x=json.loads(gzip.decompress(f.read_bytes()))['tables']
   if m=='event':
    a,b=[next(u for u in x['local'] if u[:4]==['Bi','0.1','K','DONLY_'+n]) for n in ('RAW','LOCK2')];assert a[4:6]==b[4:6];samples.append([k,x['short'],a[6],b[6],len(b[-3]),len(b[-2])]);stats['slots']+=a[4];stats['sent']+=x['handoff']['sent']
   else:stats.update(u['status'] for u in x['files'])
 assert seen.union(errors)==set(load(O/(s+'_pred.json'))['files']);dump(O/(s+'_'+m+'_audit.json'),dict(time=stamp(),n=len(seen),failures=errors,status='FAILED' if errors else 'COLLECTED',counts=stats));print(s,m,len(seen),len(errors),stamp())
 if samples:dump(B/s/'paired_primary.json',samples)

def live(tag):return sp.run(['tmux','has-session','-t','='+tag],capture_output=True).returncode==0
pending={(s,m) for s in ['OLD','DEV2','REAL','CHECK2','SHIFT2'] for m in ['event','rank'] if (s,m)!=('OLD','rank')};failed=[]
while pending:
 for s,m in sorted(pending.copy()):
  if not (O/(s+'_'+m+'.json')).exists():continue
  try:
   if not (O/(s+'_'+m+'_audit.json')).exists():validate(s,m)
  except Exception:traceback.print_exc();failed.append([s,m])
  pending.remove((s,m))
 if not live('vp2auto') and not (O/'review_pending.json').exists():print('AUTO_STOPPED',stamp());break
 if not live('vp2maps3') and not (O/'SHIFT2_maps.json').exists():print('CACHE_STOPPED',stamp());break
 if not live('vp2cal3') and not (O/'calibration.json').exists():print('CAL_STOPPED',stamp());break
 if pending:time.sleep(45)
dump(O/'audit_terminal.json',dict(time=stamp(),pending=sorted(pending),failed=failed,release='REVIEW_REQUIRED'));print('REVIEW_REQUIRED',stamp())
