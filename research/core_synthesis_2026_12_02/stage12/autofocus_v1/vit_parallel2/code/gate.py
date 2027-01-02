from common import *
import subprocess as sp
from collections import Counter
wait(O/'preflight.json');r=Counter();files={};n=0
for i,host in enumerate(sys.argv[1:]):
 def ssh(cmd):return sp.run(['ssh','-oBatchMode=yes',host,'cd vit_parallel2; '+cmd],capture_output=True)
 for _ in range(360):
  if not ssh('test -f out/ledger.json').returncode:break
  assert not ssh('tmux has-session -t =vp2ledger').returncode,'ledger stopped';time.sleep(10)
 else:raise TimeoutError(host)
 dest=B/f'ledger{i}';dest.mkdir();sp.run(['rsync','-az',host+':vit_parallel2/out/ledger.json',host+':vit_parallel2/private/ledger',str(dest)+'/'],check=True);j=load(dest/'ledger.json');assert j['code']==sha('code/w0.py');assert len(j['files'])==[434,436][i] and not set(files)&set(j['files']);files.update(j['files']);n+=j['count'];r.update(j['replay']);assert all(sha(dest/'ledger'/(k+'.json.gz'))==v for k,v in j['files'].items())
assert n==129 and (r['RAW'],r['LOCK'],r['DUAL'])==(233,264,285);assert len(files)==870
dump(O/'W0.json',dict(status='REPLAY_PASS',files=files,replay=r,time=stamp(),native='PENDING_NATIVE_RANK',baseline=sha(O/'preflight.json'),f1=sha(old/'f1_review1/paired_corrected.csv')));print('REPLAY_PASS',n,r)
