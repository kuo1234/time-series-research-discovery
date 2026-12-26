"""Offline, standard-library-only checks on public aggregate evidence. No private inputs."""
import hashlib,json,math
from pathlib import Path
root=Path(__file__).resolve().parent
def check(ok):
 if not ok: raise ValueError('READOUT01 verification failed')
def sha(f):return hashlib.sha256((root/f).read_bytes()).hexdigest()
def load(f,h):
 check(sha(f)==h);return json.loads((root/f).read_bytes())
freeze=load('freeze.json','ceaca84be81a8dfed968f276520f3b892269aa22efaa7b9593803c7b79a87bbf')
for f,h in freeze['code'].items():
 if f!='run.sh':check(sha(f)==h)
r=load('summary.json','a40bcc09de417d2288d0566a9cc69cd89912c80437c2e8dd357eb3edfafbb126')
n=load('native_ok.json','c8e68465864b4292c6511ffa5a2447e8aceb4aa47f2aad284dc11484c9ae9180')
a=load('audit.json','d00a4e993b90fda8a12482094293d4b4b0ee60fa360e4e5f1aacf86dd9ece168')
check(r['pin']==sha('freeze.json') and r['seal']==n['seal'] and n['script']==sha('native.py') and a['verifier']==sha('audit.py'))
check(freeze['time']<=r['time']<=n['started']<=n['end'] and n['count']==a['native_checks']==700 and n['max_error']==a['native_max_error']<=1e-9 and r['replay_error']<=1e-9)
check((a['pictures_per_configuration'],a['draws'],a['seed'])==(754509,10000,0))
for panel,num,g in [('U350',350,23),('U279',279,21)]:
 z=r[panel];u=a['panels'][panel];check((u['files'],u['sources'],u['contrasts'])==(num,g,7) and u['max_error_pp']<1e-10)
 check(all(len(v)==2 and all(0<=t<=1 for t in v) for v in z['means'].values()))
 t,b,c,d,e=[z['means'][k][0] for k in ('T_raw','T_keep','T_clip','M_keep','M_clip')]
 diff=dict(original=e-t,both_keep=d-b,both_clip=e-c,M_clip_effect=e-d,T_clip_effect=c-b,interaction=(e-c)-(d-b),affine_check=b-t)
 check(z['pp'].keys()==diff.keys() and t==b and z['max_affine']==0)
 for name,val in diff.items():
  est,lo,hi,loo=z['pp'][name];check(abs(val*100-est)<1e-10 and lo<=hi and all(map(math.isfinite,[est,lo,hi,loo])))
 row=f"|{panel}|{num}|{g}|{z['pp']['both_keep'][3]:+.3f}|{z['pp']['both_clip'][3]:+.3f}|"
 check((root/'README.md').read_text(encoding='utf-8').splitlines().count(row)==1)
 print(panel,'both CLIP / both KEEP (pp):',z['pp']['both_clip'][0],z['pp']['both_keep'][0])
print('PASS: public hashes, receipts and 14 contrast estimates. No event-level or private bootstrap replay.')
