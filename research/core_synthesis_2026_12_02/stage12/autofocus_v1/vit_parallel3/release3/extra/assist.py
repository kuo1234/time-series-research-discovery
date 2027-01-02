import sys,os,hashlib,json,gzip,time,subprocess as sp
from pathlib import Path as P
spec=json.loads(P('list.json').read_bytes());s=spec['stage'];count=int(sys.argv[1]);sys.argv=[sys.argv[0],s,spec['pin'],str(count)]
import native as n
assert n.sig=='2f2a9ede714bc95ebf7f5004cf43dc91efbca49801af822df2940358616c9c47'
assert n.sha('parity.npz')=='eb114944ccc29f4f29ec07910a34df6b4956317252455c39469533122c4c4724'
z=n.readz('parity.npz');errors=[]
for name,prior in json.loads(str(z['prior'])).items():
 assert n.digest(z[name])==prior['hash'];row=n.evaluate(z[name],z['y'].astype(int),int(z['w']),False);errors.extend(abs(row[h]-prior[h]) for h in row if h not in ['seconds','status'])
assert max(errors)==0;print('PARITY',len(errors),max(errors),s,count,n.stamp())
folder=n.root/'rank';folder.mkdir(exist_ok=True);dest=P('export');dest.mkdir(exist_ok=True)
def one(k):
 d=folder/k;d.mkdir(exist_ok=True);q=d/'result.json.gz'
 if not q.exists():n.small(k)
 v=json.loads(gzip.decompress(q.read_bytes()));assert v['code']==n.sig and all(r['status'] in ['OK','NO_CLASS','DIAGNOSTIC_ONLY'] and r.get('check',0)<=1e-9 for r in v['tables']['files']);name=s+'_'+k+'_'+n.sha(q)+'.gz';dst=dest/name
 if not dst.exists():os.link(q,dst)
 return name
if count==1:
 stage=P(os.environ['STAGING'])
 for i,k in enumerate(spec['keys']):
  name=one(k);p=stage/name;p.write_bytes((dest/name).read_bytes())
  for trial in range(4):
   if sp.call(['scp.exe','-q','-oBatchMode=yes','-oConnectTimeout=10',name,os.environ['COORD']+':vit_parallel3/extra/in/'],cwd=stage)==0:break
   time.sleep(8)
  else:raise IOError('return')
  print('SENT',i+1,k,n.stamp())
else:
 with n.get_context('fork').Pool(count,maxtasksperchild=8) as pool:
  for i,name in enumerate(pool.imap_unordered(one,spec['keys']),1):print('READY',s,i,name[:11],n.stamp())
print('FINISHED',s,n.stamp())
