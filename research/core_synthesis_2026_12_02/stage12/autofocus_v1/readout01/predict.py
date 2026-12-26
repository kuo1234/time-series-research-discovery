from lib import *
import readout as rd
assert sha(rd.__file__)=='b2959176cd50832ff7153d7dbf33327de34917e44aa0fa2a2c2fd30e4da72938'
assert sha('jobs.json')==load('prepared.json')['jobs'] and len(jobs)==350

def one(k):
 scales=[];cnt=0;out={};start=time.time()
 for tag in ['480','240','60','tta']:
  if tag not in jobs[k]:continue
  T,w,st,g=data(tag,k);c=rd.stitch(rd.columns(g,w),st,T,w);assert c.shape==(T,) and np.isfinite(c).all()
  if tag=='tta':t=c;assert len(st)==cnt
  else:scales.append(c);cnt+=len(st);out['W'+tag]=c.astype('f')
 def keep(x):
  z=x-np.median(x);return z/(z.max()+1e-12)
 weights=rd.weight([rd.focus(c) for c in scales]);assert np.isfinite(weights).all()
 out.update(weights=weights,T_raw=t,T_keep=keep(t),T_clip=rd.mx(t),M_keep=sum(a*keep(c) for a,c in zip(weights,scales)),M_clip=rd.fuse(scales));assert all(np.isfinite(x).all() for x in out.values())
 p=P('pred')/(k+'.npz');assert not p.exists();np.savez(p,**out);return k,dict(sha=sha(p),count=cnt,seconds=time.time()-start)
with get_context('fork').Pool(3) as pool:rows=dict(pool.imap_unordered(one,sorted(jobs)))
assert rows.keys()==jobs.keys() and sum(v['count'] for v in rows.values())==754509
write('sealed.json',dict(pin=sys.argv[1],input=sha('prepared.json'),records=rows,time=time.time()));print('SEALED',len(rows),sha('sealed.json'))
