from core import *
import torch,eng,af350
import torch.nn.functional as F
assert sha(eng.__file__)=='e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee' and sha(af350.__file__)==sha(M/'code/af350.py') and sha(M/'code/frame.npy')=='276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9'
assert sha(eng.SRC/'models/clip_vision.py')=='4bdedd3cc63b21b0c2f8735e7f46e8170a43a3fa9b2e3a23be11d890ea21313f'
modelsha='f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840';assert sha(next((Path.home()/'.cache/huggingface/hub').glob('*/blobs/'+modelsha)))==modelsha
# Pin the same upstream package before unrelated modules named models can shadow it.
import types,sys
assert 'models' not in sys.modules
namespace=types.ModuleType('models');namespace.__path__=[str(eng.SRC/'models')];sys.modules['models']=namespace
import models.clip_vision as vision
assert Path(vision.__file__).resolve()==(eng.SRC/'models/clip_vision.py').resolve()
@torch.no_grad()
def compute(k,w):
 p=P/'signals'/(k+'.npy');assert sha(p)==load(P/'signals/jobs.json')[k]['sha'];z=np.load(p);st=eng.starts_of(len(z),w,120 if w==480 else 60,tail=True);n=len(st);r=eng.ref_ids(n,1500)
 tok=torch.empty((n,225,896),dtype=torch.float16);af350.encode(z,st,w,tok);mu,W=af350.fit(tok)
 wb=lambda t:F.normalize(((t.cuda().float()-mu)@W),dim=-1).half()
 bank=torch.cat([wb(tok[r[i:i+128]]) for i in range(0,len(r),128)])
 q=np.empty((n,225,896),dtype='<f2') if w==60 else None;old=np.empty((n,225),np.float16)
 for i in range(0,n,16):
  sl=slice(i,i+16);x=wb(tok[sl]);bad=torch.as_tensor(np.abs(st[sl,None]-st[r][None,:])<w,device='cuda');old[sl]=af350.x30(af350.nearest(x,bank),bad,(1,3,10))[0].half().cpu().numpy()
  if w==60:q[sl]=x.cpu().numpy()
 assert np.isfinite(old).all()
 return dict(st=st,old=old,q=q,ref=bank.cpu().numpy(),r=r) if w==60 else dict(st=st,x30=old)
if __name__=='__main__':
 sig=lock('encoder',['gpu.py']);r=roster();print('START GPU',stamp());torch.set_num_threads(1)
 for k in ['u0039','u0051']+list(r[r.scope!='old'].sort_values('T',kind='stable').index):
  dst=P/'raw'/(k+'.npz');flag=dst.with_suffix('.json')
  if flag.exists():assert load(flag)['sha']==sha(dst) and load(flag)['seal']==sig;continue
  o=compute(k,60)
  if k in ['u0039','u0051']:
   with np.load(M/'maps/60'/(r.at[k,'file']+'.npz')) as f:assert np.array_equal(o['old'],f['x30'])
  atomic(dst,**o);save(flag,dict(key=k,base=ah(o['old'],'<f2'),n=len(o['st']),sha=sha(dst),seal=sig));print(k,len(o['st']),stamp());del o
 print('DONE GPU',stamp())
