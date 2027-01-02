import torch,numpy as np,sys,os,time,hashlib,json,subprocess as sp,open_clip,eng,af350
from pathlib import Path as P
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import torch.nn.functional as F
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha('signals/jobs.json')=='5c1207726d9a3f67d224ce017b1bbd25ee8196d238104d65fb4b39bc0517a870'
assert sha('code/frame.npy')=='276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9'
assert sha('../clip.safetensors')=='f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840'
torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.83)
net=open_clip.create_model('ViT-B-16-plus-240',pretrained='../clip.safetensors',device='cuda',precision='fp32').eval();net.visual.output_tokens=True;eng._M=SimpleNamespace(model=net)
print(torch.__version__,torch.cuda.get_device_name(),open_clip.__version__)
@torch.no_grad()
def calc(k,w,z):
 st=eng.starts_of(len(z),w,120 if w==480 else 60,tail=True);n=len(st);r=eng.ref_ids(n,1500);tok=torch.empty((n,225,896),dtype=torch.float16);af350.encode(z,st,w,tok,bs=64);mu,W=af350.fit(tok)
 wb=lambda t:F.normalize(((t.cuda().float()-mu)@W),dim=-1).half();bank=torch.cat([wb(tok[r[i:i+128]]) for i in range(0,len(r),128)]);old=np.empty((n,225),np.float16)
 for i in range(0,n,16):
  sl=slice(i,i+16);bad=torch.as_tensor(np.abs(st[sl,None]-st[r][None,:])<w,device='cuda');old[sl]=af350.x30(af350.nearest(wb(tok[sl]),bank),bad,(1,3,10))[0].half().cpu().numpy()
 assert np.isfinite(old).all();return {f's{w}':st,f'x{w}':old}
def push(p):
 receipt=p.with_suffix('.sha');receipt.write_text(sha(p));
 for f in (p,receipt):
  for i in range(4):
   try:sp.run(['scp','-q','-oBatchMode=yes','-oConnectTimeout=10',str(f),sys.argv[1]+':vec870/private/remote/'],timeout=90,check=True);break
   except Exception:time.sleep(3)
  else:print('TRANSFER FAILED',p.name);return
 print('SENT',p.stem)
jobs=json.loads(P('signals/jobs.json').read_bytes());cases=['u0039','u0051'];q=cases+sorted(set(jobs)-set(cases),key=lambda k:(jobs[k]['T'],k));pool=ThreadPoolExecutor(2);fs=[]
for k in q:
 p=P('maps')/(k+'.npz');t=time.monotonic()
 if not p.exists():
  f=P('signals')/(k+'.npy');assert sha(f)==jobs[k]['sha'];x=np.load(f);d=calc(k,240,x)
  if len(x)>=2640:d.update(calc(k,480,x))
  tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**d);os.replace(tmp,p);print('OK',k,len(x),round(time.monotonic()-t,2))
 fs.append(pool.submit(push,p))
for f in fs:f.result()
print('DONE')
