NP=225
from pathlib import Path
import numpy as np,torch,hashlib,json,os,time,sys
import readout as rd
P=Path('private');P0=P/'raw';D=P/'fine'
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ah(x,t):return hashlib.sha256(np.asarray(x,t).tobytes()).hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def curve(g,st,T):return rd.stitch(rd.columns(g,60),st,T,60)
def x30(d, bad, ks=None):
    """mean of the nearest 30 % of admissible references; NaN when there is none.  ks: also return the k-th nearest (the farthest admissible one if fewer than k)"""
    cnt = (~bad).sum(1); K = min(d.shape[-1], max([1, int(np.ceil(.3 * int(cnt.max())))] + list(ks or []))); v = d.masked_fill(bad[:, None], float("inf")).topk(K, dim=-1, largest=False).values
    if ks: kth = {k: v.gather(-1, cnt.clamp(min=1, max=min(k, K))[:, None, None].expand(-1, NP, 1) - 1).squeeze(-1).masked_fill((cnt == 0)[:, None], float("nan")) for k in ks}
    k = torch.ceil(cnt.float() * .3).long().clamp(min=1); g = torch.arange(K, device=d.device)[None, None] < k[:, None, None]
    m = torch.where(g, v, torch.zeros_like(v)).sum(-1) / k[:, None]; m = m.masked_fill((cnt == 0)[:, None], float("nan")); return (m, kth) if ks else m

def cols(q):return np.sort(np.asarray(q,float).reshape(-1,15,15),axis=1)[:,-4:].mean(1)
def robust(c):
 center=np.median(c,axis=0);scale=np.maximum(1.4826*np.median(abs(c-center),axis=0),.001);return (c-center)/scale

def random_masks(m,k):
 n=len(m);cnt=m.sum(1);rng=np.random.default_rng([20261228,int(k[1:])])
 for j in range(1,9):
  rot=m[np.arange(n)[:,None],(np.arange(15)-rng.integers(15,size=(n,1)))%15];perm=m.copy()
  for c in np.unique(cnt):
   ix=np.flatnonzero(cnt==c);perm[ix]=m[rng.permutation(ix)]
  assert np.array_equal(perm.sum(0),m.sum(0)) and np.array_equal(perm.sum(1),cnt) and np.array_equal(rot.sum(1),cnt)
  yield 'ROT'+str(j),rot
  yield 'PERM'+str(j),perm
@torch.no_grad()
def run(k):
 start=time.time();src=P0/(k+'.npz');info=load(src.with_suffix('.json'));assert info['sha']==sha(src) and info['key']==k
 with np.load(src,allow_pickle=False) as z:q,ref,old,st,r=[z[s] for s in ['q','ref','old','st','r']]
 n=len(st);m=len(r);T=int(st[-1])+60;assert q.shape==(n,225,896) and ref.shape==(m,225,896) and m==min(n,1500)
 device='cuda';ref=torch.as_tensor(ref,device=device);bad=np.abs(st[:,None]-st[r][None,:])<60;fixed=np.argsort(np.argsort(-cols(old),axis=1,kind='stable'),axis=1)<5
 rng=np.random.default_rng([20261227,int(k[1:])]);parts=np.zeros((8,n,m),bool)
 for j in range(4):
  for i in range(n):
   ids=rng.permutation(np.flatnonzero(~bad[i]));size=len(ids)//2;assert size>0;parts[2*j,i,ids[:size]]=1;parts[2*j+1,i,ids[size:2*size]]=1
 assert not (parts&bad).any() and not (parts[::2]&parts[1::2]).any() and np.all(parts.sum(2)==((~bad).sum(1)//2))
 step=16;fixed_gpu=torch.as_tensor(fixed[r],device=device);out=np.empty((10,n,225),dtype=np.float16)
 # Cache only the per-reference maximum; after splitting, revisit affected references only.
 def dots(x,b):return (x.reshape(-1,896)@b.reshape(-1,896).T).reshape(len(x),225,len(b),15,15).amax(3)
 def score(v,invalid):return x30(.5*(1-v.float()),invalid,(1,3,10))[0].half()
 keep_all=n*m<=4000000;cache=torch.empty((n,225,m,15) if keep_all else (n,225,m),dtype=torch.float16,device='cpu')
 for i in range(0,n,step):
  sl=slice(i,i+step);x=torch.as_tensor(q[sl],device=device);v=torch.cat([dots(x,b) for b in ref.split(375)],2);best=v.amax(-1);cache[sl].copy_(v if keep_all else best);invalid=torch.as_tensor(bad[sl],device=device)
  high=v.masked_fill(fixed_gpu[None,None],-torch.inf).amax(-1);masks=torch.as_tensor(~parts[:,sl],device=device)
  out[:,sl]=torch.stack([score(best,invalid),score(high,invalid)]+[score(best,b) for b in masks]).cpu().numpy()
 delta=abs(out[0].astype(float)-old);assert not delta.any(),(k,delta.max(),np.count_nonzero(delta));halves=np.stack([cols(s) for s in out[2:]]);stable=np.sort(np.stack([robust(c) for c in halves]),0)[1];block=(stable>=3)&(np.argsort(np.argsort(-stable,axis=1,kind='stable'),axis=1)<5)
 masks=[('ADAPT',block),*random_masks(block,k)];unique={};index=[]
 for _,mask in masks:index.append(unique.setdefault(mask[r].tobytes(),len(unique)))
 mm=np.stack([np.frombuffer(b,dtype=bool).reshape(m,15) for b in unique]);active=np.flatnonzero(mm.any((0,2)));res=np.empty((len(mm),n,225),np.float16)
 if len(active)==0:res[:]=old
 else:
  ix=torch.tensor(active,device=device);masked=torch.as_tensor(mm[:,active],device=device);subset=ref[ix]
  for i in range(0,n,step):
   sl=slice(i,i+step);invalid=torch.as_tensor(bad[sl],device=device)
   if keep_all:
    orig=cache[sl].to(device);v=orig[:,:,ix];best=orig.amax(-1)
   else:
    x=torch.as_tensor(q[sl],device=device);v=torch.cat([dots(x,b) for b in ref.split(375)],2)[:,:,ix];best=cache[sl].to(device);assert torch.equal(v.amax(-1),best[:,:,ix]),(k,'subsample gemm')
   base=best.clone();output=[]
   for mask in masked:
    base[:,:,ix]=v.masked_fill(mask[None,None],-torch.inf).amax(-1);output.append(score(base,invalid))
   res[:,sl]=torch.stack(output).cpu().numpy()
 assert (res>=old).all();payload=dict(halves=halves,high=curve(out[1],st,T),block=block,fixed=fixed);control={}
 for (tag,mask),j in zip(masks,index):payload[tag]=curve(res[j],st,T);control[tag]=[ah(mask,'i1'),ah(res[j],'<f2')]
 dst=D/(k+'.fine.npz');tmp=D/(k+'.tmp.npz');np.savez_compressed(tmp,**payload);os.replace(tmp,dst)
 row=dict(key=k,n=n,refs=m,active=len(active),blocked=int(block.sum()),unique=len(mm),seconds=round(time.time()-start,3),device=torch.cuda.get_device_name(),torch=str(torch.__version__),source=info['sha'],code=sha(__file__),base=ah(out[0],'<f2'),high=ah(out[1],'<f2'),control=control,private_sha=sha(dst));tmp=D/(k+'.tmp.json');tmp.write_text(json.dumps(row,sort_keys=True));os.replace(tmp,D/(k+'.json'));print(k,n,m,len(active),len(mm),row['seconds'],flush=True)
if __name__=='__main__':
 torch.set_num_threads(1)
 for k in sys.argv[1:]:run(k)
