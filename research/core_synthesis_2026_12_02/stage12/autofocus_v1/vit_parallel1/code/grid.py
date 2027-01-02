def far(z,w,j):
 n=len(z);a=w*(j-1);size=3*w;gap=max(size,n//10)
 if a<0 or a+size>n:return None
 if n<size+2*gap:return []
 q=z[a:a+size].copy();m=np.ones(size);m[w:2*w]=0;q*=m
 cost=fftconvolve(z*z,m[::-1],'valid')-2*fftconvolve(z,q[::-1],'valid')+np.dot(q,q)
 cost=np.round(np.maximum(0,cost),9);at=np.arange(len(cost));dist=np.abs(at-a);ok=dist>=gap;out=[]
 for _ in range(2):
  if not ok.any():break
  ids=np.flatnonzero(ok & (cost==cost[ok].min()));i=int(ids[dist[ids].argmin()]);out.append(i);ok&=np.abs(at-i)>=gap
 return out

from pipeline import *
from scipy.signal import fftconvolve

def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def build(d,z,rows,limit=64):
 T=len(d);ps=[];cc={};slots=[];pairs=[];z=z-z.mean();widths=[w for w in (60,240,960) if T>=3*w+2*max(3*w,T//10)]
 def cell(w,j):
  key=f'{w}-{j}';l=j*w;r=min(T,l+w)
  if key not in cc:cc[key]=dict(cell_id=key,W=w,j=j,interval=[l,r],roles=[],parent_ids=[],anchor=int(l+d[l:r].argmax()),rank=None,ref_starts=[],policy='far',reason='')
  return cc[key]
 if T>=60:
  for i in np.argsort(-d[:T//60*60].reshape(-1,60).max(1),kind='stable')[:16]:cell(60,int(i))['roles'].append('top')
 for i,(source,a,b,p,seeds,old) in enumerate(rows):
  assert a<=p<b and p in seeds and seeds==sorted(set(seeds));w=next((w for w in widths if (b-1)//w-a//w<12),widths[-1] if widths else None);g=[];chosen=[];ids=[]
  if w:
   g=list(range(a//w,(b-1)//w+1));chosen=g[:]
   if len(g)>12:
    chosen=np.rint(np.linspace(g[0],g[-1],12)).astype(int).tolist();q=p//w
    if q not in chosen:chosen[min(range(1,11),key=lambda j:abs(chosen[j]-q))]=q
   assert chosen==sorted(set(chosen)) and len(chosen)<=12 and p//w in chosen
   for j in chosen:
    c=cell(w,j);role='edge' if j in (g[0],g[-1]) else 'interior';c['parent_ids'].append(i)
    if role not in c['roles']:c['roles'].append(role)
    ids.append(c['cell_id'])
  ps.append(dict(parent_id=i,root_id=source,interval=[a,b],peak=p,level=w,grid_all=g,selected=ids,coverage='keep' if not w else 'full' if chosen==g else 'partial',complete=False,reason='' if w else 'no_width'))
  bounds0=[a]+[(u+v)//2+1 for u,v in zip(seeds,seeds[1:])]+[b];prev=None
  for r,t in enumerate(seeds):
   idx=len(slots);cid=f'{w}-{t//w}' if w and t//w in chosen else None;lo=max(t-2,bounds0[r]);hi=min(t+3,bounds0[r+1]);assert lo<=t<hi
   slots.append(dict(slot_id=idx,parent_id=i,cell_id=cid,seed=t,allowed=[lo,hi],origin='reselected' if t not in old else 'primary' if t==p else 'spread',rank=1+sorted(seeds,key=lambda x:(-d[x],x)).index(t),locked=t==p))
   if prev is not None:pairs.append(dict(slots=[idx-1,idx],gap=t-prev-1,allowed=[prev+1,t]))
   prev=t
 def order(c):
  a,b=c['interval'];return (0 if 'top' in c['roles'] else 1 if 'edge' in c['roles'] else 2,-d[a:b].max(),a,c['W'])
 queue=[];cells=sorted(cc.values(),key=order)
 for c in cells:
  w=c['W'];j=c['j'];a,b=c['interval'];refs=far(z,w,j) if w in widths and b-a==w else None;c['ref_starts']=refs or []
  if b-a<w:c['reason']='tail'
  elif w not in widths:c['reason']='no_width'
  elif refs is None:c['reason']='no_context'
  elif len(refs)<2:c['reason']='no_refs'
  else:
   queue.append(c['cell_id']);c['rank']=len(queue);c['reason']='budget' if len(queue)>limit else 'ready'
 sent=queue[:limit]
 for parent in ps:
  parent['ready']=bool(parent['selected']) and set(parent['selected'])<=set(sent)
  if not parent['reason']:parent['reason']=sorted({cc[i]['reason'] for i in parent['selected'] if i not in sent}) or ['await_answers']
 return dict(parents=ps,cells=cells,slots=slots,pairs=pairs,eligible=queue,selected=sent,pre_hash=digest(queue),post_hash=digest(sent))

def test():
 d=np.ones(12017);z=np.sin(np.arange(len(d)));rows=[(0,60,77,60,[60,62],[60,62]),(1,79,88,79,[79],[79]),(2,90,12017,90,[90],[90])];x=build(d,z,rows);c={t['cell_id']:t for t in x['cells']};assert c['60-1']['parent_ids']==[0,1] and c['60-1']['anchor']==60 and c['960-12']['reason']=='tail' and len(x['pairs'])==1 and x['parents'][2]['coverage']=='partial';assert build(d,z,[],0)['selected']==[] and not build(d,z,[])['parents'];assert build(d[:500],z[:500],rows[:1])['parents'][0]['reason']=='no_width';assert x==json.loads(json.dumps(x));return 7
