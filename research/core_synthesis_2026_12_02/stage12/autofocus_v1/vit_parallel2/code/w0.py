"""Post-hoc only. First-batch archives. No output is an inference feature."""
from common import *
from scipy.sparse.csgraph import maximum_flow
from scipy.sparse import csr_matrix
from scipy.ndimage import distance_transform_edt
from collections import Counter
j=int(sys.argv[1]);src=old
assert sha(src/'score_input.json')==['fdf99a942792e09fa17e8d487da24da496878d2db15e87e2be0ec8a86419f123','316c5b687fe0f9187020cc220bfe4dfebf47a0c767d3c636fdf5b829e2711f02'][j]
assert sha(src/'manifest.json')==['4f5319b2af7c3a41042b937c48335969410283fd7f7ec632a7ccfb0021f335ee','65a753180e745abaa6fc6c1405dec27a9b672b00810a9d6611caa2882e8fc90c'][j]
s=load(src/'score_input.json');assert sha(src/'out/pred_seal.json')==s['seal'];files=load(src/'out/pred_seal.json')['files'];inputs=load(src/'manifest.json');assert set(files)==set(inputs)==set(s['truth'])

def ceiling(pp,ev):
 keep=set(hit([w.p for w in pp],ev));links=[];end=1+len(pp)+len(ev)
 for i,w in enumerate(pp,1):
  if len(w.p2)<2:continue
  links.append((0,i,len(w.p2)-1))
  for z in set(hit(w.H,ev))-keep:links.append((i,len(pp)+1+z,1))
 for z in range(len(ev)):links.append((len(pp)+1+z,end,1))
 if not links:return len(keep)
 a,b,c=zip(*links);return len(keep)+maximum_flow(csr_matrix((c,(a,b)),shape=(end+1,end+1),dtype=int),0,end).flow_value

def one(k):
 dst=B/'ledger'/(k+'.json.gz');q=src/'pred'/k;ip=src/'inputs'/(k+'.npz');tp=src/'truth'/ip.name
 assert sha(ip)==inputs[k] and sha(tp)==s['truth'][k] and sha(q/'seal.json')==files[k];cert=load(q/'seal.json');assert all(sha(q/n)==v for n,v in cert['files'].items());z=readz(ip);d=z['d'];f,c=features(z);ctx=context(d,f,c);h=hcurve(d,'Bi');pp=parents(ctx,h,bounds(h>thresh(h,.1)),'0.1');st=z['s60'];y=readz(tp)['y'].astype(bool);events=intervals(y);short=[(a,b) for a,b in events if b-a<=60];w0=[]
 with gzip.open(q/'views.pkl.gz','rb') as g:details=pickle.load(g)
 rows=details['boxes']['M2','Bi','0.1'];assert [(w.a,w.b,w.p,w.p2) for w in pp]==[(a,b,p,l) for _,a,b,p,l,_ in rows['P2']]
 for name in ('P0','V1_K_HEIGHT','V1_K_DONLY','V1_K_SPREAD','P2'):
  views=[[],[],[],[]]
  for w,(_,a,b,p,ps,_) in zip(pp,rows[name]):
   assert p==w.p and p in ps and len(ps)==(1 if name=='P0' else len(w.p2));ed=edges(w,ps);width=min(5,(b-a)//len(ps));loc=project(ps,a,b,width)
   for i,t in enumerate(ps):
    views[0].append((t,t+1));views[3].append((int(loc[i]),int(loc[i])+width))
    for r,g in ((3,1),(2,2)):
     _,_,_,l,u=windows(st,t,ed[i],ed[i+1],r);views[g].append((l,u) if t!=p else (t,t+1))
  for label,ev in [('short',short),('all',events)]:w0.append([name,label,len(views[0]),*[match(v,ev) for v in views]])
 replay={}
 if 'dual' in z:
  for arm,v,_ in dual_arms(z,rows['SPREAD']):
   assert v==rows['V1B_K_SPREAD_'+arm];replay[arm]=len(hit([t for r in v for t in r[4]],short))
 cuts=[];cs=np.r_[0,y.cumsum()];L=np.array([a for a,b in events]);R=np.array([b for a,b in events]);eid=lambda a,b:range(int(np.searchsorted(R,a,'right')),int(np.searchsorted(L,b)))
 for mode in ['MARK','SAFE','MID']+['RAND%02d'%i for i in range(20)]:
  children=rows['V2_SPREAD_'+mode];parent=rows['V2_SPREAD_MARK'];groups={}
  for r in children:groups.setdefault(r[0],[]).append(r)
  def account(rr):
   ab=[(t[1],t[2]) for t in rr];m=match(ab,events);return np.array([len(rr),sum(cs[b]==cs[a] for a,b in ab),m,len(rr)-m])
  counts=account(children);base=account(parent);delta=counts-base;assert delta[0]==delta[2]+delta[3];led=[];empty=0
  for i,sub in groups.items():
   if len(sub)<2:continue
   _,a,b,_,ps,_=parent[i];prev=a;oldids=set(eid(a,b));newids=set()
   for child in sub:newids.update(eid(child[1],child[2]))
   for l,r in zip(sub,sub[1:]):
    u,v=l[2],r[1];x=set(eid(prev,u));xx=set(eid(v,b));empty+=int(not x)+int(not xx)-int(not(x|xx|set(eid(u,v))));led.append([i,len(oldids),len(x),len(xx),len(x&xx),len(oldids-newids),int(cs[v]-cs[u]),v-u,len(hit(l[4]+r[4],events)),len(hit([l[3],r[3]],events))]);prev=v
  assert len(led)==delta[0] and empty==delta[1];cuts.append((mode,counts,led))
 rankdiag=[];dist=distance_transform_edt(~y)>60;single=np.array([a for a,b in events if b==a+1],int);baseorder=np.argsort(np.argsort(-d,kind='stable'),kind='stable');cap=int((h>thresh(h,.1)).sum())
 with np.load(q/'scores.npz') as curve:
  assert np.array_equal(curve['M2'],d)
  for arm in curve.files:
   if not arm.startswith('V4_'):continue
   v=curve[arm];order=np.argsort(np.argsort(-v,kind='stable'),kind='stable');up=v>d;dn=v<d;rr=[arm,int(up.sum()),int(dn.sum()),int((up&y).sum()),int((dn&y).sum()),int((up&dist).sum()),int((up&(baseorder<len(y)/10)).sum()),int((order[single]-baseorder[single]).sum())]
   for n in [cap//2,cap]:rr.extend([int(((order<n)&(baseorder>=n)&mask).sum()) for mask in [y,~y,dist]]+[int(((baseorder<n)&(order>=n)&y).sum())])
   for sm in ['Bi','CAP240']:rr.append(thresh(hcurve(v,sm),.1)-thresh(hcurve(d,sm),.1))
   rankdiag.append(rr)
 r=dict(cuts=cuts,capacity=w0,all_natural=[ceiling(pp,e) for e in [short,events]],replay=replay,parents=len(pp),rank=rankdiag)
 dst.write_bytes(gzip.compress(json.dumps(r,default=lambda x:x.tolist()).encode(),compresslevel=2,mtime=0));return k,sha(dst),replay
if __name__=='__main__':
 (B/'ledger').mkdir();rec={};count=Counter();n=0
 with get_context('fork').Pool(4,maxtasksperchild=12) as pool:
  for k,d,r in pool.imap_unordered(one,sorted(files)):
   rec[k]=d;count.update(r);n+=bool(r)
   if len(rec)%25==0:print('W0',len(rec),len(files),n)
 dump(O/'ledger.json',dict(count=n,files=rec,replay=count,code=sha(__file__),time=stamp()));print('DONE',len(rec),count)
