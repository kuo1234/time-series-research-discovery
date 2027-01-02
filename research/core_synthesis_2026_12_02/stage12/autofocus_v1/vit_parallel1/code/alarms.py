from score_io import *
from scipy.ndimage import distance_transform_edt
from collections import Counter
from functools import lru_cache
sig=sha(__file__)
def matches(intervals,ev):
 j=n=0
 for a,b in sorted(intervals):
  while j<len(ev) and ev[j][1]<=a:j+=1
  if j<len(ev) and ev[j][0]<b:j+=1;n+=1
 return n

def outside_eval(obj,events,mask,T):
 miss=[(l,r) for l,r in events if not mask[l:r].any()];base=obj['methods']['KEEP'];active=int(obj['methods']['ABSTAIN']!=base);records=[]
 def cells(v):return [(j*60,j*60+60) for j in v]
 def limited(pts):return [(max(p//60*60,p-2),min(p//60*60+60,p+3)) for p in pts]
 def ids(boxes,ev):return {i for i,(a,b) in enumerate(ev) if any(u<b and a<v for u,v in boxes)}
 def evaluate(name,v,points,kind,charge,extra=None):
  bs=cells(v);removed=base[:-1] if kind=='K' and v!=base else base;new=set(v)-set(base);entry=dict(arm=name,budget=kind,K=len(base),eligible=int(len(base)>=2 and obj['pool']>0),active=active,swapped=int(v!=base),pool=obj['pool'],removed=len(base)-len(removed),Q1extra=2*charge,slots=len(points),normal=sum(not any(a<=p<b for a,b in events) for p in points),empty=sum(not any(a<r and l<b for a,b in events) for l,r in bs))
  for label,ev in [('S',[(a,b) for a,b in miss if b-a<=60]),('L',[(a,b) for a,b in miss if b-a>60])]:
   orig=ids(cells(base),ev);keep=ids(cells(removed),ev);now=ids(bs,ev);old1=matches(cells(base),ev);s1=matches(bs,ev);anchors=[obj['peaks'][i][0] for i in v];s2=matches(limited(anchors),ev)
   for n,c in dict(visible=len(now),one=s1,two=s2,old1=old1,taken=len(orig-keep),recovered=len((orig-keep)&now),lost=len(orig-now),gained=len(now-orig),net=len(now)-len(orig),net1=s1-old1,net2=s2-matches(limited([obj['peaks'][i][0] for i in base]),ev),exact=matches([(p,p+1) for p in points],ev),near=matches(limited(points),ev),removed1=old1-matches(cells(removed),ev)).items():entry[label+'_'+n]=c
  records.append(entry)
 for name,v in obj['methods'].items():evaluate(name,v,[obj['peaks'][j][0] for j in v],'K',0)
 for name,add in obj['extra'].items():
  for count,slots in [(4,1),(4,2),(2,2)]:
   v=add[:count];points=[p for j in v for p in obj['peaks'][j][:slots]];evaluate(name,base+v,points,f'{count}x{slots}',len(v));records[-1]['extra_cells']=len(v)
   union=mask.copy();approved=[p for j in v for p in obj['peaks'][j][:slots] if p in obj['add'][j]]
   for u,w in limited(approved):union[u:w]=1
   bs=bounds(union);records[-1].update(add_peaks=len(approved),add_pts=int((union&~mask).sum()),add_hits=len(ids(bs,events)),add_empty=sum(not any(a<r and l<b for a,b in events) for l,r in bs),add_tp11=matches(bs,events),add_tp=sum(a<r and l<b for l,r in bs for a,b in events),add_fp_points=int(union.sum())-sum(union[a:b].sum() for a,b in events))
 return records

def score(k):
 start=time.monotonic();y,w,src=read(k,jobs);dst=P('alarm')/k;dst.mkdir(exist_ok=True);events=bounds(y);N=len(events);L=np.array([a for a,b in events],int);R=np.array([b for a,b in events],int);dur=R-L;short=dur<=60;gap=L[1:]-R[:-1];dense=(gap<240)&short[:-1]&short[1:];sep=np.minimum(np.r_[1000000,gap],np.r_[gap,1000000])[:N];normal=int(len(y)-y.sum());cy=np.r_[0,y.cumsum()];groups={'one':dur==1,'two5':(dur>=2)&(dur<=5),'six60':(dur>=6)&short,'short':short,'long':~short,'near':short&(sep<60),'mid':short&(sep>=60)&(sep<240),'isolated':short&(sep>=240)}
 with gzip.open(src/'views.pkl.gz','rb') as fh:data=pickle.load(fh)
 scores=np.load(src/'scores.npz');d=scores['M2'];out=defaultdict(list);allbins=[4,12,32,59,119,239];evsets={}
 def classify(t):
  if not len(t) or not N:return np.full(len(t),-1,int)
  ix=np.searchsorted(R,t,'right');return np.where(np.asarray(y)[t]>0,ix,-1)
 def vector(ix):
  a=np.zeros(N,bool);a[ix[ix>=0]]=1;return a
 def measure(rows):
  bs=[(a,b) for i,a,b,p,ps,before in rows];j=np.array([b for a,b in bs],int);u=np.array([a for a,b in bs],int);p=[p for i,a,b,p,ps,before in rows];pp=[x for i,a,b,p,ps,before in rows for x in ps];pi=classify(p);ix=classify(pp);pm=vector(ix);pv=vector(pi);mask=np.searchsorted(u,R,'left')>np.searchsorted(j,L,'right');tps=np.searchsorted(L,j,'left')-np.searchsorted(R,u,'right');tp=int(tps.sum());fp=int((tps==0).sum());tp1=matches(bs,events);pscore=int((cy[j]-cy[u]).sum());width=int((j-u).sum());cut=np.zeros(max(N-1,0),bool);wrong=(np.searchsorted(u,R,'left')-np.searchsorted(j,L,'right')>1)&~short
  for t in range(1,len(rows)):
   prev,cur=rows[t-1],rows[t];a,b=pi[t-1:t+1]
   if a>=0 and a+1==b and dense[a] and prev[0]==cur[0] and prev[2]<=L[b] and cur[1]>=R[a] and max(R[a],prev[2])<min(L[b],cur[1]):cut[a]=True
  both=dense&pm[:-1]&pm[1:];st=dict(tp=tp,fp=fp,fn=int(N-mask.sum()),tp11=tp1,fp11=len(bs)-tp1,fn11=N-tp1,boxes=len(bs),points=width,fp_points=width-pscore,normal=normal,T=len(y),positive=int(y.sum()),N=N,covered=int(mask.sum()),no_event=int(not N),all_missed=int(N>0 and not mask.any()),normal_peaks=int((ix<0).sum()),repeat=int((ix>=0).sum()-pm.sum()),seeds=len(pp),P=int(pv.sum()),Pmulti=int(pm.sum()),matched_pairs=int(both.sum()),valid=int(cut.sum()),wrong_long=int(wrong.sum()),dense=int(dense.sum()))
  return st,(mask,pv,pm,both,cut),ix
 def evaluate(arm,sm,alpha,rows,ref,detail=False,win=None):
  fields=dict(arm=arm,smooth=sm,alpha=alpha);st,vec,ix=measure(rows);cover,peak,allp,both,cut=vec;old=ref[1];ps=sorted(p for _,_,_,_,v,_ in rows for p in v);positions=np.array(ps,int);dist=np.zeros(N,int)+len(y)
  if ps and N:
   a=np.searchsorted(positions,L,'left');dist=np.minimum(L-positions[np.maximum(a-1,0)],positions[np.minimum(a,len(ps)-1)]-R+1);dist[a==0]=positions[0]-R[a==0]+1;dist[a==len(ps)]=L[a==len(ps)]-positions[-1];dist=np.maximum(0,dist)
  for n,g in groups.items():
   st[n+'_N']=int(g.sum());
   for name,v in [('C',cover),('P',peak),('M',allp)]:st[n+'_'+name]=int((v&g).sum())
  for t in [1,2,4,12]:st['near'+str(t)]=int((short&cover&(dist<=t)).sum())
  for i,n in enumerate(['C','P','M','dual','split']):
   st[n+'_kept']=int((vec[i]&old[i]).sum());st[n+'_lost']=int((~vec[i]&old[i]).sum());st[n+'_new']=int((vec[i]&~old[i]).sum());st[n+'_neither']=int((~vec[i]&~old[i]).sum()) if i<3 else int((dense&~vec[i]&~old[i]).sum())
  if win is not None:st['five']=matches(win,events);st['win_points']=sum(b-a for a,b in win)
  if detail:
   for g,t in enumerate(allbins):
    v=dense&(gap<=t)&(gap>(allbins[g-1] if g else 0));out['pairs'].append(dict(**fields,bin=g,N=int(v.sum()),dual=int((v&both).sum()),split=int((v&cut).sum())))
   for i in range(N):out['transitions'].append((arm,sm,alpha,i,int(dur[i]==1),int(short[i]),int(cover[i]),int(peak[i]),int(allp[i]),int(i<len(cut) and cut[i]),int(i<len(both) and both[i])))
  if arm.startswith(('V1_','V1C_','V6_')) and alpha=='0.1':
   seen=set();q=0
   for parent,a,b,p,slots,before in rows:
    orig=classify(before);hits=ix[q:q+len(slots)];q+=len(slots)
    for rank0,j in enumerate(sorted(range(len(slots)),key=lambda j:(slots[j]!=p,-float(d[slots[j]]),slots[j]))):
     t=slots[j];e=int(hits[j]);out['peak_slots'].append((arm,sm,parent,rank0+1,t%4,int(t==p),int(np.searchsorted([1,4,12,60],abs(t-p))),int(t>p),int(t//4==p//4),int(e>=0),int(e>=0 and e in seen),int(e>=0 and short[e]),int(e>=0 and dur[e]==1),int(orig[j]>=0)));seen.add(e)
  out['alarms'].append(dict(**fields,**st))
 refs={}
 for sm in ['Bi','CAP240']:
  for a in ALPHAS+('K_M2','K_N0'):
   ix=('M2',sm,a)
   if ix not in data['boxes']:continue
   refs[sm,a]=measure(data['boxes'][ix]['P0'])
 for (n,sm,a),arms in data['boxes'].items():
  for name,rows in arms.items():
   arm=n+'_'+name if n!='M2' or name in ('P0','P2','HEIGHT','SPREAD','P3','OLD_MID') or name.startswith('FINAL') else name
   if n=='N0' and name!='P0':arm+='_DONLY'
   if n=='V4_BOTH' and name.startswith('FINAL_'):arm='V6_'+name[6:]
   if n=='M2' and name=='FINAL_FULL':arm='V6_BOX'
   if n=='V4_BOTH' and name=='P0':arm='V6_RANK'
   if n=='M2' and name=='SPREAD':arm='V6_PEAK'
   main=arm in ('M2_P0','N0_P0','V6_RANK','V6_FULL','V6_BOX','V6_PEAK','M2_HEIGHT','M2_P2','V6_HEIGHT','V6_NO_D','V6_NO_T','V6_NO_SPLIT')
   evaluate(arm,sm,a,rows,refs[sm,a],main and a=='0.1',data['windows'].get((n,sm,a),{}).get(name))
  for mode,items in data['audit'][n,sm,a].items():
   if mode.startswith(('V2','SPLIT','P3','OLD_MID')):
    for i,l,r,h,why,cut in items:
     u,v=cut if cut else (0,0);loss=int(cy[v]-cy[u]);out['cuts'].append((n,sm,a,mode,i,float(h) if h is not None else None,why,v-u,loss,v-u-loss,int(y[l] and y[r] and (cy[r]-cy[l]<r-l)),int(bool(cut) and y[l] and y[r] and cy[r]-cy[l]==r-l)))
   else:
    for i,reason,x,b,u,v in items:
     lost=int(cy[b]-cy[x]-cy[v]+cy[u]);out['suppression'].append((n,sm,a,mode,i,reason,b-x,v-u,lost,b-x-v+u-lost,int(cy[b]>cy[x])))
 # Independently re-cut each curve, including rank controls, with no peak or box edits.
 for name in scores.files:
  if name in ['qF','qC']:continue
  x=scores[name]
  for sm in ['NONE','Bi','CAP240']:
   h=x if sm=='NONE' else hcurve(x,sm)
   for a in ALPHAS:
    ab=bounds(h>thresh(h,a));rows=[]
    for i,(l,r) in enumerate(ab):
     p=l+int(x[l:r].argmax());rows.append((i,l,r,p,[p],[p]))
    if sm=='NONE' and name=='M2':refs[sm,a]=measure(rows)
    evaluate(name+'_RAW',sm,a,rows,refs[sm,a])
 if data['outside'] is not None:
  h=hcurve(d,'Bi');out['outside']=outside_eval(data['outside'],events,h>thresh(h,.1),len(y))
 scores.close();write(dst,out,sig,start);return k
if __name__=='__main__':
 jobs=init();order=sorted(jobs['truth']);order=[k for k in order if not (P('alarm')/k/'result.json.gz').exists()]
 with get_context('fork').Pool(int(os.environ['NCPU']),maxtasksperchild=12) as pool:
  for j,k in enumerate(pool.imap_unordered(score,order),1):print(j,k,time.time())
 save('out/alarm.json',dict(code=sig,time=time.time(),files={k:sha(P('alarm')/k/'result.json.gz') for k in jobs['truth']}));print('DONE alarm',len(order))
