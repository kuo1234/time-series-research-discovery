"""Post hoc diagnostic on historical Eva350 only; no deployed veto or new score."""
from core import *
from m3 import top,ro,orig,ps,maps,rd,distance_transform_edt,get_context
sig2=lock('m3_pairs',['m3.py','m3_pairs.py']);assert len(orig)==350 and set(orig.index)==set(ps['files'])
def one(k):
 p=V/'private/curves'/(k+'.json');assert sha(p)==ps['files'][k];t=load(p);assert sha(p.with_suffix('.npz'))==t['private_sha'];dig={q['arm']:q['score_sha'] for q in t['rows'] if q['rep']==0}
 with np.load(p.with_suffix('.npz')) as z:d,x=[z[dig[h]] for h in ['M2','W60']]
 T=len(d);sc=[x];f=orig.at[k,'file']
 for w in ([240,480] if T>=2640 else [240]):
  p=M/'maps'/str(w)/(f+'.npz');assert sha(p)==maps[str(p.relative_to(M))];sc.append(rd.curve(M/'maps',f,w))
 assert np.array_equal(rd.fuse(sc[::-1]),d)
 with np.load(Path(os.environ['U_WORK'])/'private/bundles/U350'/(k+'.npz')) as z:y=z['y'].astype(bool)
 assert ah(y,'i1')==ro.at[k,'label_sha256'];gap=distance_transform_edt(~y);s,e=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).T
 def hit(q):
  c=np.r_[0,q.cumsum()];return c[e]>c[s]
 order=np.argsort(-d,kind='stable');rows=[]
 for name,n in [('top1',max(1,T//100)),('budget',int(t['B']))]:
  ii=order[:n];q=top(d,n);support=sum(top(c,n).astype(int) for c in sc);orig_hit=hit(q)
  for arm,keep in [('multi',support>=2),('fine',top(x,n))]:
   kept=q&keep;lost=orig_hit&~hit(kept);a=gap[ii]>60;b=y[ii];flag=keep[ii];nA=nB=nC=nD=0;delta=0.;pairs=0;near_delta=0.;paired=0
   for ids in np.array_split(np.arange(n),10):
    # Matched within file and original rank decile. Equal weight per selected point.
    g=flag[ids];z=len(g);n1=g.sum();n0=z-n1
    if not n0 or not n1:continue
    w=n0*n1/z;delta+=w*(b[ids][g].mean()-b[ids][~g].mean());near_delta+=w*(a[ids][g].mean()-a[ids][~g].mean());pairs+=w;paired+=z
   rows.append(dict(key=k,source=ro.at[k,'source'],scope=name,criterion=arm,total=n,kept=kept.sum(),truth_kept=y[kept].sum(),truth_lost=y[q&~keep].sum(),far_kept=(kept&(gap>60)).sum(),far_lost=(q&~keep&(gap>60)).sum(),short_before=(orig_hit&(e-s<=60)).sum(),short_lost=(lost&(e-s<=60)).sum(),long_before=(orig_hit&(e-s>60)).sum(),long_lost=(lost&(e-s>60)).sum(),paired=paired,weight=pairs,truth_num=delta,far_num=near_delta))
 return rows
if __name__=='__main__':
 with get_context('fork').Pool(7) as pool:a=pd.DataFrame([x for lst in pool.map(one,list(orig.index),chunksize=1) for x in lst])
 a.to_csv(O/'m3_pairs.csv.gz',index=False);rows=[]
 for (scope,rule),z in a.groupby(['scope','criterion']):
  t=z.sum(numeric_only=True);c=z.groupby('source')[['weight','truth_num','far_num']].sum();idx=np.random.default_rng(4218402).integers(len(c),size=(10000,len(c)));den=c.weight.values[idx].sum(1);ci=np.quantile(c.truth_num.values[idx].sum(1)/den,[.025,.975]);u=z[z.weight>0];rows.append(dict(scope=scope,rule=rule,**t.to_dict(),truth_gap=t.truth_num/t.weight,far_gap=t.far_num/t.weight,file_mean=(u.truth_num/u.weight).mean(),n=len(u),lo=ci[0],hi=ci[1]))
 q=pd.DataFrame(rows);q.to_csv(O/'m3_checks.csv',index=False);print(q.to_string(index=False));print('DONE m3_pairs',stamp())
