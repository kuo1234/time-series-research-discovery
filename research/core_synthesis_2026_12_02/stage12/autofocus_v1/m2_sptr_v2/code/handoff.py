# Post hoc explanation only: score existing proposals, never optimize the predictor.
from core import *
print('START handoff',stamp());assert sha(O/'score_seal.json')=='376ed315cae9b6bb40b4323fd1d1154a23e10152ade97cd58282792cc6f050b4'
ps=load(O/'pred_seal.json');truth=pd.read_csv(ro).set_index('key');scores=pd.read_csv(O/'scores.csv.gz').set_index(['key','budget','width','arm']);rows=[]
for k in keys:
 z=read_sp(k);l,r=z['l'],z['r'];pred=get_npz(P/(k+'.npz'),ps['files'][k]);
 with np.load(Path(os.environ['U_WORK'])/'private/bundles/U350'/(k+'.npz')) as raw:y=raw['y'].astype(int)
 assert ah(y,'i1')==truth.at[k,'label_sha256'];s,e=bounds(y);short=e-s<=60
 for budget in budgets:
  for arm in ['RAW','DUAL','CONS','CONS_SEED','HIGH']:
   i,u,v=pred[f'{budget}_5_{arm}'].T;row=scores.loc[(k,budget,5,arm)];parent=(s[None,:]<r[i,None])&(e[None,:]>l[i,None]);dist=np.maximum(0,np.maximum(s[None,:]-v[:,None]+1,u[:,None]-e[None,:]+1));gap=np.where(parent,dist,len(y)).min(1,initial=len(y));outside=~parent.any(1)
   stats={'parent_empty':outside.sum(),'far_inside':((gap>8)&~outside).sum(),'empty0':(gap>0).sum(),'empty1':(gap>1).sum(),'empty2':(gap>2).sum(),'empty4':(gap>4).sum(),'empty8':(gap>8).sum()};assert stats['empty0']==row['empty'] and stats['far_inside']+stats['parent_empty']==stats['empty8']
   for name,which in [('short',short),('long',~short)]:
    # One fixed ordered assignment maximizing sum of clipped (5-gap) credits.
    w=np.where(parent[:,which],np.maximum(5-dist[:,which],0),0);dp=np.zeros(w.shape[1]+1,int)
    for t in w:
     temp=dp.copy();temp[1:]=np.maximum(dp[1:],dp[:-1]+t);dp=np.maximum.accumulate(temp)
    stats[name+'_fixed']=dp[-1]/5;assert stats[name+'_fixed']<=row[name+'_prox']+1e-9
   rows.append(dict(key=k,source=truth.at[k,'source'],group='RRM23' if k in a.index else 'Transfer106',budget=budget,arm=arm,slots=len(u),**stats))
write(rows,'handoff.csv');print('DONE handoff',stamp(),len(rows))
