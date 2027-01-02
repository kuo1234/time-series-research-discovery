from replay import checked
from base import *
import u_aggregate as agg,evaluate as ev,traceback
from multiprocessing import Pool
from collections import Counter

def bounds_info(y,truth,seg):
 b=[(a,b) for a,b,p in seg];g=ev.edges(b,truth);deg=Counter(i for ids in g for i in ids)
 stats,flags=agg.measure(y,seg,truth);lengths=[r-l for l,r in b];stats.update(points=sum(lengths),split=sum(len(a)>1 for a in g),multi=sum(n>1 for n in deg.values()),median=np.median(lengths) if b else None,p95=np.quantile(lengths,.95) if b else None)
 assert stats['inside']+stats['outside']==sum(lengths) and stats['covered']+stats['FN']==len(truth) and stats['TP']==stats['covered']+stats['repeated'] and stats['tp11']+stats['fp11']==len(b) and stats['tp11']+stats['fn11']==len(truth)
 c=flags[:,1].astype(bool);p=flags[:,2].astype(bool);assert (p<=c).all()
 dist=np.array([min((max(a-seg[i][2],seg[i][2]-b+1,0) for i in ids),default=np.nan) for (a,b),ids in zip(truth,g)])
 assert np.array_equal(dist==0,p)
 return stats,dict(C=c,P=p,g=g,d=dist,lens=lengths,deg=[deg[i] for i in range(len(seg))])

def shift(k,T,truth,seg):
 rng=np.random.Generator(np.random.PCG64([20261222,int(k[1:])]))
 shifts=rng.integers(1,T,200);a,b=np.asarray(truth,dtype=int).reshape(-1,2).T
 ret={}
 for mode in ['C','P']:
  mask=np.zeros(T,dtype=int)
  for l,r,p in seg:
   if mode=='C':mask[l:r]=1
   else:mask[p]=1
  pre=np.r_[0,np.tile(mask,2).cumsum()];total=np.zeros(len(a))
  for off in shifts:total+=pre[b+T-off]>pre[a+T-off]
  ret[mode]=total/200
 return ret,sha(shifts.tobytes())

def work(job):
 f,k,T=job;dest=P/(k+'.events.pkl')
 try:
  if dest.exists() and pd.read_pickle(dest)['token']==token:return k
  with np.load(U/'private/bundles/U350'/(k+'.npz')) as z:y=z['y'].astype(int)
  truth=nf.runs(y);w=np.array([b-a for a,b in truth]);short=w<=60;gaps=np.array([c-b for (_,b),(c,_) in zip(truth,truth[1:])]);near=np.minimum(np.r_[np.inf,gaps],np.r_[gaps,np.inf])[:len(w)];pairs=np.flatnonzero(short[:-1]&short[1:]&(gaps<240))
  widths={'one':w==1,'two60':(w>1)&short,'short':short,'long':~short,'all':w>0,'dense':short&(near<240),'isolated':short&(near>=240),'near':short&(near<60),'mid':short&(near>=60)&(near<240)}
  alarms=[];events=[];detail=[];dense=[];swaps=[];shifts_out=[];ds={};ln={};both={}
  with np.load(P/(k+'.npz')) as z:
   for s in dirs:
    for a,merged in [(x,b) for x in alphas for b in [0,1]]+[('K',0)]:
     key=dict(key=k,smooth=s,rule='matched_points' if a=='K' else 'fixed',alpha=a,merged=merged);records={}
     for m in methods:
      nm=m+'_'+s;seg=[tuple(row) for row in z[nm+'_'+a+str(merged)].tolist()];st,info=bounds_info(y,truth,seg);records[m]=info
      alarms.append(dict(**key,method=m,**st,events_per_alarm=';'.join(map(str,info['deg']))));ln[(m,s,a,merged)]=info['lens']
      if s=='Bi' and a in ('0.1','K') and m in ('M2','N0'):
       C,Q,G=info['C'],info['P'],info['g'];cap=ev.match(G,np.flatnonzero(short));n=int(short.sum());c=int(C[short].sum());p=int(Q[short].sum());assert p<=cap<=c<=n
       shared=sum(bool(set(G[i])&set(G[i+1])) for i in pairs);second=Q[pairs+1]
       if not merged:ds[m,a]=second
       dense.append(dict(**key,method=m,N=n,C=c,P=p,capacity=cap,uncovered=n-c,shared_loss=c-cap,peak_gap=cap-p,pairs=len(pairs),shared=shared,both_C=(C[pairs]&C[pairs+1]).sum(),both_P=(Q[pairs]&second).sum(),second_lost=(ds[m,a]&~second).sum(),second_gained=(~ds[m,a]&second).sum(),long_C=C[~short].sum(),long_P=Q[~short].sum()))
       if not merged:
        if a=='0.1':chance,index=shift(k,T,truth,seg)
        for src in (['N0','M2'] if a=='0.1' else ['legacy_H_peak']):
         alt=peak([(l,r) for l,r,_ in seg],z[src+'_NONE'] if a=='0.1' else z[nm]);st2,info2=bounds_info(y,truth,alt)
         assert all(st[u]==st2[u] for u in ('TP','FP','FN','covered','alerts','points','inside','outside','tp11','fp11','fn11'))
         if src==m:assert np.array_equal(Q,info2['P'])
         for name,mask in widths.items():
          q=info2['P'];swaps.append(dict(**key,method=m,peak_source=src,width=name,N=mask.sum(),C=C[mask].sum(),P=q[mask].sum(),gain=(mask&q&~Q).sum(),loss=(mask&~q&Q).sum(),FP=st['FP'],TP=st['TP'],FN=st['FN']))
          if a=='0.1' and src==m:shifts_out.append(dict(**key,method=m,width=name,N=mask.sum(),C=C[mask].sum(),P=Q[mask].sum(),chance_C=chance['C'][mask].sum(),chance_P=chance['P'][mask].sum(),index_sha=index))
     if a=='K':assert len({x['points'] for x in alarms[-4:]})==1
     left,right=records['M2'],records['N0'];common=left['C']&right['C']
     for name,mask in widths.items():
      row=dict(**key,width=name,N=mask.sum(),common=common[mask].sum())
      for m,info in records.items():
       for t in ('C','P'):row[m+'_'+t]=info[t][mask].sum()
      for t in ('C','P'):
       l,r=left[t],right[t]
       for label,ix in [('both',l&r),('gain',l&~r),('loss',~l&r),('neither',~l&~r)]:row[t+'_'+label]=ix[mask].sum()
       assert sum(row[t+'_'+u] for u in ['both','gain','loss','neither'])==mask.sum() and row[t+'_gain']-row[t+'_loss']==row['M2_'+t]-row['N0_'+t]
      for m,x,v in [('M2',left,right),('N0',right,left)]:
       row[m+'_common_P']=(x['P']&common&mask).sum();row[m+'_unique_uncovered']=(mask&x['P']&~v['C']).sum();row[m+'_unique_wrong_peak']=(mask&x['P']&v['C']&~v['P']).sum()
      events.append(row)
     if s=='Bi' and a in ('0.1','K') and not merged:
      for i in range(len(w)):
       row=dict(**key,event_id=i,width='one' if w[i]==1 else 'two60' if short[i] else 'long',gap='near' if near[i]<60 else 'mid' if near[i]<240 else 'isolated')
       for m,x in [('M2',left),('N0',right)]:row.update({m+'_C':int(x['C'][i]),m+'_P':int(x['P'][i]),m+'_distance':x['d'][i],m+'_ids':';'.join(map(str,x['g'][i]))})
       for t in ('C','P'):row[t+'_transition']=['neither','loss','gain','both'][2*int(left[t][i])+int(right[t][i])]
       row['cause']=('uncovered' if not common[i] else 'wrong_peak') if row['P_transition'] in ('loss','gain') else 'unchanged';detail.append(row)
  tmp=dest.with_suffix('.part');pd.to_pickle(dict(token=token,alarms=alarms,events=events,detail=detail,dense=dense,swaps=swaps,shifts=shifts_out,lengths=ln,label=sha(y.astype('int8').tobytes())),tmp);os.replace(tmp,dest);return k
 except Exception:
  (P/(k+'.eventerr')).write_text(traceback.format_exc());return 'ERROR '+k
if __name__=='__main__':
 token=sha((checked()+digest(__file__)).encode());write(O/'events_freeze.json',dict(token=token,code=digest(__file__),start=stamp()))
 with Pool(6) as pool:
  for k in pool.imap_unordered(work,inputs()):print(k,flush=True)
 assert len(list(P.glob('*.events.pkl')))==350;print('DONE',stamp())
