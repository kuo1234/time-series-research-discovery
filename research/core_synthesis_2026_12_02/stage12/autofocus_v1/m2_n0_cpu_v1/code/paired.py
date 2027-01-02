from base import *
from functools import lru_cache
contrasts=spec['paired']['left_minus_right'];pairs=[];drops=[];sensitivity=[];sources=[]
@lru_cache(None)
def weights(n,seed):
 ix=np.random.Generator(np.random.PCG64(seed)).integers(0,n,(10000,n));w=np.zeros((10000,n));np.add.at(w,(np.arange(10000)[:,None],ix),1);return w

def divide(a,b):return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=np.asarray(b)!=0)
def pair(scope,g,l,r,L,R,metric,unit='pp',weight='pooled',seed=4218402,scale=100,neg=False,**meta):
 # Source-level numerator and denominator vectors in the same sorted order.
 ix=g.index;assert ix.is_monotonic_increasing and ix.is_unique
 cols=[np.asarray(x,float) for x in (l,r,L,R)];x=np.column_stack(cols);assert np.isfinite(x).all()
 w=weights(len(ix),seed);tot=x.sum(0);u=x[:,2:];nvalid=((u>0).all(1)).sum();
 def calc(a):
  v=divide(a[...,:2],a[...,2:]);return v,(v[...,0]-v[...,1])*scale
 v,d=calc(tot);z,y=calc(w@x);vv,dd=calc(tot-x);valid=np.isfinite(y);ok=np.isfinite(dd);nv=valid.sum()
 if nv:lo,hi=np.quantile(y[valid],[.025,.975]);(ll,rl),(lh,rh)=np.quantile(z[valid],[.025,.975],axis=0)
 else:lo=hi=ll=rl=lh=rh=np.nan
 mn,mx=(dd[ok].min(),dd[ok].max()) if ok.any() else (np.nan,np.nan)
 if nvalid<2 or nv<10000 or not ok.all():status='INSUFFICIENT'
 elif (d>=0 if neg else d<=0):status='NOT_MET'
 elif (max(hi,mx)<0 if neg else min(lo,mn)>0):status='STABLE_REDUCTION' if neg else 'STABLE_GAIN'
 else:status='INCONCLUSIVE'
 tag=dict(scope=scope,metric=metric,weight=weight,unit=unit,seed=seed,**meta)
 for i,name in enumerate(ix):drops.append(dict(**tag,dropped_source=name,den_left=tot[2]-L[i],den_right=tot[3]-R[i],delta=dd[i]))
 rec=dict(**tag,source='ALL',n_files=int(g.n.sum()),n_sources=len(ix),effective_sources=nvalid,draws=10000,n_valid=nv,zero_draws=10000-nv,undefined_drops=len(ix)-ok.sum(),missing=0,left=v[0],right=v[1],left_lo=ll,left_hi=lh,right_lo=rl,right_hi=rh,den_left=tot[2],den_right=tot[3],delta=d,lo=lo,hi=hi,drop_min=mn,drop_max=mx,worst=ix[np.nanargmax(dd) if neg else np.nanargmin(dd)] if ok.any() else '',status=status)
 pairs.append(rec);return rec

def scopes(r):return [('U350',r),('U279',r[r.overlap==0])]
def rank(r,all_dirs=False):
 verify={};j=read(M/'result.json')
 for scope,t in scopes(r):
  assert len(t)==spec['input']['scopes'][scope]['files']
  def compare(s,l,r,a,b):
   d=a-b;g=pd.DataFrame(dict(source=t.source,n=1,a=a,b=b,d=d)).groupby('source').sum();n=g.n.to_numpy();meta=dict(smooth=s,left_method=l,right_method=r)
   for seed in [0,4218402]:
    z=pair(scope,g,g.a,g.b,n,n,'VUS',weight='file',seed=seed,**meta);z.update(win=(d>.005).sum(),near=(d.abs()<=.005).sum(),loss=(d<-.005).sum(),dataset_equal_pp=100*(g.d/g.n).mean());assert abs(z['delta']-100*d.mean())<1e-9
    if seed==0 and l=='M2' and r=='B0_new' and s=='NONE':
     target=j['pairs']['AF-B0'][scope];err=max(abs(z[u]-target[v]) for u,v in zip(['delta','lo','hi','drop_min','dataset_equal_pp'],['diff','lo','hi','loo_min','dataset_equal']));assert err<1e-9;verify[scope]=err
   for ds,h in g.iterrows():sources.append(dict(scope=scope,source=ds,metric='VUS',n_files=h.n,left=h.a/h.n,right=h.b/h.n,delta_pp=100*h.d/h.n,**meta))
   T=t['T'];slices={'ALL':T>0,'nonY':t.source!='YAHOO','short':T<2000,'small':T.between(2000,16000),'medium':T.between(16001,90000),'large':T>90000,'transition':T.between(2000,2639)}
   for name,mask in slices.items():sensitivity.append(dict(scope=scope,subset=name,n_files=mask.sum(),n_sources=t.source[mask].nunique(),left=a[mask].mean(),right=b[mask].mean(),delta_pp=100*d[mask].mean(),**meta))
   for col in ['source','raw_group']:
    if col in t:sensitivity.append(dict(scope=scope,subset=col+'_equal',n_files=len(t),n_groups=t[col].nunique(),left=a.groupby(t[col]).mean().mean(),right=b.groupby(t[col]).mean().mean(),delta_pp=100*d.groupby(t[col]).mean().mean(),**meta))
  for s in dirs if all_dirs else ['NONE']:
   for l,rhs in contrasts:compare(s,l,rhs,t[l,s] if all_dirs else t[l],t[rhs,s] if all_dirs else t[rhs])
  if all_dirs:
   for m in methods:
    for h,b in [('Bi','NONE'),('CAP240','Bi')]:compare(h+'-'+b,m,m,t[m,h],t[m,b])
   compare('interaction','M2','N0',t['M2','Bi']-t['M2','NONE'],t['N0','Bi']-t['N0','NONE'])
 return verify
if __name__=='__main__':
 t=frame(O/'historical.csv',index_col='key');v=rank(t);write(O/'rank_check.json',v);pd.DataFrame(pairs).to_csv(O/'historical_pairs.csv',index=False);print('rank checks',stamp())
