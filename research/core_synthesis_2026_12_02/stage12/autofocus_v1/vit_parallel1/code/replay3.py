from core import *
from legacy import *
from multiprocessing import get_context
import gzip
pr=O/'input_870.json';assert sha(pr)=='2de072d446e315850cd24e26eef2305cb1bfe6bbe248281e98a50fb8357c11e2';pins=load(pr)['files'];assert set(pins)==set(keys)
for k in pins:
 p=P/'inputs'/(k+'.json');assert sha(p)==pins[k] and sha(p.with_suffix('.npz'))==load(p)['sha']
sig=lock('replay3_lock',['legacy.py','inventory.py','replay2.py','replay3.py','evalutil.py','fastvus.py']);from evalutil import truth,bounds,metric,old
N=Path('../m2_n0_cpu_v1/out');tab=N/'direct_per_file.csv';f=N/'f1_by_source.csv';assert sha(tab)=='5089a01ca821c18639d7391e3cb6e61685a8db1f884c6a8da1dbda2251363144' and sha(f)=='0f562a94fcd4527ca8024f34c756ef8866703751adc2bd436ce2bd2ca4adc772'
refs=pd.read_csv(tab,float_precision='round_trip').set_index(['key','method','smooth']);prior=pd.read_csv(f,float_precision='round_trip',dtype={'alpha':str});mp=Path('../m2_multipeak_cpu_v1');mpins=load(mp/'out/pred_seal.json')['files']
def one(k):
 y,w=truth(k);l,r=bounds(y);short=r-l<=60;one=r-l==1;rec=[];src=old.at[k,'source'];clean=int(old.at[k,'overlap']==0);p=mp/'private'/(k+'.json.gz');assert sha(p)==mpins[k];o=json.loads(gzip.decompress(p.read_bytes()))
 with np.load(P/'inputs'/(k+'.npz')) as data:
  for name in ['N0','M2']:
   d=data['d' if name=='M2' else 'n0'];cache={}
   for s in ['NONE','Bi','CAP240']:
    h=d if s=='NONE' else hcurve(d,s);dig=ah(h,'<f8')
    if dig not in cache:cache[dig]=metric(h,y,w)[0]
    v=cache[dig];error=abs(v-refs.at[(k,name,s),'vus']);assert error<=1e-9,(k,name,s,error)
    for a in ['0.1','0.01','0.001']:
     u,j=bounds(h>thresh(h,a));ids=[int(x+d[x:z].argmax()) for x,z in zip(u,j)];left=np.searchsorted(r,u,'right');right=np.searchsorted(l,j,'left');tp=(right-left).sum();fp=(right==left).sum();ci=np.r_[0,np.cumsum(h>thresh(h,a))];hit=ci[r]>ci[l];fn=(~hit).sum();i=matches=0
     for x,z in zip(u,j):
      while i<len(r) and r[i]<=x:i+=1
      if i<len(l) and l[i]<z:i+=1;matches+=1
     def count(ps,m):
      t=np.zeros(len(y),bool);t[ps]=1;c=np.r_[0,t.cumsum()];return int(((c[r]>c[l])&m).sum())
     p2=ht=0
     if s!='NONE':
      obj=o[name][s][a];p2=count([q for x,z,i,ps in obj['out']['P2'] for q in ps],short);ht=count([q for z in obj['parents'] for q in [z['p']]+[o[name]['l'][b] for b in z['L'][:len(z['ps'])-1]]],short)
     rec.append(dict(key=k,source=src,clean=clean,method=name,smooth=s,alpha=a,tp=tp,fp=fp,fn=fn,tp1=matches,fp1=len(u)-matches,fn1=len(l)-matches,vus=v,error=error,parents=len(u),N=short.sum(),C=(short&hit).sum(),P=count(ids,short),single=count(ids,one),P2=p2,HEIGHT=ht))
 return rec
out=O/'replay.csv.gz';assert sha(out)=='5b7753e3c96b03f5e9e852614a56a207c6367537aee594ffb99c7d44d3b11ac6'
t=pd.read_csv(out,dtype={'alpha':str},float_precision='round_trip');assert len(t)==6300 and not t.duplicated(['key','method','smooth','alpha']).any() and t.error.max()<=1e-9
summary={};ncheck=0
for scope,q in [('U350',t),('U279',t[t.clean==1])]:
 x=q[(q.method=='M2')&(q.smooth=='Bi')&(q.alpha=='0.1')];res=x[['parents','N','C','P','single','P2','HEIGHT']].sum().to_dict();summary[scope]=res
 if scope=='U350':assert [res[k] for k in ['parents','N','C','P','single']]==[1902,13640,1907,265,17],res
 else:assert [res[k] for k in ['P','P2','HEIGHT']]==[242,333,347],res
 for (m,s),g in q.groupby(['method','smooth']):
  res[m+'_'+s]=g[g.alpha=='0.1'].vus.mean()
  if s=='NONE':continue
  v=g.groupby(['source','alpha']).sum(numeric_only=True)
  for mode,suf in [('author',''),('match','1')]:
   a=prior[prior.source.isin(g.source.unique())&(prior.alpha!="max")&(prior.scope==scope)&(prior.merged==0)&(prior.method==m)&(prior.smooth==s)&(prior.type==mode)].set_index(['source','alpha']).sort_index();assert len(a)==len(v)
   for c in ['tp','fp','fn']:assert np.array_equal(v[c+suf],a[c]),(scope,m,s,mode,c)
   b=2*v['tp'+suf];f1=(b/(b+v['fp'+suf]+v['fn'+suf])).fillna(0);assert abs(f1-a.F1).max()<=1e-9;res[m+'_'+s+'_'+mode]=f1.groupby(level=0).max().mean();ncheck+=len(a)
save(O/'checks.json',dict(time=stamp(),status='PASS',lock=sig,table=sha(out),panels=summary,maxerr=t.error.max(),f1rows=ncheck));print('PASS',summary,stamp())
