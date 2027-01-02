from pipeline import *
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve,auc
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.evaluation.basic_metrics import generate_curve
from scipy.ndimage import distance_transform_edt
import fastvus,inspect,resource
assert sha(inspect.getfile(generate_curve))=='1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707' and sha(inspect.getfile(get_metrics))=='13957d15d3ebb2b743a4bebfa3a68af31e82a58ecc568557b4081ad90e38094d'
from score_io import init,read,write
jobs=init();sig=sha(__file__)
def run(k):
 p=P('rank')/k;p.mkdir(exist_ok=True);t=time.monotonic();y,w,src=read(k,jobs);seen={};records=[];moves=[];err=[];left,right=np.flatnonzero(np.diff(np.r_[0,y,0])).reshape(-1,2).T;far=distance_transform_edt(y==0)>60
 with np.load(src/'scores.npz') as scores:
  d=scores['M2'];b=hcurve(d,'Bi');B=int((b>thresh(b,.1)).sum());base_rank=np.argsort(np.argsort(-d,kind='stable'),kind='stable');one=left[right-left==1];ev=right-left>60
  def event(m):
   c=np.r_[0,np.cumsum(m)];return c[right]>c[left]
  names=[a for a in ['M2','V4_BOTH','N0','V4_UP','V4_DOWN','VEC','B0'] if a in scores];names+=sorted(set(scores.files)-set(names)-{'qF','qC'})
  for arm in names:
   x=scores[arm];order=np.argsort(np.argsort(-x,kind='stable'),kind='stable');delta=x-d
   for cap in [B//2,B,len(y)]:
    v=order<cap;u=base_rank<cap;hit=event(v);prev=event(u);moves.append(dict(arm=arm,budget=cap,retained=int((v&u).sum()),new=int((v&~u).sum()),lost=int((u&~v).sum()),new_anom=int(y[v&~u].sum()),lost_anom=int(y[u&~v].sum()),far=int((v&far).sum()),fragments=len(bounds(v)),long_missed=int((~hit&ev).sum()),lost_short=int((~hit&prev&~ev).sum()),new_short=int((hit&~prev&~ev).sum()),one_rank_sum=int((order[one]+1).sum()),affected_points=int((delta!=0).sum()),up_count=int((delta>0).sum()),down_count=int((delta<0).sum()),down_anom=int(y[delta<0].sum()),movement=int(abs(order-base_rank).sum()),change=float(abs(delta).sum())))
   for sm in ['NONE','Bi','CAP240']+(['F'] if arm in ['N0','M2'] else []):
    a=x if sm=='NONE' else pd.Series(x).ewm(span=max(1,len(x)//100),adjust=True).mean().to_numpy() if sm=='F' else hcurve(x,sm);dig=hashlib.sha256(a.astype('<f8').tobytes()).hexdigest();const=np.ptp(a)==0;z=np.zeros_like(a) if const else (a-a.min())/np.ptp(a);item=p/(dig+'.json')
    if dig not in seen:
     if item.exists():
      o=load(item);assert o['code']==sig and o['y']==jobs['truth'][k]
     else:
      metrics={};status='NO_CLASS';fault='';start=time.monotonic()
      if 0<int(y.sum())<len(y):
       status='OK'
       try:metrics={key:float(v) for key,v in get_metrics(z,y,slidingWindow=w,pred=None,version='opt',thre=250).items()}
       except Exception as e:
        fault=type(e).__name__;status='PARTIAL_NATIVE';roc,pr=generate_curve(y,z,w,'opt',250)[-2:];prec,rec,_=precision_recall_curve(y,z);metrics={'VUS-PR':float(pr),'VUS-ROC':float(roc),'AUC-PR':auc(rec,prec),'AUC-ROC':roc_auc_score(y,z)}
       metrics['AP']=float(average_precision_score(y,z));metrics['full']=float(fastvus.vus_pr(z,y,w,len(y)));metrics['check']=abs(float(fastvus.vus_pr(z,y,w))-metrics['VUS-PR']);assert metrics['check']<=1e-9
      o=dict(code=sig,y=jobs['truth'][k],seconds=time.monotonic()-start,metrics={a:b if np.isfinite(b) else None for a,b in metrics.items()},status=status,error=fault);save(item,o)
     seen[dig]=o
    o=seen[dig];records.append(dict(arm=arm,smooth=sm,constant=int(const),hash=dig,w=w,T=len(y),status=o['status'],error=o['error'],**o['metrics']))
 write(p,dict(files=records,rank_changes=moves),sig,t);return k
if __name__=='__main__':
 order=sorted(jobs['truth'],key=lambda k:-(P('inputs')/(k+'.npz')).stat().st_size)
 with get_context('fork').Pool(int(os.environ.get('NCPU','4')),maxtasksperchild=8) as pool:
  for j,k in enumerate(pool.imap_unordered(run,order),1):print(j,k,time.time())
 save('out/rank.json',dict(code=sig,time=time.time(),files={k:sha(P('rank')/k/'result.json.gz') for k in order}));print('DONE rank',len(order))
