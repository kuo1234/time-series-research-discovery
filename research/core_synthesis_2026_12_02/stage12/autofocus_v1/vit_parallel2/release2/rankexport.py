from base import *
metrics='AUC-PR AUC-ROC VUS-PR VUS-ROC Standard-F1 PA-F1 Event-based-F1 R-based-F1 Affiliation-F AP full check'
ac='arm smooth alpha tp fp fn tp11 fp11 fn11 points normal active shortC longC oneC shortP longP oneP'
rc='arm budget retained new lost new_anom lost_anom far fragments long_missed lost_short new_short one_rank_sum affected_points up_count down_count down_anom movement change'
def export(s):
 w=Writer(root/('rank'+s));seen=read(s,'rank');a,b=sealed(s);checks=collections.Counter();err=0.;cost=0;quick=load(A/(s+'_quick.json')) if s!='DEV2' else None
 for j,k in enumerate(sorted(seen,key=lambda k:key(s,k))):
  if not j%50:cool()
  t,sec=result(seen[k]);sec='NA_MASK_TIMER' if isinstance(sec,list) else sec;cost+=int(isinstance(sec,str));uid=key(s,k);y,_=truth(s,k,a);ev=intervals(y);N=len(ev);short=sum(b-a<=60 for a,b in ev);one=sum(b-a==1 for a,b in ev);has=0<int(y.sum())<len(y);p=B/s/'pred'/k;assert sha(p/'seal.json')==b['files'][k] and sha(p/'scores.npz')==load(p/'seal.json')['files']['scores.npz'];metricsOK={};names=set()
  for r in t['files']:
   arm=r['arm'];sm=r['smooth'];names.add(arm);assert (arm,sm) not in metricsOK;metricsOK[arm,sm]=1;checks[r['status']]+=1;assert r['status']==('OK' if has else 'NO_CLASS')
   if has:
    assert all(np.isfinite(r[n]) for n in metrics.split()) and abs(r['check'])<=1e-9;err=max(err,r['check'])
    if quick is not None and sm=='NONE' and arm in ('M2','R','W2_L4'):
     u=quick[k][arm];assert max(abs(r['VUS-PR']-u[0]),abs(r['AP']-u[1]))<=1e-9
   w.add('rank/rank','arm smooth constant curve_id w T status error '+metrics,s,uid,arm,sm,r['constant'],anon(uid,r['hash']),r['w'],r['T'],r['status'],r['error'] or 'NONE',*[r.get(n,'NA') for n in metrics.split()])
  for i,r in enumerate(t['rank_changes']):w.add('rank/rank_changes','level '+rc,s,uid,['half','B','all'][i%3],*[r[n] for n in rc.split()])
  by=collections.defaultdict(list)
  for r in t['alarms']:by[r['arm'],r['smooth']].append(r)
  longs=np.array([(a,b) for a,b in ev if b-a>60],int).reshape(-1,2);v=load(p/'seal.json');assert len(names)==v['arms']
  with np.load(p/'scores.npz') as z:
   for arm in sorted(names):
    x=z[arm]
    for sm in ['Bi','CAP240']:
     h=hcurve(x,sm) if len(longs) else None
     for r in by[arm,sm]:
      frag=0
      if len(longs):
       mask=top(h,r['points']) if r['alpha'].startswith('K_') else h>thresh(h,r['alpha']);assert mask.sum()==r['points'];st=np.flatnonzero(mask[1:]&~mask[:-1])+1;left,right=longs.T;frag=int(np.count_nonzero(np.searchsorted(st,right)-np.searchsorted(st,left,'right')+mask[left]>1))
      w.add('alarm/alarms',ac+' N short single long T negatives all_miss long_frag',s,uid,*[r[n] for n in ac.split()],N,short,one,N-short,len(y),len(y)-int(y.sum()),int(N>0 and N==r['fn']),frag)
  w.add('stats/timing','predict_seconds rank_wall_seconds arms',s,uid,v['seconds'],sec,len(names))
 assert checks==load(O/f'{s}_rank_audit.json')['counts'];w.close();print(s,checks,err,cost,flush=True);return w.folder
if __name__=='__main__':
 with get_context('fork').Pool(4) as pool:dirs=pool.map(export,stages)
 dump(root/'rankCounts.json',merge(dirs))
