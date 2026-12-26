"""Isolate old VEC350 labels. Never train, rerank, or access new keys."""
from core import *
from scipy.ndimage import distance_transform_edt
from multiprocessing import get_context
verify_old();sig=lock('m3',['m3.py']);ps=load(V/'out/pred_seal.json');ro=pd.read_csv('../m2_n0_cpu_v1/out/roster.csv').set_index('key');orig=pd.read_csv(M/'roster.csv').set_index('key');assert set(ps['files'])==set(ro.index)==set(orig.index) and len(ro)==350
maps={l[66:]:l[:64] for l in (M.parent/'eva_export/maps.sha256').read_text().splitlines()}
def top(x,n):
 z=np.zeros(len(x),bool);z[np.argsort(-x,kind='stable')[:n]]=1;return z
def run(k):
 j=V/'private/curves'/(k+'.json');assert sha(j)==ps['files'][k];t=load(j);assert sha(j.with_suffix('.npz'))==t['private_sha'];dig={q['arm']:q['score_sha'] for q in t['rows'] if q['rep']==0}
 with np.load(j.with_suffix('.npz')) as z:d,v,x=[z[dig[h]] for h in ['M2','VEC','W60']]
 T=len(d);cs=[]
 for w in ([480,240] if T>=2640 else [240]):
  f=orig.at[k,'file'];p=M/'maps'/str(w)/(f+'.npz');assert sha(p)==maps[str(p.relative_to(M))];cs.append(rd.curve(M/'maps',f,w))
 cs.append(x);assert np.array_equal(rd.fuse(cs),d)
 with np.load(Path(os.environ['U_WORK'])/'private/bundles/U350'/(k+'.npz')) as z:y=z['y'].astype(bool)
 assert ah(y,'i1')==ro.at[k,'label_sha256'] and y.any();gap=distance_transform_edt(~y);results=[]
 for name,n in [('top1',max(1,T//100)),('budget',int(t['B']))]:
  support=sum(top(c,n).astype(int) for c in cs);base=top(d,n);vec=top(v,n)
  for arm,m in [('M2',base),('VEC',vec),('enter',vec&~base),('leave',base&~vec),('M2_only_one_scale',base&(support==1)),('M2_multiple',base&(support>=2)),('M2_none',base&(support==0)),('M2_no_fine',base&~top(x,n)),('M2_boosted',base&(v>d))]:
   results.append(dict(key=k,source=ro.at[k,'source'],overlap=ro.at[k,'overlap'],scope=name,arm=arm,selected=m.sum(),truth=(m&y).sum(),near4=(m&(gap>0)&(gap<=4)).sum(),near60=(m&(gap>4)&(gap<=60)).sum(),far=(m&(gap>60)).sum()))
 return results
if __name__=='__main__':
 with get_context('fork').Pool(8) as pool:rows=pool.map(run,sorted(ro.index),chunksize=1)
 a=pd.DataFrame([v for g in rows for v in g]);assert (a.selected==a.truth+a.near4+a.near60+a.far).all();a.to_csv(O/'m3.csv.gz',index=False);fields=['selected','truth','near4','near60','far'];b=a.groupby(['scope','arm'])[fields].sum();print(b.to_string());b.to_csv(O/'m3_totals.csv');a.groupby(['source','scope','arm'])[fields].sum().to_csv(O/'m3_sources.csv');save(O/'m3_seal.json',dict(time=stamp(),old=sha(V/'out/score_seal.json'),code=sig,outputs={n:sha(O/n) for n in ['m3.csv.gz','m3_totals.csv','m3_sources.csv']}));print('DONE m3',stamp())
