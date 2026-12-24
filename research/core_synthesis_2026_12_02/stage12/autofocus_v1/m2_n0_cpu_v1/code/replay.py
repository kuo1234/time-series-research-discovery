from base import *
from multiprocessing import Pool
from TSB_AD.evaluation.basic_metrics import generate_curve
from TSB_AD.utils.slidingWindows import find_length_rank
import csv,gzip,traceback

def checked():
 seal=read(O/'pred_seal.json');assert seal['freeze']==digest(O/'freeze.json') and seal['receipts']==digest(O/'receipts.csv')
 for n,h in read(O/'freeze.json')['code'].items():assert digest(Path('code')/n)==h
 assert len(seal['files'])==350
 for k,h in seal['files'].items():assert digest(P/(k+'.npz'))==h,k
 return digest(O/'pred_seal.json')
def cached(path,m,s,w,k):
 with gzip.open(path,'rt') as g:
  a,=[row for row in csv.DictReader(g) if row['metric']=='VUS-PR' and row['direction']==s and row.get('arm',row.get('method'))==m]
 assert a['key']==k and int(a['w'])==w and a['status']=='OK'
 return float(a['value'])
def align():
 r=frame(M/'roster.csv',index_col='key').sort_index();u=frame(U/'private/roster_private.csv',index_col='key').sort_index();w=frame(E/'windows.csv',index_col='file').w
 a=frame(M/'scores_official.csv',index_col=0);v=frame(V/'tables/vus_per_file.csv.gz');c=frame(S/'tables/vus_per_file.csv',index_col='key');assert len(a)==a.index.nunique()==350
 assert r.index.equals(u.index) and r.file.equals(u.file) and r['T'].equals(u['T']) and r.ds.equals(u.dataset) and r.overlap.equals(u.overlap)
 assert r.ds.nunique()==23 and r[r.overlap==0].ds.nunique()==21 and r[r.overlap==1].ds.value_counts().to_dict()==spec['input']['excluded_for_U279']
 v=v[(v.metric=='VUS-PR')&v.arm.isin(['N0','B0'])];assert (v.status=='OK').all() and len(v)==2100
 vv=v.pivot(index='key',columns=['arm','direction'],values='value');t=[]
 for k,row in u.iterrows():
  f=row.file;assert row.w==w[f] and row.dataset==c.loc[k,'group'] and row['T']==c.loc[k,'T'] and row.overlap==c.loc[k,'overlap']
  d=dict(key=k,source=row.dataset,T=row['T'],w=row.w,overlap=row.overlap,M2=a.loc[f,'AF'],B0_new=a.loc[f,'B0'])
  for m,n in [('N0','N0'),('B0_old','B0')]:
   for s in dirs:
    old='none' if s=='NONE' else s;name=k+'__'+n+'__'+old+'.csv.gz'
    if s=='CAP240':p=S/'scores'/name;val=c.loc[k,n+'_CAP240']
    else:
     val=vv.loc[k,(n,old)];p=V/'scores'/name if n!='N0' or s=='NONE' else U/'scores/U350'/(k+'.csv.gz')
    assert abs(cached(p,n,old,row.w,k)-val)<1e-9,(k,n,s)
    d[m if s=='NONE' else m+'_'+s]=val
  assert abs(d['B0_old']-r.loc[k,'B0_sealed'])<=1e-9,k;t.append(d)
 table=pd.DataFrame(t).set_index('key');table.to_csv(O/'historical.csv');return table,u

def one(job):
 f,k,T=job;dest=P/(k+'.rank.json')
 try:
  if dest.exists() and read(dest)['seal']==token:return k
  u=roster.loc[k];df=frame_csv=pd.read_csv(raw/f);df=df.dropna();x=np.ascontiguousarray(df.iloc[:,0],dtype='<f8');y=df.Label.to_numpy();assert set(y)<={0,1};y=y.astype('int8');w=int(find_length_rank(x.reshape(-1,1),rank=1))
  assert len(frame_csv)==u.T_raw and len(y)==T and sha(x.tobytes())==u.input_sha256 and sha(df.index.to_numpy('<i8').tobytes())==u.kept_sha256 and digest(raw/f)==u.file_sha256 and w==u.w
  path=S/'pred'/(k+'.npz');assert digest(path)==caps[k]
  rows=[]
  with np.load(P/(k+'.npz')) as z,np.load(U/'private/bundles/U350'/(k+'.npz')) as b,np.load(V/'pred'/(k+'.npz')) as old,np.load(path) as cap:
   assert np.array_equal(b['y'],y) and int(b['w'])==w
   for m in methods:
    for s in dirs:
     nm=m+'_'+s;h=z[nm];v=None;source='official_replay';replay=None
     if m in ['N0','B0_old']:
      n='B0' if m=='B0_old' else m
      if s=='CAP240':ref,tag=cap,n+'__CAP240';source='T02'
      elif n=='N0' and s!='NONE':ref,tag=b,'N0__0__'+s;source='U'
      else:ref,tag=old,n+'__'+('none' if s=='NONE' else s);source='T01'
      assert np.array_equal(h,ref['H__'+tag]),nm
      for a in alphas:assert np.array_equal(z[nm+'_'+a+'0'],ref['S__'+tag+'__'+a]),(nm,a)
     elif s=='NONE':source='M'
     if m in ['N0','B0_old'] or s=='NONE':v=float(hist.loc[k,m if s=='NONE' else nm])
     if v is None or (s=='NONE' and m in ['N0','M2']):
      if s=='CAP240' and T//100<=240:replay=rows[-1]['vus'];source='identical_Bi'
      else:
       q=(h-h.min())/np.ptp(h) if np.ptp(h) else h*0
       replay=float(generate_curve(y.astype(int),q,w,'opt',250)[-1])
     err=abs(v-replay) if v is not None and replay is not None else None
     rows.append(dict(key=k,method=m,smooth=s,T=T,w=w,source=u.dataset,overlap=int(u.overlap),span=1 if s=='NONE' else min(max(1,T//100),240 if s=='CAP240' else T),historical=v,replay=replay,abs_diff=err,vus=v if replay is None else replay,cache=source,status='OK' if err is None or err<=1e-9 else 'MISMATCH'))
  write(dest,dict(seal=token,rows=rows,y_sha256=sha(y.tobytes())));return k
 except Exception:
  (P/(k+'.err')).write_text(traceback.format_exc());return 'ERROR '+k
if __name__=='__main__':
 start=stamp();seal=checked();hist,roster=align();caps=read(E.parent/'public_dev1/smooth_cap_v1/SEAL_pred.json')['files'];token=sha((seal+digest(__file__)+digest(O/'historical.csv')).encode());write(O/'replay_freeze.json',dict(start=start,token=token,code=digest(__file__),sealed=stamp()));print('checked',stamp(),flush=True)
 with Pool(10) as pool:
  for k in pool.imap_unordered(one,inputs()):print(k,flush=True)
 rows=[];ys=[]
 for k in roster.index:
  v=read(P/(k+'.rank.json'));assert v['seal']==token;rows.extend(v['rows']);ys.append(v['y_sha256'])
 d=pd.DataFrame(rows);d.to_csv(O/'direct_per_file.csv',index=False);assert len(d)==5600 and not d.duplicated(['key','method','smooth']).any() and (d.status=='OK').all()
 r=roster[['order','dataset','T_raw','T','dropped','w','overlap','input_sha256','file_sha256','kept_sha256']].rename(columns={'dataset':'source'});r['label_sha256']=ys;r['raw_group']=pd.factorize(r.input_sha256)[0];r['file_match']='OK';r.to_csv(O/'roster.csv');print('DONE',stamp())
