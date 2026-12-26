from core import *
from scipy.signal import detrend
import tarfile
verify_old();sig=lock('prepare',['prepare.py']);root=Path(os.environ['TSB_SRC'])/'Datasets/File_List';lists={};hashes={}
for name in ['','-Eva','-Eva-Full','-Tuning']:
 f=root/('TSB-AD-U'+name+'.csv');lists[name]=list(pd.read_csv(f).file_name);hashes[f.name]=sha(f)
all0,e,full,tune=lists.values();assert list(map(len,lists.values()))==[870,350,822,48] and set(e)<set(full) and not set(tune)&set(full) and set(tune)|set(full)==set(all0)
old=pd.read_csv(M/'roster.csv').set_index('file').key.to_dict();assert set(old)==set(e)
meta=pd.read_csv(U.parent/'meta/U_all.csv',usecols=['file','T','overlap_paper11','dataset']).set_index('file');rows=[];checks={};sz=350
for f in sorted(e,key=old.get)+[f for f in all0 if f in full and f not in old]+[f for f in all0 if f in tune]:
 if f in old:k=old[f]
 else:sz+=1;k='u%04d'%sz
 a=meta.loc[f];x=pd.read_csv(U/f,usecols=[0]).iloc[:,0].dropna().to_numpy(dtype='<f8');T=len(x);assert T==int(a['T']) and np.isfinite(x).all() and T>=1000
 row=dict(key=k,file=f,T=T,source=a.dataset,overlap=int(a.overlap_paper11),scope='old' if f in old else 'tune' if f in tune else 'extra',input_sha=ah(x,'<f8'));rows.append(row)
 if f not in old or k in ['u0039','u0051']:
  z=detrend(x);z=(z-z.min())/np.ptp(z) if np.ptp(z)>0 else np.zeros_like(z);p=P/'signals'/(k+'.npy');np.save(p,z);checks[k]=dict(T=T,sha=sha(p))
r=pd.DataFrame(rows);assert len(r)==r.key.nunique()==870 and r['T'].sum()==33768217 and r.input_sha.nunique()==852;assert r.groupby('scope').overlap.sum().to_dict()==dict(old=71,extra=224,tune=14)
r.to_csv(P/'list.csv',index=False);save(P/'signals/jobs.json',checks)
with tarfile.open(P/'input.tar','w') as t:t.add(P/'signals',arcname='signals')
save(O/'roster.json',dict(time=stamp(),code=sig,list_sha=sha(P/'list.csv'),jobs=sha(P/'signals/jobs.json'),upstream=hashes,archive=sha(P/'input.tar')));print('READY',len(checks),stamp())
