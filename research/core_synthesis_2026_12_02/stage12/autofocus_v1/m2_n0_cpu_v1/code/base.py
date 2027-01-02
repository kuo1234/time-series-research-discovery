from pathlib import Path
import os,sys,json,time,hashlib,subprocess,datetime
import numpy as np,pandas as pd
import nf
assert os.environ['CUDA_VISIBLE_DEVICES']==''
V,S,M,E,U,Tsrc,raw=[Path(os.environ[k]) for k in ('V','S','M','E','U_WORK','TSB_SRC','U_DATA')]
P=Path('private'); O=Path('out'); spec=json.loads(Path('protocol.json').read_text()); methods=['N0','M2','B0_new','B0_old']; dirs=spec['readout']['directions']; alphas=spec['readout']['alpha_order']
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(Path(p).read_bytes())
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,data):
 q=p.with_suffix('.tmp'); q.write_text(json.dumps(data,sort_keys=True,allow_nan=False));os.replace(q,p)
def read(p):return json.loads(p.read_text())
def frame(p,**kw):return pd.read_csv(p,float_precision='round_trip',**kw)
def inputs():
 r=frame(M/'roster.csv',usecols=['file','key','T']);assert len(r)==r.file.nunique()==r.key.nunique()==350 and set(r.key)=={f'u{i:04d}' for i in range(1,351)}
 return list(r.sort_values('T',ascending=False).itertuples(index=False,name=None))
def curves(f,k,T):
 with np.load(M/'curves'/(f+'.npz')) as z,np.load(V/'pred'/(k+'.npz')) as v:
  data=[v['H__N0__none'],z['AF'],z['B0'],v['H__B0__none']]
 assert all(x.shape==(T,) and np.isfinite(x).all() for x in data)
 return dict(zip(methods,[x.astype('float64') for x in data]))
def smooth(d,s):
 if s=='NONE':return d.copy()
 n=max(1,len(d)//100);n=min(n,240) if s=='CAP240' else n
 def ew(x):return pd.Series(x).ewm(span=n,adjust=True).mean().to_numpy()
 return ew(d) if s=='F' else (ew(d)+ew(d[::-1])[::-1])/2
def peak(ab,d):return [(a,b,nf.peak(d,a,b)) for a,b in ab]
def combine(g,d):
 ab=[]
 for a,b,_ in g:
  if ab and a-ab[-1][1]<240:ab[-1]=(ab[-1][0],b)
  else:ab.append((a,b))
 return peak(ab,d)
def matched(h,d,n):
 m=np.zeros(len(d),bool);m[np.argsort(-h,kind='stable')[:n]]=True
 return peak(nf.runs(m),d)
def pred(job):
 f,k,T=job;data=curves(f,k,T);o={};rec=[];path=P/(k+'.npz')
 for s in dirs:
  for m,d in data.items():
   h=smooth(d,s);assert np.isfinite(h).all()
   if s=='CAP240' and T//100<=240:assert np.array_equal(h,o[m+'_Bi'])
   nm=m+'_'+s;o[nm]=h;fixed=nf.alarms_from(h,d,list(map(float,alphas)))
   if m=='N0':K=sum(b-a for a,b,_ in fixed[.1][1])
   for a in alphas+['K']:
    if a=='K':
     q=None;g=matched(h,d,K);assert sum(b-a for a,b,_ in g)==K
     if m=='N0':assert g==fixed[.1][1]
    else:q,g=fixed[float(a)]
    for merged in range(1 if a=='K' else 2):
     seg=combine(g,d) if merged else g;mask=np.zeros(T,np.int8)
     for l,r,p in seg:assert 0<=l<=p<r<=T;mask[l:r]=1
     arr=np.array(seg,dtype='<i8').reshape(-1,3);o[nm+'_'+a+str(merged)]=arr
     rec.append([k,m,s,a,merged,q,K if a=='K' else None,int(h.min()==h.max()),sha(d.tobytes()),sha(h.tobytes()),sha(mask.tobytes()),sha(arr[:,:2].tobytes()),sha(arr[:,2].tobytes())])
 tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**o);os.replace(tmp,path);return k,digest(path),rec
