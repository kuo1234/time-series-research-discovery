
import os, sys, shutil, subprocess, json, hashlib, numpy as np, pandas as pd, pathlib
W=pathlib.Path(sys.argv[1]).resolve(); REAL=pathlib.Path(sys.argv[2]); S=W/'smoke'; shutil.rmtree(S, ignore_errors=True); RUN=S/'RUN'
for p in ['VLM4TS/data/raw','e_confirm/VLM4TS/data/raw','e_confirm/data/raw','e_confirm_scripts','mmd_tokens_w240/A3','mmd_tokens_w240/NABDEV','mmd_tokens_w240/NABU']: (RUN/p).mkdir(parents=True)
shutil.copytree(REAL/'VLM4TS/src', RUN/'VLM4TS/src'); shutil.copytree(REAL/'e_confirm/VLM4TS/src', RUN/'e_confirm/VLM4TS/src')
shutil.copy(REAL/'e_confirm_scripts/g1_pilot_metrics.py', RUN/'e_confirm_scripts')
shutil.copy(REAL/'e_confirm_scripts/ec_sets.py', RUN/'e_confirm_scripts/ec_sets.py')
rng=np.random.default_rng(1)
def mk(d, names, T):
    for f in names:
        t=np.arange(T); x=np.sin(t/20)+0.1*rng.standard_normal(T); x[T//2:T//2+15]+=3
        pd.DataFrame({'timestamp':t,'value':x}).to_csv(d/f'{f}.csv',index=False)
    return names
d1=RUN/'VLM4TS/data/raw'; a3=mk(d1,['A3Benchmark-TS1','A3Benchmark-TS2'],1680); nd=mk(d1,['art_1'],1000)
pd.DataFrame([['YAHOOA3',str(a3)],['artificialWithAnomaly',str(nd)],['realAdExchange','[]']]).to_csv(d1/'datasets_multivariate.csv',header=False,index=False)
pd.DataFrame({'signal':a3+nd,'events':['[[840, 855]]']*2+['[[500, 515]]']}).to_csv(d1/'anomalies.csv',index=False)
for d2 in [RUN/'e_confirm/data/raw', RUN/'e_confirm/VLM4TS/data/raw']:
    rng=np.random.default_rng(2); nu=mk(d2,['tw_1'],1200)
    pd.DataFrame([['realAWSCloudwatch','[]'],['realTraffic','[]'],['realTweets',str(nu)],['YAHOOA4','[]']]).to_csv(d2/'datasets_multivariate.csv',header=False,index=False)
    pd.DataFrame({'signal':nu,'events':['[[600, 615]]']}).to_csv(d2/'anomalies.csv',index=False)
def render(base, D):
    r=subprocess.run([sys.executable,'preprocess.py','--dataset_name',D,'--data_dir',str(base/'data/raw')+'/','--results_base_dir',str(base/'results')+'/'],cwd=base/'src/preprocessing',capture_output=True,text=True)
    print(D, r.returncode, r.stderr[-300:])
for D in ['YAHOOA3','artificialWithAnomaly']: render(RUN/'VLM4TS', D)
render(RUN/'e_confirm/VLM4TS','realTweets')
RR=S/'rr'
for a,b in [('VLM4TS','VLM4TS'),('e_confirm/VLM4TS','EC')]:
    (RR/b/'data').mkdir(parents=True); shutil.copytree(RUN/a/'src', RR/b/'src'); shutil.copytree(RUN/a/'data/raw', RR/b/'data/raw')
    for q in (RR/b).rglob('anomalies.csv'): q.unlink()
for D in ['YAHOOA3','artificialWithAnomaly']: render(RR/'VLM4TS', D)
render(RR/'EC','realTweets')
pp=RR/'EC/results/realTweets/tw_1/tw_1_line_img.npy'; a=np.load(pp); a[0,0,0,0]=0.5; np.save(pp,a)   # NAB mismatch -> exclusion path
# tokens + FIXED via an independent M0 path (mm_score logic, CPU)
sys.path.insert(0, str(RUN/'VLM4TS/src')); os.chdir(RUN/'VLM4TS/src')
import torch, torch.nn.functional as F
import models.model_utils as mu
from models.clip_vision import multi_scale_aggregation
from models.model_utils import patch_scale
MASK=patch_scale(image_size=(240,240)); man={}
def member(mask):
    m=mask.T.long(); A=torch.zeros(225,m.shape[0],dtype=torch.bool)
    for r in range(m.shape[0]): A[m[r],r]=True
    return A
def hf(sim,A):
    inv=1.0/sim.double(); num=A.sum(1).double(); den=torch.where(A.unsqueeze(0),inv.unsqueeze(1),torch.zeros((),dtype=torch.float64)).sum(-1); return (num/den).view(-1,15,15)
def medref(Z):
    n=Z.shape[0]; zq=F.normalize(Z,dim=-1); mem=F.normalize(torch.median(Z,dim=0).values,dim=-1)
    return torch.stack([0.5*(1.0-zq[i]@mem.T).min(dim=1).values for i in range(n)])
for G,ds,f,base,sp in [('A3','YAHOOA3','A3Benchmark-TS1','VLM4TS','e_align_20261027/scores/A3_w240'),('A3','YAHOOA3','A3Benchmark-TS2','VLM4TS','e_align_20261027/scores/A3_w240'),
                       ('NABDEV','artificialWithAnomaly','art_1','VLM4TS','e_align_20261027/scores/NAB_w240'),('NABU','realTweets','tw_1','e_confirm/VLM4TS','e_confirm/out/scores/NABU')]:
    n=np.load(RUN/base/'results'/ds/f/f'{f}_line_img.npy').shape[0]
    P=torch.randn(n,225,896,generator=torch.Generator().manual_seed(len(f)))
    P[:, :, :8] += 3.0
    tp=RUN/'mmd_tokens_w240'/G/f'{f}.pt'; torch.save(P,tp); man[f'{G}/{f}']=hashlib.sha256(tp.read_bytes()).hexdigest()
    L,M,Lm,Mm=multi_scale_aggregation(P,16,MASK); sc={'L':medref(L),'M':medref(M),'P':medref(P)}
    fz=torch.nan_to_num((hf(sc['L'],member(Lm))+hf(sc['M'],member(Mm))+sc['P'].reshape(-1,15,15))/3.0,nan=0.0,posinf=0.0,neginf=0.0)
    maps=F.interpolate(fz.unsqueeze(1),size=(240,240),mode='bilinear').squeeze(1).numpy()
    (RUN/sp).mkdir(parents=True,exist_ok=True); np.savez(RUN/sp/f'{f}.npz',FIXED=mu.stitch_anomaly_maps(maps,4,0.25))
json.dump(man,open(S/'token_manifest.json','w'),indent=1); print('built',len(man))
