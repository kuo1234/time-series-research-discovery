"""CLP-0 analysis per CLP0_PROTOCOL.md (+Amendment 1). Synthetic fixture only."""
import json,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
rng=np.random.default_rng(20261121)
fit=np.load('clp0/tokens_fit.npz'); ev=np.load('clp0/tokens_eval_gb10.npz')
idx=ev['idx']; WID=[1,4,16,64]
L=['F','B3','B6','B9']
fitX={k:fit[k].astype(np.float64) for k in L}; evX={k:ev[k].astype(np.float64) for k in L}
mu={k:fitX[k].mean(0) for k in L}                      # (225,896) per-position mean
fc={k:(fitX[k]-mu[k]) for k in L}; ec={k:(evX[k]-mu[k]) for k in L}
clean=np.array([i for i,(s,w) in enumerate(idx) if w==0]); bases=idx[clean,0]
alphas=np.logspace(-2,4,13)
def ridge_fit(X,Y,a):
    # X,Y: (n,896); closed-form via SVD
    U,S,Vt=np.linalg.svd(X,full_matrices=False)
    return Vt.T@np.diag(S/(S**2+a))@U.T@Y
def cv_alpha(Xi,Yi):   # Xi,Yi: (200,225,896) grouped by image; SVD per fold reused across alphas
    folds=np.arange(200)%5; sse={float(a):0. for a in alphas}; sst=0.
    for f in range(5):
        tr=folds!=f; te=~tr
        X=Xi[tr].reshape(-1,896); Y=Yi[tr].reshape(-1,896)
        U,S,Vt=np.linalg.svd(X,full_matrices=False); UtY=U.T@Y
        P0=Xi[te].reshape(-1,896)@Vt.T; T=Yi[te].reshape(-1,896); sst+=(T**2).sum()
        for a in alphas:
            P=P0@(np.diag(S/(S**2+a))@UtY); sse[float(a)]+=((T-P)**2).sum()
    res={a:1-sse[a]/sst for a in sse}
    a=max(res,key=res.get); return a,res[a],res
out={'Q1':{},'alpha':{}}
maps={}
for src,dst in [('F','B6'),('B6','F'),('B3','B6'),('B6','B9'),('B9','F')]:
    a,r2cv,_=cv_alpha(fc[src],fc[dst])
    W=ridge_fit(fc[src].reshape(-1,896),fc[dst].reshape(-1,896),a)
    Xe=ec[src][clean].reshape(-1,896); Ye=ec[dst][clean].reshape(-1,896)
    r2=1-((Ye-Xe@W)**2).sum()/(Ye**2).sum()
    sh=np.roll(clean,-1)   # layer-shuffle: other base same position
    Xs=ec[src][sh].reshape(-1,896); r2s=1-((Ye-Xs@W)**2).sum()/(Ye**2).sum()
    out['Q1'][f'{src}->{dst}']=dict(alpha=a,r2_cv_fit=r2cv,r2_eval_clean=float(r2),r2_layer_shuffle=float(r2s))
    maps[(src,dst)]=W
print(json.dumps(out['Q1'],indent=1),flush=True)
# ---- representations for B6
W=maps[('F','B6')]; r2fit=out['Q1']['F->B6']['r2_cv_fit']
C=fc['B6'].reshape(-1,896); _,S,Vt=np.linalg.svd(C,full_matrices=False)
ev_ratio=np.cumsum(S**2)/np.sum(S**2); k=int(np.searchsorted(ev_ratio,r2fit)+1)
Vk=Vt[:k].T
Q,_=np.linalg.qr(rng.standard_normal((896,896-k)))
def reps(i_list,f_override=None):
    """returns dict arm->(n,225,d) for image indices"""
    B6c=ec['B6'][i_list]; Fe=ec['F'][i_list] if f_override is None else ec['F'][f_override]
    R=B6c-(Fe.reshape(-1,896)@W).reshape(B6c.shape)
    return {'F':evX['F'][i_list],'Fc':ec['F'][i_list],'B6':evX['B6'][i_list],'B6c':B6c,'R':R,
            'PCA_res':B6c-(B6c.reshape(-1,896)@Vk@Vk.T).reshape(B6c.shape),'RP':(B6c.reshape(-1,896)@Q).reshape(*B6c.shape[:2],-1)}
def fitreps():
    B6c=fc['B6']; R=B6c-(fc['F'].reshape(-1,896)@W).reshape(B6c.shape)
    return {'F':fitX['F'],'Fc':fc['F'],'B6':fitX['B6'],'B6c':B6c,'R':R,
            'PCA_res':B6c-(B6c.reshape(-1,896)@Vk@Vk.T).reshape(B6c.shape),'RP':(B6c.reshape(-1,896)@Q).reshape(*B6c.shape[:2],-1)}
out['k_pca']=k; out['r2fit_used']=r2fit
# support tokens per (base,width)
imgs=np.load('probe/inputs.npz')['images']
def support_tokens(ci,pi):
    d=imgs[pi]-imgs[ci]; ch=np.any(d!=0,axis=(0,1)); col=ch.reshape(15,16).any(1)
    return np.where(np.tile(col,15))[0]   # token index = row*15+col
pert={w:np.array([i for i,(s,ww) in enumerate(idx) if ww==w]) for w in WID}
Rc=reps(clean); arms=list(Rc)
den={a:np.sqrt((Rc[a]-(0 if a in('F','B6') else 0)).reshape(-1,Rc[a].shape[-1]).__pow__(2).sum(1).mean()) for a in arms}
# for F,B6 raw arms use centered version for SNR denominators/deltas (delta is identical; denominator uses centered)
den['F']=den['Fc']; den['B6']=den['B6c']
out['Q2']={}
for w in WID:
    Rp=reps(pert[w]); snr={a:[] for a in arms}; mass={a:[] for a in arms}
    for j,(ci,pi) in enumerate(zip(clean,pert[w])):
        sup=support_tokens(ci,pi)
        for a in arms:
            D=Rp[a][j]-Rc[a][j]; n=np.linalg.norm(D,axis=1)
            snr[a].append(np.sqrt((n[sup]**2).mean())/den[a]); mass[a].append((n[sup]**2).sum()/(n**2).sum())
    out['Q2'][w]={a:dict(snr=float(np.mean(snr[a])),support_energy_frac=float(np.mean(mass[a]))) for a in arms}
print(json.dumps(out['Q2'],indent=1),flush=True)
# Q3 deployable kNN cosine k=3 to fit tokens at same position
FR=fitreps()
def knn_score(Xq,Xf):  # Xq (n,225,d), Xf (200,225,d)
    qn=Xq/np.linalg.norm(Xq,axis=-1,keepdims=True); fn=Xf/np.linalg.norm(Xf,axis=-1,keepdims=True)
    s=np.einsum('npd,mpd->npm',qn,fn); d=1-s; d.sort(-1); return d[...,:3].mean(-1)  # (n,225)
neg={a:knn_score(Rc[a],FR[a]).ravel() for a in arms}
# layer-shuffle residual arm
sh=np.roll(clean,-1)
Rcs=reps(clean,f_override=sh)['R']; neg['R_shuffle']=knn_score(Rcs,FR['R']).ravel()
out['Q3']={}
for w in WID:
    Rp=reps(pert[w]); Rps=reps(pert[w],f_override=sh)['R']
    pos={a:[] for a in arms+['R_shuffle']}
    sc={a:knn_score(Rp[a],FR[a]) for a in arms}; sc['R_shuffle']=knn_score(Rps,FR['R'])
    for j,(ci,pi) in enumerate(zip(clean,pert[w])):
        sup=support_tokens(ci,pi)
        for a in pos: pos[a].append(sc[a][j][sup])
    res={}
    for a in pos:
        p=np.concatenate(pos[a]); y=np.r_[np.ones(len(p)),np.zeros(len(neg[a]))]; s=np.r_[p,neg[a]]
        res[a]=dict(auroc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),n_pos=int(len(p)))
    out['Q3'][w]=res
print(json.dumps(out['Q3'],indent=1),flush=True)
# decisions
D1=out['Q1']['F->B6']['r2_eval_clean']<0.20
D2=all(out['Q2'][w]['R']['snr']<=1.10*max(out['Q2'][w][a]['snr'] for a in ['B6c','PCA_res','RP']) for w in (1,4))
D3=all(all(out['Q3'][w]['R'][m]-max(out['Q3'][w][a][m] for a in ['B6','B6c','PCA_res','RP'])<0.02 for m in ('auroc','ap')) for w in (1,4))
out['decision']=dict(D1_A_DEGENERATES_TO_B6=bool(D1),D2_NO_CROSSLAYER_ENRICHMENT=bool(D2),D3_NO_DETECTION_INCREMENT_ON_FIXTURE=bool(D3),
   verdict='MECHANISM_NOT_IDENTIFIABLE' if (D1 or D2 or D3) else 'MECHANISM_CUE_ONLY_GATE1_CANDIDATE')
print(out['decision'])
json.dump(out,open('clp0/clp0_results_gb10eval.json','w'),indent=1,default=float)
