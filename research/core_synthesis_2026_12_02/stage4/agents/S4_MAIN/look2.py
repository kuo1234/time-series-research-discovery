import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, sys
sys.path.insert(0,'.'); import lab
d=pd.read_csv('e5_deva_sample.csv'); d=d[~d.family.str.startswith('UCR')].copy()
d['dA']=d['PW12|AUC_PR']-d['X12|AUC_PR']
pick=list(d.sort_values('dA').series[:5])+list(d.sort_values('dA').series[-3:])
fig,axs=plt.subplots(len(pick),1,figsize=(16,2.6*len(pick)))
for ax,s in zip(axs,pick):
    x,y,tr=lab.load_tsbad(s); r=d[d.series==s].iloc[0]
    X=np.load(lab.CACHE/f"e5_{s[:40]}_X12.npy"); P=np.load(lab.CACHE/f"e5_{s[:40]}_PW12.npy")
    t=np.arange(len(x)); ax.plot(t,(x-x.min())/(np.ptp(x)+1e-9),'k',lw=.5)
    ax.plot(t,(X-X.min())/(np.ptp(X)+1e-9)*.5-0.6,'b',lw=.6); ax.plot(t,(P-P.min())/(np.ptp(P)+1e-9)*.5-1.2,'g',lw=.6)
    idx=np.where(y>0)[0]
    for a in idx[::max(1,len(idx)//200)]: ax.axvline(a,color='r',alpha=.05)
    ax.set_title(f"{s} AUCPR X12={r['X12|AUC_PR']:.2f} PW12={r['PW12|AUC_PR']:.2f} (blue=X12, green=PW12)",fontsize=8)
plt.tight_layout(); plt.savefig('nonucr_contrast.png',dpi=55)
