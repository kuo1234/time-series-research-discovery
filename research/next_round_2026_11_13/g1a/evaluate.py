"""Evaluation only: labels never passed to detector fit or score."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def metrics(calibration,score,labels):
    calibration,score,labels=map(np.asarray,(calibration,score,labels))
    if not np.isfinite(calibration).all() or not np.isfinite(score).all(): raise ValueError('nonfinite scores')
    if set(np.unique(labels))!={0,1} or len(score)!=len(labels): raise ValueError('binary labeled evaluation required')
    threshold=float(np.quantile(calibration,.99,method='linear'))
    alarm=score>threshold
    return dict(auroc=float(roc_auc_score(labels,score)),ap=float(average_precision_score(labels,score)),
                threshold=threshold,fpr=float(alarm[labels==0].mean()),tpr=float(alarm[labels==1].mean()),constant_score=bool(np.ptp(score)==0))

def contrast(d):
    d=np.asarray(d,float)
    rng=np.random.default_rng(20261113)
    draws=d[rng.integers(len(d),size=(5000,len(d)))].mean(1)
    lo,hi=np.quantile(draws,[.05/6,1-.05/6])
    return dict(mean=float(d.mean()),ci98_333=[float(lo),float(hi)],increment=bool(d.mean()>=.02 and lo>0))
