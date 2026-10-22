"""Train-prefix-only numeric candidate controls for reviewed VLM4TS G0 v4."""
import numpy as np


def choose_lag(train, candidates=range(9)):
    """Select channel-0 -> channel-1 lag using only train, ties prefer smaller lag."""
    best=None
    for lag in candidates:
        source=train[:len(train)-lag or None,0]
        target=train[lag:,1]
        design=np.column_stack([source,np.ones(len(source))])
        beta=np.linalg.lstsq(design,target,rcond=None)[0]
        loss=float(np.mean((target-design@beta)**2))
        item=(loss,int(lag),beta)
        if best is None or item[:2]<best[:2]: best=item
    return best[1],best[2]


def calibrated_numeric_scores(train,calibration,test,window=224,stride=56,seed=0):
    med=np.median(train,axis=0)
    mad=1.4826*np.median(np.abs(train-med),axis=0)+1e-8
    lag,beta=choose_lag(train)
    shuffled=np.random.default_rng(seed+991).permutation(train[:len(train)-lag or None,0])
    target=train[lag:,1]
    beta_shuffled=np.linalg.lstsq(np.column_stack([shuffled,np.ones(len(shuffled))]),target,rcond=None)[0]
    def window_scores(data):
        starts=np.arange(0,len(data)-window+1,stride)
        uni=[];relation=[];sham=[]
        for start in starts:
            z=data[start:start+window]
            uni.append(float(np.max(np.mean(np.abs((z-med)/mad),axis=0))))
            src=z[:len(z)-lag or None,0]
            dst=z[lag:,1]
            relation.append(float(np.mean((dst-(beta[0]*src+beta[1]))**2)))
            sham.append(float(np.mean((dst-(beta_shuffled[0]*src+beta_shuffled[1]))**2)))
        return starts,{'B1':np.array(uni),'B2':np.array(relation),'B4':np.array(sham)}
    _,cal=window_scores(calibration)
    starts,raw=window_scores(test)
    def scale(values,ref):
        center=np.median(ref)
        return (values-center)/(1.4826*np.median(np.abs(ref-center))+1e-8)
    return starts,{key:scale(raw[key],cal[key]) for key in raw},{'selected_lag':lag,'beta':beta.tolist(),'shuffled_beta':beta_shuffled.tolist()}
