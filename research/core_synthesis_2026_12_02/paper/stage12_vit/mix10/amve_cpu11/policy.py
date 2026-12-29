"""Unsupervised score geometry. No root, truth, source or scenario in the policy."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vision import (np,POS,B,DIST,VALLEY,NEAR,CONTEXT,STEP,WIDTH,SHORT,REGION,SHAPE,CUT,COUNT)

LINKS=("none","gap","region","ridge","soft","either")
READS=("raw","edge","area","joint","both","shape")
RISKS=(1,5,20)
NEG=-1e6


def probe(noise,z):
    ceiling=np.array([CUT[i] for i in range(3)])
    base=z[:,0,B]-ceiling[noise]
    return base>0,base


def veto(z,kind):
    if kind=="none":
        return z[:,:,POS]<0
    if kind=="gap":
        return z[:,:,DIST]<=180
    if kind=="region":
        return z[:,:,REGION]>0
    if kind=="ridge":
        return z[:,:,VALLEY]>=.34
    if kind=="soft":
        return (z[:,:,VALLEY]>=.18) & (z[:,:,NEAR]>=.25)
    assert kind=="either"
    return (z[:,:,REGION]>0)|(z[:,:,VALLEY]>=.25)


def evidence(z,kind):
    level=z[:,:,B]
    edge=z[:,:,STEP]
    area=np.log2(np.clip(z[:,:,WIDTH]/61,1,16))
    cue=z[:,:,CONTEXT]
    shape=z[:,:,SHAPE]
    if kind=="raw":
        return level
    if kind=="edge":
        return .45*level+.55*edge
    if kind=="area":
        return .3*level+.4*edge+.8*area
    if kind=="joint":
        return .2*level+.23*edge+2.3*cue
    if kind=="both":
        return np.minimum(.6*level+.4*edge,1.6+3.8*cue)+.23*area
    assert kind=="shape"
    return .15*level+.25*edge+2.2*shape+.35*area


def grid():
    for link in LINKS:
        for read in READS:
            for peak in (0,1):
                for risk in RISKS:
                    yield f"{link}.{read}.{peak}.{risk}"


def scores(z,link,read,peak):
    raw=evidence(z,read)
    score=np.where((z[:,:,POS]>=0)&~veto(z,link),raw,NEG)
    # A left-over peak has its own reference distribution. Calibrate it separately.
    score[:,-1]=np.where(peak & ~veto(z,link)[:,-1],z[:,-1,SHORT],NEG)
    return score


def threshold(sample,risk):
    n=len(sample)
    j=min(n,((n+1)*(1000-risk)+999)//1000)-1
    return round(float(np.partition(sample,j)[j]),8)


def calibrate(z):
    thresholds={}
    for link in LINKS:
        for read in READS:
            a=scores(z,link,read,1)
            for risk in RISKS:
                thresholds[f"{link}.{read}.{risk}"]=[threshold(a[:,:-1].max(1),risk),
                                                       threshold(a[:,-1],risk)]
    return thresholds


def table(z,tag,cuts):
    link,read,peak,risk=tag.split(".")
    values=scores(z,link,read,int(peak))
    loc,spike=cuts[f"{link}.{read}.{risk}"]
    values[:,:-1]=np.round(values[:,:-1],8)-loc
    values[:,-1]=np.round(values[:,-1],8)-spike
    values[:,-1]*=.85
    return values


def batches(count,seed=110013):
    # Exactly one unrelated version of each of 128 different roots per workload.
    n=count//64
    assert count%8192==0
    rng=np.random.default_rng(seed)
    roots=rng.permutation(n)
    ix=64*roots[:,None]+rng.permuted(np.tile(np.arange(64),(n,1)),axis=1)
    return ix.reshape(-1,128,64).transpose(0,2,1).reshape(-1,128)


def quota(baseline,batch):
    return baseline[batch].sum(1)


def top(score,batch,cap):
    v=score[batch]
    order=np.argsort(-v,kind="stable",axis=1)
    mask=np.arange(v.shape[1])[None,:]<cap[:,None]
    send=np.zeros(len(score),bool)
    send[np.take_along_axis(batch,order,axis=1)[mask]]=True
    return send


def allocate(values,batch,cap,force=False):
    best=values.argmax(1)
    merit=values[np.arange(len(values)),best]
    keep=top(merit,batch,cap)
    # Paid diagnostic includes non-positive margins. If every candidate is masked,
    # pay the original location instead. Report separately from abstaining rules.
    if not force:
        keep &= merit>0
    return np.where(keep,np.where(merit<=NEG/2,0,best),-1).astype(np.int8)


def ablate(z,noise,tag,cuts,batch):
    initial,margin=probe(noise,z)
    cap=quota(initial,batch)
    values=table(z,tag,cuts)
    low=values.max(1)>0
    first=values[:,0]>0
    def sent(use,choice=0):
        return np.where(use,choice,-1).astype(np.int8)
    actions={"BANK":sent(initial)}
    for link in LINKS:
        actions["drop_"+link]=sent(initial & ~veto(z,link)[:,0])
    actions["guard_first"]=sent(initial & first)
    actions["local"]=sent(initial & low,values.argmax(1))
    actions["first_transfer"]=allocate(values[:,:1],batch,cap)
    actions["standalone"]=sent(low,values.argmax(1))
    actions["paid"]=allocate(values,batch,cap,True)
    actions["chosen"]=allocate(values,batch,cap)
    actions["no_peak"]=allocate(values[:,:-1],batch,cap)
    # Keep accepted baseline positions first, then try same-file alternatives,
    # finally offer only genuinely unused seats to previously silent files.
    kept=initial & first
    local=initial & ~first & low
    reserved=kept|local
    places=cap-quota(reserved,batch)
    pick=values.argmax(1)
    send=top(np.where(initial,NEG,values.max(1)),batch,places) & ~initial & low
    actions["preserve_first"]=sent(reserved|send,np.where(kept,0,pick))
    # Same capped baseline supply, with the identity of donors randomized.
    rng=np.random.default_rng(110014)
    actions["random"]=sent(top(rng.random(len(z)),batch,cap))
    for read in READS:
        name=tag.split(".")
        name[1]=read
        actions["read_"+read]=allocate(table(z,".".join(name),cuts),batch,cap)
    for link in LINKS:
        name=tag.split(".")
        name[0]=link
        actions["link_"+link]=allocate(table(z,".".join(name),cuts),batch,cap)
    return actions
