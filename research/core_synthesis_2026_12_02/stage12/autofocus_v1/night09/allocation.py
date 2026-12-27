"""Per-series long-first policies. A1 is a sealed historical comparator only."""
import numpy as np
from dynamic import propose, _strength, _select

MASKS=('A2','A3','A4')
B=('B1','B2','B3','B4')

def allocate(x):
    out=propose(x);assert set(out)==set(B)
    n=len(x['d']);anchors=list(out['B1'][0]);inside=np.zeros(n,bool)
    for p in anchors:inside[p-30:p+31]=True
    # Third strongest of four (3/4 consensus), identical across policies before masking.
    evidence=np.stack([_strength(x[k]) for k in ('d','fine','local','ink')]);evidence[-1,x['ink']<=0]=0
    short=np.sort(evidence,axis=0)[1]
    for tag,factor in zip(MASKS,(0.,.5,1.)):
        adjusted=np.where(inside,short*factor,short)
        picks=_select(adjusted[2:-2],2,3.,5,anchors)
        assert not (set(picks)&set(anchors))
        if tag=='A2':assert not any(inside[p] for p in picks)
        out[tag]=(anchors.copy(),picks)
    for mode,(longs,shorts) in out.items():
        assert len(set(longs+shorts))==len(longs)+len(shorts)
        assert all(30<=c<n-30 for c in longs) and all(2<=c<n-2 for c in shorts)
        assert all(b-a>=61 for a,b in zip(sorted(longs),sorted(longs)[1:]))
        if mode in MASKS:assert longs==anchors
    return out
