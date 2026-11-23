import numpy as np
WIDTHS=(1,4,16,64)
def pairs(seed):
    rng=np.random.default_rng(seed); phase=rng.uniform(-np.pi,np.pi,2)
    t=np.arange(240)
    base=np.sin(2*np.pi*t/60+phase[0])+.3*np.sin(2*np.pi*t/20+phase[1])
    variants={}
    for width in WIDTHS:
        bump=np.ones(1) if width==1 else np.hanning(width+2)[1:-1]
        bump=.5*bump/bump.max()
        x=base.copy(); start=120-width//2; x[start:start+width]+=bump
        variants[width]=x
    return base,variants
