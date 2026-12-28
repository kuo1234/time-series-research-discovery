"""Label-free check of tie changes introduced by the native float64 normalization."""
import sys,os
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from isolated19 import isolate,b
np=b.np


def measure(x):
    u=b.scene.mid(x)
    assert x.dtype==u.dtype==np.float64
    order=np.argsort(x,kind="stable")
    assert np.array_equal(order,np.argsort(u,kind="stable"))
    raw,rank=x[order],u[order]
    equal=np.diff(raw)==0
    assert np.array_equal(equal,np.diff(rank)==0)
    def normalize(v):
        return (v-v.min())/np.ptp(v) if np.ptp(v) else np.zeros_like(v)
    y,z=normalize(raw),normalize(rank)
    tied=np.diff(y)==0
    assert np.all(tied[equal]) and np.array_equal(equal,np.diff(z)==0)
    merged=tied&~equal
    subtracted=(np.diff(raw-raw.min())==0)&~equal
    ulps=np.diff(raw)[merged]/np.abs(np.spacing(raw[:-1][merged]))
    ids=np.linspace(0,len(x)-1,250).astype(int)
    # Equal stable order makes the start of each >= suffix a complete mask check.
    differences=np.searchsorted(y,y[::-1][ids])!=np.searchsorted(z,z[::-1][ids])
    return dict(files=1,points=len(x),constant=int(np.ptp(x)==0),thresholds=250,
                threshold_changes=int(differences.sum()),raw_ties=int(equal.sum()),normalized_ties=int(tied.sum()),
                subtract_merges=int(subtracted.sum()),one_ulp=int((ulps==1).sum()),affected=int(merged.any()))


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    pin=sys.argv[1]
    isolate()
    cfg=b.config(pin)
    totals=Counter()
    for k,d in cfg["inputs"].items():
        totals.update(measure(b.inputs(k,d)))
    assert totals["files"]==870 and totals["threshold_changes"]==0
    out=b.H/"curves"/"control19.json"
    print("CONTROL",b.seal(out,dict(s0=pin,counts=totals)),dict(totals))
