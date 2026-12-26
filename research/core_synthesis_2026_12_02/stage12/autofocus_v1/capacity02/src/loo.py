"""Paired leave-one-source-out: verify both estimators before exporting four minima."""
from pathlib import Path
import os,math,json,hashlib,sys
if not __debug__:raise RuntimeError('assertions required')
def verify(v,groups,count,ref):
    assert len(groups)==count and set(groups)=={g for g,a,b in v} and all(math.isfinite(a+b) for g,a,b in v)
    assert len(set(groups))==count
    total=math.fsum(a-b for g,a,b in v);d={}
    for h in groups:
        part=[(a,b) for g,a,b in v if g!=h];n=len(part);assert 0<n<len(v)
        x=100*(math.fsum(a for a,b in part)/n-math.fsum(b for a,b in part)/n)
        y=100*(total-math.fsum(a-b for g,a,b in v if g==h))/n
        assert abs(x-y)<1e-11;d[h]=[x,y]
    low=min(x for x,y in d.values());assert abs(low-ref)<1e-11
    return low,d
