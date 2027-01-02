"""Host regression: reproduce perfect precision with a one-ULP AP overshoot."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rank19 import m,np
from tests19 import rejects
from sklearn.metrics import average_precision_score


if __name__=="__main__":
    assert __debug__
    y=np.r_[np.ones(9,dtype=int),0,0]
    x=m.normalized(np.arange(len(y),0,-1,dtype=float))
    ap=average_precision_score(y,x)
    assert ap==np.nextafter(1.,2.)
    v=dict.fromkeys(m.cache.native_keys,0.)
    v.update({"AP":ap,"AUC-PR":ap,"Standard-F1":.8,"VUS-PR":.9})
    rejects(m.validate,v,.9,.8,m.cache.native_keys)
    from rank19 import validate_metrics
    original=v.copy()
    assert max(validate_metrics(v,.9,.8,y,x))==ap-1 and v==original
    for key,z in (("AP",np.nextafter(ap,2.)),("AUC-PR",1.),("AP",np.nan),
                  ("VUS-PR",ap),("Standard-F1",ap),("check",1e-6)):
        rejects(validate_metrics,{**v,key:z},.9,.8,y,x)
    rejects(validate_metrics,v,.9,.8,y,x[::-1])
    rejects(validate_metrics,v,.9,.8,y,np.ones_like(x))
    rejects(validate_metrics,v,.8,.8,y,x)
    rejects(validate_metrics,v,.9,.7,y,x)
    print("PASS native AP boundary, unchanged metrics, 10 invalid cases rejected")
