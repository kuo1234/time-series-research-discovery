"""Private CPU replay from sealed, pre-rank distances. Does not run the model."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from run_gpu import g, now, save, SEEDS
from lock_gpu import checked

def ranks(x):
    values,ix,counts = np.unique(x,return_inverse=True,return_counts=True)
    assert np.isfinite(values).all()
    return ((np.cumsum(counts)-(counts-1)/2)/x.size)[ix].reshape(x.shape)

def verify_record(raw,result):
    assert raw.shape==(2,4,3,2877) and np.all(raw[1]==raw[0,0])
    assert hashlib.sha256(raw.tobytes()).hexdigest()==result["raw"]
    for label,t in (("full",0),("trim",3)):
        a = raw[:,:,:,t:2877-t]
        r = np.apply_along_axis(ranks,3,a)
        l4 = r[0,:,0]
        shifted = [v[(np.arange(len(v))-i)%len(v)] for i,v in enumerate(l4)]
        def median(x):
            ordered = np.sort(x,axis=0)
            return (ordered[1]+ordered[2])/2
        curves = dict(G16=median(l4),phase_mean=sum(l4)/4,zero=l4[0],
                      wrong_offset=median(shifted),L8=median(r[0,:,1]),
                      L12=median(r[0,:,2]),redraw=median(r[1,:,0]))
        assert set(curves)==set(result[label])
        for arm,v in curves.items():
            s = int(v[30:-30].argmax())
            p = s+int(v[s:s+61].argmax())
            left=right=p
            while left and v[left-1]==v[p]:
                left-=1
            while right+1<len(v) and v[right+1]==v[p]:
                right+=1
            def second(sep):
                return max((i for i in range(s,s+61) if abs(i-p)>=sep),key=v.__getitem__)+t+3
            assert result[label][arm]==dict(start=s+t+3,point=p+t+3,strength=v[p],width=right-left+1,
                                            extra1=second(1),extra3=second(3))

def audit(work,stage,pin):
    path = work/(stage+".json")
    assert g.digest(path)==pin
    data = json.loads(path.read_text())
    start,wall,cpu = now(),time.perf_counter(),time.process_time()
    total = 0
    for name in (("smoke","dev") if stage=="dev" else ("holdout",)):
        records = checked(work,name,data[name])
        for seed in SEEDS[name]:
            for k,*_ in g.fixtures(seed):
                key = str(k)
                raw = np.load(work/name/(hashlib.sha256(key.encode()).hexdigest()+".npy"))
                verify_record(raw,records[key])
                total+=1
    result = dict(start=start,end=now(),cases=total,wall=time.perf_counter()-wall,
                  cpu=time.process_time()-cpu,stage=stage,pin=pin)
    print(result,save(work/(stage+"_audit.json"),result))

if __name__=="__main__":
    audit(Path(sys.argv[1]),*sys.argv[2:])
