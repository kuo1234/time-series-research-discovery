"""Trusted synthetic generator. Only anonymous, shuffled raster inputs leave this process."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,s,np,save,write,env,sha,digest
from phase21 import fixtures

def build(name,seeds,rng):
    root=H/name
    root.mkdir()
    items=[]
    for seed in seeds:
        cases=list(fixtures(int(seed)))
        assert len(cases)==21
        items.extend(cases)
    rng.shuffle(items)
    truth=[]
    pins={}
    for j in range(0,len(items),32):
        part=items[j:j+32]
        x=np.stack([a for _,a,_ in part])
        assert x.shape==(len(part),1440) and np.isfinite(x).all()
        k=f"{j//32:04}"
        pins[k]=dict(h=save(root/(k+".npz"),dict(x=x)),n=len(x))
        truth.extend(dict(key=key,spans=spans,shard=k,row=i,x=digest(v))
                     for i,(key,v,spans) in enumerate(part))
    assert len(set(tuple(t["key"]) for t in truth))==len(items)
    return dict(index=write(root/"index.json",pins),truth=write(H/(name+"_truth.json"),truth),
                shards=len(pins),files=len(items))

if __name__=="__main__":
    env()
    rng=np.random.Generator(np.random.PCG64(2104))
    seeds=rng.permutation(np.arange(21000,21600))
    info=dict(local=build("synth_local",seeds[:180],rng),peer=build("synth_peer",seeds[180:],rng),
              probe=build("synth_probe",[20999],rng),code=sha(__file__))
    print("FIXTURES",write(H/"fixtures.json",info),info)
