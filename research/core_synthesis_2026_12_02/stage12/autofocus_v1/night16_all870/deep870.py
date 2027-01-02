"""Only missing W240/W480 deep visual maps. No registry, labels or evaluation."""
from pathlib import Path as P
import os
import sys
import time
import numpy as np
sys.path.insert(0,str(P(__file__).resolve().parent))
import gcache as g


def run(mode,pin,engine,weights):
    assert __debug__ and mode in ("smoke","full")
    os.umask(0o077)
    os.environ.update(NX_DEV="cuda",HF_HUB_OFFLINE="1",CUDA_CACHE_DISABLE="1")
    src = g.read("jobs.json",pin)
    jobs = src["jobs"]
    assert len(jobs)==520 and g.sha(g.__file__)=="b936a00618e674ff5eac15be8f510c159a2afeb3ab625a30a929f7f4338a2ee2"
    assert g.sha(P(engine)/"eng.py")=="e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee"
    assert g.sha(P(engine)/"frame.npy")=="276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9"
    assert g.sha(weights)=="f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"
    plan = g.seal(P("deep_plan.json"),dict(input=pin,code=g.sha(__file__),worker=g.sha(g.__file__),
                   engine=g.sha(P(engine)/"eng.py"),weights=g.sha(weights),counts=g.totals(jobs)))
    for folder in ("maps","receipts","parts"):
        P(folder).mkdir(exist_ok=True)
    chosen = src["smoke"] if mode=="smoke" else sorted(jobs,key=lambda k:jobs[k]["n"])
    assert not P("deep_seal.json").exists()
    start = time.time()
    g.setup(dict(engine=engine,weights=weights))
    done,bill = {},dict(w240=0,w480=0,restored=0)
    with g.torch.inference_mode():
        for k in chosen:
            t = jobs[k]
            h = g.completed(k,t["n"],plan)
            if h is None:
                path = P("normalized")/(k+".npy")
                assert g.sha(path)==t["hash"]
                z = np.load(path,allow_pickle=False)
                assert z.shape==(t["n"],)
                arrays = {w:g.long_map(z,int(w[1:]),k,plan,bill) for w in g.counts(len(z))}
                h = g.completed(k,len(z),plan,arrays)
            done[k] = h
            if len(done)%25==0:
                print(len(done),bill,flush=True)
    record = dict(start=start,end=time.time(),bill=bill,peak=g.torch.cuda.max_memory_allocated(),
                  torch=str(g.torch.__version__),device=g.torch.cuda.get_device_name())
    print(mode,len(done),record)
    assert g.sha(__file__)==g.read("deep_plan.json",plan)["code"]
    if mode=="full":
        assert done.keys()==jobs.keys() and not any(P("parts").iterdir())
        print("DEEP",g.seal(P("deep_seal.json"),dict(plan=plan,files=done,counts=g.totals(jobs),cost=record)))
    else:
        print("SMOKE",g.seal(P("deep_smoke.json"),dict(plan=plan,files=done,cost=record)))


if __name__=="__main__":
    run(*sys.argv[1:])
