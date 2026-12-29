"""Bind the public replica's numeric order back to the private roster on the host."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import *

S0="f0bbf60ab8097029c83e2eca58201737447b7b4054108950b09af7d8736566a9"
ADD="458d0e53803aa07a3008ff0ae5838f88afb1056a538f6fc5932a4a6d6a465851"

def validate(i):
    name=f'{i:04}'
    signal=keys[i]
    k=by_signal[signal]
    d=rows[k]
    h=book["files"][name]
    r=load(root/(name+".json"),h)
    assert r["pin"]==book["pin"] and r["signal"]==signal and r["n"]==d["n"]
    old=load(OLD/"g21"/(k+".json"),d["gpu"])
    assert old["parent"]==signal and old["out"]==d["energy"]
    z=arrays(root/(name+".npz"),r["output"])
    assert set(z)=={f"{p}{w}" for p in ("energy","signed","second","t") for w in s.GLOBAL}
    count=repeat=images=diff=0
    err=0.
    with np.load(OLD/"g21"/(k+".npz"),allow_pickle=False) as source:
        for w in s.GLOBAL:
            frames=source[f"t{w}"]
            e=source[f"w{w}_l4"]
            assert digest(e)==old["log"]["bank"][str(w)]["4"]
            assert np.array_equal(frames,bg.axes(r["n"],w)[0])
            total=(len(frames)+31)//32
            reps={0,total//2,total-1}
            batches=sorted(reps) if mode=="probe" else list(range(total))
            assert len(r["blocks"][str(w)])==len(batches)
            t=z[f"t{w}"]
            assert t.dtype==np.int64 and np.array_equal(t,np.concatenate([frames[32*j:32*j+32] for j in batches]))
            for p in ("energy","signed","second"):
                a=z[f"{p}{w}"]
                assert a.shape==(len(t),15,30) and a.dtype==np.float32 and np.isfinite(a).all()
            for l,j in enumerate(batches):
                v=r["blocks"][str(w)][l]
                parent=old["log"][str(w)]["blocks"][j]
                assert all(v[f]==parent[f] for f in ("axis","real","pad"))
                assert v["repeat"]==(j in reps) and v["full"]==(j in reps and i in (0,426,851))
                images+=int(v["image"]!=parent["image"])
                for field,tag in (("energy","energy"),("signed","main"),("second","second")):
                    assert digest(z[f"{field}{w}"][32*l:32*l+32])==v[tag]
                count+=1
                repeat+=int(v["repeat"])
            delta=np.abs(z[f"energy{w}"]-e[np.searchsorted(frames,t)])
            err=max(err,float(delta.max()))
            diff+=int(np.count_nonzero(delta))
    return dict(name=name,receipt=h,output=r["output"],batches=count,repeat=repeat,
                images_different=images,max_abs=err,different=diff,vram=r["vram"],cpu=r["cpu"],wall=r["wall"])

def run(stage,pin,workers):
    global mode,root,rows,book,keys,by_signal
    env()
    assert stage in ("probe","bank")
    mode=stage
    cfg=frozen(S0)
    add=load(H/"device22.json",ADD)
    assert add["s0"]==S0 and all(sha(H/p)==h for p,h in add["code"].items())
    root=H/("peer_"+stage)
    book=load(root/"done.json",pin)
    recipe=load(root/"recipe.json",book["pin"])
    assert recipe["device"]==add["peer"] and recipe["mode"]==mode and recipe["inputs"]==add["inputs"]
    assert recipe["archive"]==add["archives"] and recipe["s0"]==S0 and recipe["seeds"]==[2207,2209]
    assert recipe["code"]=={k:add["code"][k] for k in ("signed22.py","public22.py")}|{"background22.py":add["prototype"]}
    assert recipe["add"]==(ADD if mode=="probe" else sha(H/"probe_ok.json"))
    rows=roster(cfg)
    by_signal={d["signal"]:k for k,d in rows.items()}
    lengths={d["signal"]:d["n"] for d in rows.values()}
    assert digest(encode(lengths))==recipe["inputs"]
    keys=sorted(lengths,key=lambda k:(-lengths[k],k))
    assert digest(encode(keys))==recipe["order"]
    ids=[0,426,851] if mode=="probe" else list(range(852))
    assert set(book["files"])=={f"{i:04}" for i in ids}
    dest="validate_"+mode
    (H/dest).mkdir(exist_ok=True)
    restrict([Path(__file__).resolve(),root,H/dest,OLD/"g21"],[OLD/"historical",OLD/"geometry",OLD/"render"])
    proof=batch(dest,pin,ids,workers,validate,False)
    data=load(H/dest/"done.json",proof)["files"]
    metric={f:sum(v[f] for v in data.values()) for f in ("batches","repeat","images_different","different")}
    metric.update(max_abs=max(v["max_abs"] for v in data.values()))
    print("CROSS",metric,flush=True)
    assert metric["max_abs"]<=add["limit"]
    assert not metric["images_different"]
    mapping={k:data[str(i)] for i in ids for k,d in rows.items() if d["signal"]==keys[i]}
    if mode=="bank":
        assert set(mapping)==set(rows) and metric["batches"]==46575
    print("ACCEPT",write(H/dest/"accepted.json",dict(add=ADD,proof=proof,book=pin,utc=time.time(),
                    code=sha(__file__),metrics=metric,files=mapping)))

if __name__=="__main__":run(*sys.argv[1:])
