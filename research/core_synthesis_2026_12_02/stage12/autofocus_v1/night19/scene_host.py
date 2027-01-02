"""Receive GPU work from the opposite end of the frozen file order, without labels."""
import io,json,os,sys,time,fcntl
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind19 import H,LAYERS,config,axes,read,seal,sha,digest,np,scene,g,features


def ask(**q):
    print(json.dumps(q),flush=True)


def receive():
    line=sys.stdin.buffer.readline(200000)
    assert line.endswith(b"\n")
    r=json.loads(line)
    n=r.pop("bytes")
    assert 0<=n<500_000_000
    payload=sys.stdin.buffer.read(n)
    assert len(payload)==n and digest(payload)==r.pop("hash")
    return r,payload


def get(d,test):
    job=dict(input=d["x"],n=d["n"],test=test)
    ask(**job)
    r,data=receive()
    assert r["job"]==job
    with np.load(io.BytesIO(data),allow_pickle=False) as f:
        assert len(f.files)==4*len(list(axes(d["n"])))
        for w,t in axes(d["n"]):
            if test:
                t=t[:32]
            z=r["scales"][str(w)]
            assert z["axis"]==digest(t) and np.array_equal(f[f"t{w}"],t)
            assert z["count"]==len(t) and len(z["images"])==(len(t)+31)//32
            assert z["raster"]==digest("".join(z["images"]).encode())
            for l in LAYERS:
                v=f[f"w{w}_l{l}"]
                assert v.shape==(len(t),896) and v.dtype==np.float32 and np.isfinite(v).all()
                assert digest(v)==z["cls"][str(l)]
    return r,data


def calibration(pin,cfg):
    checks=[]
    for k in cfg["smoke"]:
        path=H/"receipts"/(k+".json")
        d=cfg["inputs"][k]
        old=features(k,d,pin,sha(path))
        scales=read(path,sha(path))["scales"]
        r,data=get(d,True)
        with np.load(io.BytesIO(data),allow_pickle=False) as f:
            for w,t in axes(d["n"]):
                same=scales[str(w)]["images"][0]==r["scales"][str(w)]["images"][0]
                for l in LAYERS:
                    a=old[l][w][:32].astype(float)
                    b=f[f"w{w}_l{l}"].astype(float)
                    def unit(v):
                        return v/np.linalg.norm(v,axis=1,keepdims=True)
                    def ranks(v):
                        return scene.mid(scene.transitions(scene.states(unit(v)))[0])
                    checks.append(dict(width=w,layer=l,pixels_equal=same,frames=len(a),
                        max_abs=float(np.abs(a-b).max()),cos_error=float(abs(1-(unit(a)*unit(b)).sum(1)).max()),
                        rank_changes=int((ranks(a)!=ranks(b)).sum()),centers=len(a)-4))
    print("CHECK",len(checks),"matching pixel batches",sum(c["pixels_equal"] for c in checks)//3,
          "max abs",max(c["max_abs"] for c in checks),"cos",max(c["cos_error"] for c in checks),
          "rank changes",sum(c["rank_changes"] for c in checks),file=sys.stderr,flush=True)
    return checks


def run(mode,pin,start_index):
    cfg=config(pin)
    items=cfg["inputs"]
    order=cfg["smoke"]+sorted(items.keys()-set(cfg["smoke"]),key=lambda k:(-items[k]["n"],k))
    hello,empty=receive()
    files={k:cfg[k] for k in ("engine","weights","frame")}
    code={p.name:sha(p) for p in (H/"gpu19.py",H/"blind19.py",Path(g.__file__),Path(scene.__file__),H/"scene_peer.py")}
    assert hello==dict(code=code,files=files,signals=852,
        archives="a7f826abab4ca3939156a96660436a916fbeeab576ce25e39ccc5235c91635eb") and not empty
    ask(code=code,files=files,sample=items[order[0]]["x"])
    env,empty=receive()
    assert "RTX 3070" in env["device"] and not empty
    info=dict(s0=pin,env=env,host=sha(__file__),**hello)
    if mode=="probe":
        checks=calibration(pin,cfg)
        print("PROBE",seal(H/"peer_probe.json",dict(info,checks=checks)),file=sys.stderr)
        return
    assert mode=="run" and not (H/"gpu.json").exists()
    probe=read(H/"peer_probe.json",sys.argv[4])
    assert all(probe[k]==info[k] for k in info if k!="env")
    assert all(probe["env"][k]==env[k] for k in env if k!="check")
    assert len(probe["checks"])==12
    assert all(r["pixels_equal"] and r["max_abs"]<1e-3 and r["cos_error"]<1e-8 and not r["rank_changes"]
               for r in probe["checks"])
    begin=int(start_index)
    assert 50<=begin<870
    work=defaultdict(list)
    for k in reversed(order[begin:]):
        work[items[k]["x"]].append(k)
    sizes=[sum(len(t) for _,t in axes(items[k]["n"])) for k in order]
    plan=seal(H/"peer_plan.json",dict(info,probe=sys.argv[4],begin=begin,guard=20000,keys=order[begin:]))
    print("PEER PLAN",plan,len(work),870-begin,sum(sizes[begin:]),file=sys.stderr,flush=True)
    start=time.time()
    done={}
    peak=0
    front=0
    for signal,keys in work.items():
        while front<870 and (H/"receipts"/(order[front]+".json")).exists():
            front+=1
        if sum(sizes[front:min(order.index(k) for k in keys)])<20000:
            break
        assert not (H/"gpu.json").exists()
        assert all(not (H/"receipts"/(k+".json")).exists() for k in keys)
        r,data=get(items[keys[0]],False)
        peak=max(peak,r["peak"])
        for j,k in enumerate(keys):
            d=items[k]
            assert d["x"]==signal and d["n"]==items[keys[0]]["n"]
            path=H/"frames"/(k+".npz")
            assert not path.exists()
            if j:
                os.link(H/"frames"/(keys[0]+".npz"),path)
                for v in r["scales"].values():
                    v["seconds"]=0.
            else:
                with path.open("xb") as out:
                    out.write(data)
            assert sha(path)==digest(data)
            done[k]=seal(H/"receipts"/(k+".json"),dict(s0=pin,key=k,input=d,scales=r["scales"],
                output=digest(data),peer=plan,reused=keys[0] if j else None))
            features(k,d,pin,done[k])
        if len(done)%100==0:
            print("PEER FILES",len(done),round(time.time()-start,2),file=sys.stderr,flush=True)
    record=seal(H/"peer_done.json",dict(plan=plan,start=start,utc=time.time(),peak=peak,files=done))
    print("PEER DONE",record,len(done),file=sys.stderr)


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    with (H/"peer_gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(*sys.argv[1:4])
