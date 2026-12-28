"""Post-open SSH dispatcher. No cross-platform cache writes, no input files on peers."""
import ast,fcntl,hashlib,io,json,math,os,subprocess,sys,time,zipfile
from concurrent.futures import ThreadPoolExecutor
from threading import Semaphore
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer17 import PINS,OPEN,NEW,digest

H=Path(__file__).resolve().parent
B=H.parent/"night16_all870"
CODE="1f9e198c89cacf5d15c59ae2e172dab5bb3135e60a8a0b911df6dd4535c7e2eb"
FIELDS=set("AP AUC-PR AUC-ROC VUS-PR VUS-ROC Standard-F1 PA-F1 Event-based-F1 R-based-F1 Affiliation-F full check".split())
START=Semaphore(6)


def read(path,pin):
    b=path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==pin
    return json.loads(b)


def roster():
    opening=read(H/"opened.json",OPEN)
    cfg=read(H/"freeze_public.json",opening["public"])
    assert cfg["utc"]<=opening["announcement"]<opening["utc"] and digest(H/"peer17.py")==CODE
    lanes={a:read(H/a/"sealed.json",r["sealed"])["files"] for a,r in cfg["lanes"].items()}
    ledger=read(B/"public_ledger.json",cfg["prior"])
    orig=read(H.parent/"night16/rank_pub_ledger.json",ledger["u350"])
    op=read(B/"opened.json",ledger["pin"])
    jobs=read(B/"jobs.json","a1be8e695956ec8be1b2d9d825c23e2778eaa86ab6a88ce3db6750fd60fe06d6")
    reg=read(B/"registry.json",jobs["registry"])
    truth=read(H.parent/"vit_parallel2/out/REAL_opened.json",op["truth"])["truth"]
    owners=[set(read(H.parent/f"vit_parallel4/private/REAL/jobs/{i}/manifest.json",h)["truth"].values()) for i,h in enumerate(PINS)]
    out={}
    for k,d in op["files"].items():
        j=d["u350"]
        old=(read(H.parent/f"night16/native/{j}.json",orig["files"][j]) if j else
             read(B/f"native/{k}.json",ledger["native"][k]))["data"]
        t=truth[reg[k]["key"]]
        assert set(old)==set(cfg["arms"][:-7]) and cfg["arms"][-7:]==NEW
        out[k]=dict(n=reg[k]["n"],truth=t,rank=lanes["rank"][k],loc=lanes["loc"][k],
            old={a:old[a] for a in cfg["arms"][:-7]},owners=[i for i,v in enumerate(owners) if t in v])
    assert len(out)==870 and all(d["owners"] for d in out.values())
    return out


def connect(i):
    host,slots=(("lab",24),("lab2",20))[i]
    cmd=("cd vit_parallel4 && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
         "NUMEXPR_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES='' "
         f"python3 -I post/budget.py 1 {slots} ionice -c3 nice -n 18 ../s12-tsb-env/venv/bin/python "
         f"-IBu ../night17_score/peer17.py {i} {CODE}")
    p=subprocess.Popen(["ssh","-qT","-oBatchMode=yes","-oServerAliveInterval=20",host,cmd],
                       stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    for line in p.stdout:
        if line.strip()==b"READY17 "+CODE.encode():
            return p
    raise RuntimeError("peer unavailable")


def score(p,k,d,i):
    start=time.monotonic()
    pred=d["rank"]["pred"]
    blob=(H/"rank"/(k+".npz")).read_bytes()
    assert hashlib.sha256(blob).hexdigest()==pred
    data={}
    known={}
    for a,r in d["old"].items():
        h=r["curve"]
        data[a]=dict(r,state="legacy",independent="shared" if h in known else "legacy")
        known[h]=data[a]
    req=dict(open=OPEN,pred=pred,n=d["n"],truth=d["truth"],bytes=len(blob),known=sorted(known))
    p.stdin.write(json.dumps(req).encode()+b"\n"+blob)
    p.stdin.flush()
    line=p.stdout.readline()
    assert line.startswith(b"RESULT17 ")
    reply=json.loads(line[9:])
    assert reply["req"]==req
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for a in NEW:
            b=z.read(a+".npy")
            assert b[:8]==b"\x93NUMPY\x01\x00"
            offset=10+int.from_bytes(b[8:10],"little")
            assert ast.literal_eval(b[10:offset].decode())==dict(descr="<f8",fortran_order=False,shape=(d["n"],))
            h=hashlib.sha256(b[offset:]).hexdigest()
            if h in known:
                r=dict(known[h],state="HIT",independent="shared")
            else:
                r=reply["result"].pop(h)
                known[h]=r
            v=r["metrics"]
            assert r["curve"]==h and set(v)==FIELDS and all(math.isfinite(t) for t in v.values())
            assert max(r["errors"])<=1e-9 and abs(r["opt"]-v["VUS-PR"])<=1e-9
            data[a]=r
    assert not reply["result"]
    return dict(pin=OPEN,key=k,job="native",truth=d["truth"],rank=d["rank"],loc=d["loc"],data=data,
                seconds=time.monotonic()-start,peer=i,environment=reply["env"],peer_code=CODE)


def worker(i,smoke):
    with START:
        p=connect(i)
    total=0
    try:
        for k in order:
            d=items[k]
            if i not in d["owners"]:
                continue
            path=H/"native"/(k+".json")
            if smoke:
                if not path.exists():
                    continue
                original=json.loads(path.read_bytes())
                if "peer" in original:
                    continue
                result=score(p,k,d,i)
                diffs=[]
                for a in NEW:
                    x,y=result["data"][a],original["data"][a]
                    assert x["curve"]==y["curve"]
                    diffs.append(abs(x["opt"]-y["opt"]))
                    diffs.extend(abs(x["metrics"][f]-y["metrics"][f]) for f in FIELDS)
                assert max(diffs)<=1e-9
                print("SMOKE",i,len(diffs),max(diffs),flush=True)
                return 1
            if path.exists():
                continue
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    continue
                result=score(p,k,d,i)
                tmp=path.with_suffix(".peer.tmp")
                with tmp.open("x") as f:
                    json.dump(result,f,allow_nan=False,separators=(",",":"))
                os.link(tmp,path)
                tmp.unlink()
                total+=1
        assert not smoke
        return total
    finally:
        p.stdin.close()
        p.wait()


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    items=roster()
    smoke=sys.argv[1]=="smoke"
    order=sorted(items,key=lambda k:(items[k]["n"],k),reverse=not smoke)
    if not smoke:
        assert sys.argv[1]=="run" and digest(H/"peercheck.log")==sys.argv[2]
        assert "DONE [1, 1]" in (H/"peercheck.log").read_text()
    pools={"initial":[0,1]*12,"expand":[0,1]*8+[0]*4,"full":[0,1]*20+[0]*4}
    pool=[0,1] if smoke else pools[sys.argv[3] if len(sys.argv)>3 else "initial"]
    with ThreadPoolExecutor(len(pool)) as executor:
        print("DONE",list(executor.map(lambda i:worker(i,smoke),pool)))
