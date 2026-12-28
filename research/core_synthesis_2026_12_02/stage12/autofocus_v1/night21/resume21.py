"""Pin the real-data transport supplement, then run only unfinished jobs after primary1."""
from pathlib import Path
import sys,os,re,time,json,hashlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from launch21 import H,done,pin,run

S0="a96818d4c5b90fecf36e07e6414dcf50cac41df2cc3f7862e9018c6c77f894b3"
PRIOR=dict(g21="a085ac5baa07c88a56341fe73dbd773d76b2a5625602ffa9e8ef36491835e6fa",
           base21="9a475819862354ab513e703f526dcce2458cf5d10f72a70dce4bb1875d7f2b3c",
           phase21="6dcfb377e4efe811a6ceec96768f00429d9ceb828e8e85fe14189bb3923dfd30",
           phase21_read="99db1e7e8a55e679c550912705751513c506d180a2807772cb2a1f14b9e084c7")
FAIL="84a32cc2942224c6dd55b2b4946c68fbaab22758ad9199483d160de5c898e34e"

def verify():
    assert __debug__ and pin(H/"freeze.json")==S0
    cfg=json.loads((H/"freeze.json").read_bytes())
    assert all(pin(H.parent/n)==h for n,h in cfg["code"].items())
    assert all(done(f)==h for f,h in PRIOR.items())
    assert pin(H/"run_record_v1/primary1_failure/SHA256SUMS")==FAIL
    return cfg

def supplement(revision):
    verify()
    assert re.fullmatch("[0-9a-f]{40}",revision)
    assert not any((H/f).exists() for f in ("S1.json","opened.json","supply","extra21","base21_read"))
    assert not list((H/"g21_read").iterdir())
    assert "KeyError: 'w60_4'" in (H/"archive_repro1.log").read_text()
    assert (H/"archive_contract1.log").read_text().strip().endswith("OK")
    code={f:pin(H/f) for f in ("archive21.py","resume21.py","test_archive21.py")}
    data=dict(s0=S0,prior=PRIOR,failure=FAIL,revision=revision,code=code,utc=time.time(),
              repro=pin(H/"archive_repro1.log"),test=pin(H/"archive_contract1.log"))
    blob=json.dumps(data,sort_keys=True,separators=(",",":")).encode()
    with (H/"transport.json").open("xb") as f:
        f.write(blob)
    print("TRANSPORT",hashlib.sha256(blob).hexdigest())

def resume(ext):
    cfg=verify()
    assert pin(H/"transport.json")==ext
    meta=json.loads((H/"transport.json").read_bytes())
    assert meta["prior"]==PRIOR and meta["s0"]==S0 and all(pin(H/n)==h for n,h in meta["code"].items())
    def read(f,n):
        run(f+"_read2",n,"archive21",f,done(f),ext,n)
        return done(f+"_read")
    with ThreadPoolExecutor(2) as pool:
        base=pool.submit(read,"base21",2)
        r=read("g21",10)
        run("supply",9,"pay21","supply",S0,cfg["geometry"],9,r)
        crop=pin(H/"supply/crops.json")
        assert json.loads((H/"supply/done.json").read_bytes())["crop"]==crop
        os.link(H/"supply/crops.json",H/"z1_crops.json")
        gpu=pool.submit(run,"extra21",0,"extract21","z1","extra21",S0,cfg["render"],crop)
        b=base.result()
        run("fixed",5,"pay21","fixed",S0,cfg["geometry"],5,r,b)
        gpu.result()
    z=read("extra21",8)
    run("transfer",6,"pay21","transfer",S0,cfg["geometry"],6,r,b,done("supply"),done("fixed"),z)
    print("PRIMARY COMPLETE",time.time(),done("transfer"))

if __name__=="__main__":
    {"seal":supplement,"resume":resume}[sys.argv[1]](sys.argv[2])
