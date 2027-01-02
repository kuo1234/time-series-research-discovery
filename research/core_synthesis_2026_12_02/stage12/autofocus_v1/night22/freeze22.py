"""S0 binds the supplied algorithms, the full blinded roster and the decision contract."""
import sys,subprocess as sp
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import *

def lock(revision):
    env()
    p22="2bf9bd8925f76c1657a59b78bd552e59382165bbcc8d87cd819bf1046a0f554d"
    parent=load(H/"P22.json",p22)
    assert sha(H/"blind/index.json")==parent["index"]
    assert sha(OLD/"run_record_v1/FINAL.sha256")==ARCHIVE
    assert sha(R/"plan2/night22_plan_v1.zip")==ZIP
    assert sha(H/"preflight22.py")==parent["code"]
    repo=P/"night22_source"
    git=lambda *args:sp.check_output(["git","-C",repo,*args],text=True).strip()
    assert git("rev-parse","HEAD")==revision and not git("status","--porcelain")
    assert git("merge-base",revision,REV)==REV
    src=next((repo/"research").glob("*/stage12/autofocus_v1/night22"))
    code={p.name:sha(p) for p in src.iterdir() if p.is_file()}
    assert all(sha(H/k)==v for k,v in code.items())
    proto={f.name:sha(f) for f in PLAN.iterdir() if f.is_file()}
    assert len(proto)==16 and all(sha(src.parent/PLAN.name/k)==v for k,v in proto.items())
    cfg=load(OLD/"public2/audit.json",AUDIT)
    assert all(sha(OLD/f)==v for f,v in cfg["code"].items())
    suffix=["","_TAIL","_240","_960","_NO_SHORT","_16","_256","_WRONG","_RANDOM","_REDRAW"]
    arms=[a+t for a in ("R22","S22") for t in suffix]+["S22_2209"]
    recipe=dict(plan=REV,zip=ZIP,revision=revision,prior=PARENT,audit=AUDIT,archive=ARCHIVE,
                prototype=proto,code=code,p22=p22,**{k:parent[k] for k in
                ("index","render","books","keys","sample","tuning","d0")},
                device=cfg["devices"][0],evaluator=cfg["evaluator"],cpu=cfg["cpu"],
                ranking=arms,base=["J14","M2","R_FLOOR","P21","T21"],primary=["R22","S22"],
                controls=["O","L0","L1","L2","LC1","L3a","L3b","E4","E4_HASH","V","ink","early","random",
                          "L1_old","L2_old","no_peak","no_q95","near","two"],
                joint="LC1",transfer=["O","W22","fifth","random"],
                random=dict(signed=[2207,2209],refs=2208,visual=22061,windows=22062,
                            context=22063,fixtures=[22000,22599],statistics=[16,10000,2]),
                max_workers=[12,24,20],reserve=2,gpu="GB10 real; RTX3070 synthetic only",utc=time.time())
    print("S0",write(H/"freeze.json",recipe),recipe["utc"])

if __name__=="__main__":lock(*sys.argv[1:])
