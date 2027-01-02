"""S0 addendum: allow the final receipt to read the executing module for its SHA."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joint22 as j
from common22 import R,H,load,write,sha,time,frozen,restrict,env

def run(pin,workers):
    env()
    cfg=frozen(pin)
    old=R/"joint1_failure.sha256"
    assert sha(old)=="c2db9dfe03d4848f7b0ac98ad2093017a8caf04d96268972e6a021d202203d7c"
    entries=old.read_text().splitlines()
    assert len(entries)==2614
    for line in entries:
        h,name=line.split()
        assert sha(H/name)==h
    source=Path(j.generate.__code__.co_filename).resolve()
    assert source==H/"joint22.py" and sha(source)==cfg["code"][source.name]
    out=R/"joint2_addendum.json"
    print("ADD",write(out,dict(pin=pin,utc=time.time(),code=sha(__file__),read=sha(source),old=sha(old))))
    def allow_self(paths,denied):
        restrict([*paths,source],denied)
        assert sha(source)==cfg["code"][source.name]
    j.restrict=allow_self
    j.run(pin,workers)

if __name__=="__main__":run(*sys.argv[1:])
