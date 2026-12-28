"""Join the independently produced D20 details without changing the primary report or its seals."""
import sys,json,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_public import sha,load,check
from support20 import aggregate,env

H=Path(__file__).resolve().parent


def combine(name,pin,detail,support):
    assert Path(name).name==name and name.startswith("public")
    src=H/name
    dest=H/"public2"
    assert sha(src/"audit.json")==pin and sha(H/"detail.json")==detail
    a=json.loads((src/"audit.json").read_bytes())
    d=json.loads((H/"detail.json").read_bytes())
    assert d["s2"]==a["s2"] and all(d[k]==a["books"][k] for k in ("d_old","d_new"))
    assert d["code"]==sha(H/"detail20.py") and set(d["tables"])=={"anchors.csv","mechanism.csv"}
    assert not d["tables"].keys()&a["tables"].keys()
    aggregate(a,support)
    dest.mkdir()
    for root,files in ((src,a["tables"]),(H/"detail",d["tables"])):
        for k,h in files.items():
            assert Path(k).name==k and sha(root/k)==h
            shutil.copyfile(root/k,dest/k)
    a["tables"].update(d["tables"])
    extra="reference_overlap.csv"
    assert extra not in a["tables"]
    shutil.copyfile(H/"support"/extra,dest/extra)
    a["tables"][extra]=sha(dest/extra)
    a["code"].update({k:sha(H/k) for k in ("detail20.py","support20.py","combine20.py","run20.sh","finish20.py")})
    a.update(primary_report=pin,detail=detail,detail_cpu=d["cpu"])
    with (dest/"audit.json").open("x") as f:
        json.dump(a,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print("AUDIT",sha(dest/"audit.json"),flush=True)
    check(load(dest))


if __name__=="__main__":
    env()
    combine(*sys.argv[1:])
