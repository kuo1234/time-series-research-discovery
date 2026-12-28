"""S0: lock both GPU lanes and all prediction, selection and payment rules."""
import sys,time,shutil,re,platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,P,PLAN,s,np,loc,sha,load,write,digest,encode,env
from setup21 import PLAN_ID,PLAN_SHA,PRIOR,AUDIT,ZIP
import scipy

HOST="c09547fd179dd31a5d16e083a20853d4a59272df281eeed638db2f0ade6dec82"
SYN="d5be2bdf9ab1440b230016ca489a5e8eb53809b2a4e2712cc81b9d02ec9d4cbe"
PEER="0384073bc6700f47fbb1242e97387708dcfff32dec597796434615b533162a2e"
RUNTIME="0533b77c8518fcffc8e5e5339cbbf5f6964b9be3fd317c3f3f8d3c91a17e38a9"
FILES="common21.py setup21.py test21.py device21.py gpu21.sh smoke21.py fixtures21.py extract21.py read21.py pay21.py freeze21.py launch21.py".split()

def signature():
    files=[H/n for n in FILES]+[PLAN/n for n in (
        "PLAN.md","README.md","RETURN.md","jobs.csv","space21.py","locate21.py","post21.py","phase21.py",
        "host21.py","test_host.py")]+[P/"night20"/n for n in ("native20.py","ledger20.py","shadow20.py","run20.sh")]
    return {str(p.relative_to(P)):sha(p) for p in files}

def freeze(commit,probe,probe_pin):
    assert re.fullmatch("[0-9a-f]{40}",commit)
    host=load(H/"host.json",HOST)
    idx=load(H/"render/index.json",host["index"])
    geom=load(H/"geometry/index.json",host["geo"])
    sample=load(H/"render/sample.json",host["sample"])
    assert len(idx)==870 and idx.keys()==geom.keys()==host["files"].keys()
    assert len(sample)==len(set(sample))==42 and set(sample)<=idx.keys()
    assert min(v["n"] for v in idx.values())>=120 and host["counts"]==[977,671]
    assert all(len(v["pins"])==46 for v in host["files"].values())
    assert host["code"]==sha(H/"setup21.py") and sha(P/"night21_plan_pinned.zip")==PLAN_SHA
    crops=sha(H/"z0_crops.json")
    expected={}
    for k,d in geom.items():
        v=load(H/"geometry"/(k+".json"),d["geometry"])
        expected[k]=sorted({loc.zoom_start(a,idx[k]["n"]) for a in v["o"]["starts"]})
    assert load(H/"z0_crops.json",crops)==expected and sum(map(len,expected.values()))==4350
    syn=load(H/"fixtures.json",SYN)
    assert syn["local"]["files"]+syn["peer"]["files"]==12600
    assert syn["code"]==sha(H/"fixtures21.py")
    comp=load(H/"wiring1_read/done.json","c1c4524391c22d85c7365742b7d8119d3f5c330e51f85d168b4b0bb93239d7cd")
    assert comp["s0"]=="PROBE" and comp["gpu"]=="1102cee013413f7d42b6889589f22fd85297a0211916e768b10efd361d879005"
    local=load(H/probe/"done.json",probe_pin)
    remote=load(H/"run_record_v1/peer_smoke.json",PEER)
    assert local["device"]["model"]==remote["device"]["model"]
    for r in (local,remote):
        assert r["packed"] and max(r["test"]["slow"].values())<2e-6
        assert all(v["token"]==v["ranks"]==v["peaks"]==0 for k,v in r["test"]["batch"].items() if k.startswith("32/"))
    assert set(local["longest"])=={"60","240","960"}
    runtime=sha(H/"run_record_v1/runtime.json")
    assert runtime==RUNTIME
    assert shutil.disk_usage(H).free>120_000_000_000
    spec=dict(arms=s.ARMS,local=s.MICRO,primary=s.MAIN,panel="Full822",metric="VUS-PR",policy="NONE",
              guards=["New472","New248","NoYAHOO","NoUCR"],controls=["ONE","MIS","POOL"],
              thresholds=[.69,.70],min_delta=.003,holm=2,alpha=.05,rng="PCG64",bootstrap=[16,10000],
              modes=["Bi","CAP240"],policies=["0.1","0.01","0.001","points","boxes_points"],
              z0=dict(min_net=10,sources=3,controls=["Z60","Z_MIS","Z_ONE"],keep="PLAN §7"),
              z1=dict(first=4,fifth="actual",pools=["P21","P21_MIS","SHIFT","RAND"],random=2103),
              h21="sealed H18 first eligible box, 0/1",layer=4,projection=2101,shuffle=2102,
              fixtures=[21000,21599],fixture_order=2104,
              slots="global width then frame; zoom width then frame; synthetic fixed row; pad white to 32",
              equal_redraw="cycle three W60 frames to 25; average descriptor by frame then original depth",
              phase="first, length//2, last; duplicate zeros; align columns 2 to 12",
              stop="PLAN §7 including all stable, alarm, protection and joint gates")
    budget=dict(max_cpu=[12,24,20],spare=2,threads=1,primary="GB10",peer="RTX3070 synthetic only",
                reserve_bytes=120_000_000_000,synthetic_local=3780,synthetic_peer=8820,gpu_fraction=.60)
    record=dict(plan=PLAN_ID,plan_zip=PLAN_SHA,parent=PRIOR,prior_zip=ZIP,audit=AUDIT,host=HOST,
        revision=commit,code=signature(),roster=host["roster"],evaluator=host["evaluator"],
        keys=digest(encode(sorted(idx))),sample=host["sample"],geometry=host["geo"],render=host["index"],
        crops=crops,fixtures=SYN,local=syn["local"]["index"],peer=syn["peer"]["index"],
        probes=[probe_pin,PEER,sha(H/"wiring1_read/done.json")],devices=[local["device"],remote["device"]],
        cpu=dict(runtime=runtime,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        budget=budget,method=spec,utc=time.time())
    assert max(host["utc"],local["utc"],comp["utc"])<record["utc"]
    print("S0",write(H/"freeze.json",record),record["utc"])

if __name__=="__main__":
    env()
    freeze(*sys.argv[1:])
