"""H20 trusted export. The predictor never sees provenance, the parent inputs or the roster."""
import sys,time,resource,zipfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind20 import H,P,env,sha,read,seal,export_npz,inputs,digest,check_keys,np,p,NEW
import tests20,cache19,blind19,native19

PRIOR="c37272e9f36560b2a897d2077d78556fe70039af"
PLAN="5fdae5cc8c86f811f32258e14f33cb24e7f0449a"
ZIP="507c083476bef874fc16fe04cdfba7986b3d120b2cbe12739387157a0a884c76"
AUDIT="6e7fdc123578178c0ed95e5ad6cfc43b9e9907fe738a3f229c944ab3f24719e2"
INDEX="f1201205004f3f038df697ccfaf1faccee426e062053d1636065cbe3963a97a0"
OLD=P/"night19"
METHOD=dict(arms=NEW,primary=NEW[:2],seed=16,draws=10000,holm=2,panel="Full822",metric="VUS-PR",
            modes=["Bi","CAP240"],policies=["0.1","0.01","0.001","points","boxes_points"],
            floor=.003,source_tests=["no_YAHOO","no_UCR","New248"],controls=["BREAK","SHIFT"])


def parent():
    f=OLD/("release_"+PRIOR[:12])/"night19_results_v1.zip"
    assert sha(f)==ZIP and f.with_suffix(".zip.sha256").read_text().split()==[ZIP,f.name]
    with zipfile.ZipFile(f) as z:
        root="night19_results_v1/"
        pins={n:h for h,n in (line.split() for line in z.read(root+"SHA256SUMS").decode().splitlines())}
        files=[i.filename for i in z.infolist() if not i.is_dir()]
        assert len(set(files))==len(files)==len(pins)+1==224
        assert all(digest(z.read(root+n))==h for n,h in pins.items())
        assert json.loads(z.read(root+"manifest.json"))["revision"]==PRIOR and pins["audit.json"]==AUDIT
    audit=read(OLD/"public1/audit.json",AUDIT)
    assert all(sha(OLD/n)==h for n,h in audit["code"].items())
    assert audit["cache_index"]==INDEX and audit["s0"]==cache19.S0
    frames=read(OLD/"public1/frames.json",audit["tables"]["frames.json"])
    idx=cache19.load(INDEX)
    assert idx["gpu"]==audit["gpu"] and idx["recipe"]==frames["recipe"] and frames["images"]==1467406
    b=native19.Open(audit["s2"])
    ledger=read(OLD/"ledger.json",audit["ledger"])
    assert ledger["pin"]==b.pin and b.cfg["evaluator"]==audit["eval"] and len(b.repeat)==42
    check_keys(b.keys,ledger["files"])
    for k,h in ledger["files"].items():
        r=read(OLD/"rank_checked"/(k+".json"),h)
        assert (r["key"],r["pin"],r["work"],r["code"])==(k,b.pin,ledger["work"],ledger["code"])
        assert len(r["data"]["values"])==40 and max(r["data"]["errors"].values())<=1e-9
    return audit,idx,b


def export():
    start=time.time()
    cpu=time.process_time()
    audit,idx,b=parent()
    assert (H/"audit19.log").read_text().splitlines()[1:]==(P/"night20_plan/audit19.txt").read_text().splitlines()
    root=H/"input"
    root.mkdir(exist_ok=True)
    files,producers,smoke={}, {}, {}
    for group in idx["signals"].values():
        first=None
        for row in group:
            k=row["key"]
            d=b.cfg["inputs"][k]
            j=blind19.inputs(k,d)
            f=blind19.features(k,d,cache19.S0,row["receipt"])
            data={f"w{w}_l{l}":v for l,a in f.items() for w,v in a.items()}
            pins={n:digest(v) for n,v in data.items()}
            if first is None:
                first=pins.copy()
            assert first==pins and j.dtype==np.float64
            data["J14"]=j
            pins["J14"]=d["j"]
            path=root/(k+".npz")
            if not path.exists():
                export_npz(path,data)
            files[k]=dict(pins=pins,bundle=sha(path))
            inputs(k,files[k])
            producers[k]=row["producer"]
            scales=sum(len(j)>=48*w for w in p.WIDTHS)
            smoke.setdefault(str(scales),k)
            smoke.setdefault(row["producer"],k)
        if len(group)>1 and "dup" not in smoke:
            smoke.update(dup=group[0]["key"],copy=group[1]["key"])
    check_keys(b.keys,files)
    assert len(smoke)==8 and sum(v=="peer" for v in producers.values())==755
    index=seal(H/"blind_inputs.json",files)
    print("EXPORT",index,flush=True)
    record=dict(index=index,smoke=sorted(set(smoke.values())),devices=producers,roster=b.cfg["roster"],
                parent=audit["s2"],ledger=audit["ledger"],evaluator=audit["eval"],cache=INDEX,
                start=start,utc=time.time(),cpu=time.process_time()-cpu,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print("H20",seal(H/"export.json",record))


def signature():
    paths=[P/"night20_plan"/n for n in ("PLAN.md","jobs.csv","RETURN.md","rank20.py","post20.py","check_host.py")]
    paths+=[H/n for n in ("blind20.py","tests20.py","prepare20.py","open20.py","native20.py")]
    return {str(f.relative_to(P)):sha(f) for f in paths}


def freeze(pin):
    rec=read(H/"export.json",pin)
    files=read(H/"blind_inputs.json",rec["index"])
    tests20.toy()
    tests20.negative()
    for k in rec["smoke"]:
        tests20.scalar(*inputs(k,files[k]))
        print("PASS real contract and scalar retrieval")
    assert len(files)==870
    sig=signature()
    assert sig["night20_plan/rank20.py"]=="cd26bca2cf60ca4aac246fea903bc0169bd4582c8c769a70106be92b51557987"
    print("S0",seal(H/"freeze.json",dict(export=pin,code=sig,method=METHOD,env=env(),revision=PLAN,
          parent=PRIOR,audit=AUDIT,index=rec["index"],roster=rec["roster"],evaluator=rec["evaluator"],utc=time.time())))


if __name__=="__main__":
    env()
    if sys.argv[1]=="export":
        export()
    else:
        freeze(sys.argv[2])
