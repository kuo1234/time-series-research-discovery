"""H21: trusted verification of NIGHT16–20. Exports are separate by capability."""
from pathlib import Path
import sys,zipfile,resource,time,json,shutil
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,P,PLAN,s,np,loc,load,write,save,sha,digest,env,legal
sys.path.insert(0,str(P/"night20"))
import ledger20 as prev
import shadow20,blind18,loc18

PRIOR="b6bd272e086960471c56ac125e35a658eb03b6ab"
PLAN_ID="891c0b5140616a4e4ae91b9b02fc13cce1a69e16"
ZIP="3a52dccba42a932fa6ab81f8dcd133f93cc2e1ce00b74ba833aa3e564de6ab2c"
AUDIT="88d13874a1f1ad5fbf5913627674606c85c1f8fe50f943f2059721acaf8c843f"
PLAN_SHA="dbf8f44a7d443aea3a60c450733e1bb020742e46e63397c0c027bd8ff5eff340"

def parent():
    name="night20_results_v1"
    f=prev.H/("release_"+PRIOR[:12])/(name+".zip")
    assert sha(f)==ZIP and f.with_suffix(".zip.sha256").read_text().split()==[ZIP,f.name]
    with zipfile.ZipFile(f) as z:
        assert not z.testzip()
        files=[i.filename for i in z.infolist() if not i.is_dir()]
        root=name+"/"
        pins={n:h for h,n in (r.split() for r in z.read(root+"SHA256SUMS").decode().splitlines())}
        assert len(files)==len(set(files))==len(pins)+1==258
        assert all(digest(z.read(root+n))==h for n,h in pins.items())
        assert json.loads(z.read(root+"manifest.json"))["revision"]==PRIOR and pins["audit.json"]==AUDIT
    assert sha(P/"night21_plan_pinned.zip")==PLAN_SHA
    assert (H/"run_record_v1/night21_plan_v1.zip.sha256").read_text().split()[0]==PLAN_SHA
    with zipfile.ZipFile(P/"night21_plan_pinned.zip") as z:
        assert all(z.read(n)==(P/n).read_bytes() for n in z.namelist())
    assert "NIGHT20 PASS" in (H/"previous1.log").read_text()
    audit=load(prev.H/"public2/audit.json",AUDIT)
    assert all(sha(prev.H/n)==h for n,h in audit["code"].items())
    b=prev.Batch(audit["s2"])
    book=load(prev.H/"ledger.json",audit["ledger"])
    assert b.cfg["evaluator"]==audit["evaluator"] and len(b.repeat)==42
    assert book["pin"]==b.pin and book["work"]==audit["work"] and book["code"]==sha(prev.__file__)
    assert len(b.keys)==870 and set(b.keys)==set(book["files"])
    return audit,b,book

def checked(k):
    cpu=time.process_time()
    d=b.items[k]
    r=load(prev.H/"rank"/(k+".json"),book["files"][k])
    assert (r["key"],r["pin"],r["work"],r["truth"])==(k,b.pin,book["work"],d["truth"])
    values=r["data"]["values"]
    assert set(values)==set(shadow20.ARMS) and max(r["data"]["errors"].values())<=1e-9
    y,_,x=b.all_old(k)
    curves={shadow20.legacy(a):v for a,v in x.items()}
    curves.update(b.fresh(k)[0])
    assert list(curves)==shadow20.ARMS and len(curves)==46
    orig=b.previous(k)["data"]
    rank=b.rank19(k)["data"]
    old=b.previous_rank(k)["source"]
    pins={}
    for a,v in curves.items():
        u="R_SHIFT" if a=="R_SHIFT_legacy" else a
        h=digest(v)
        assert v.dtype==np.float64 and v.shape==y.shape and np.isfinite(v).all()
        if a in prev.NEW:
            if a in r["data"]["shared"]:
                other=r["data"]["shared"][a]
                assert v.tobytes()==curves[other].tobytes() and values[a]==values[other]
            else:
                rec,pin=prev.score_receipt(prev.H,k,a,b.pin,book["work"],d["truth"],h)
                assert pin==r["receipts"][a] and all(rec["metrics"][f]==z for f,z in values[a].items())
        else:
            assert values[a]==rank["values"][u]
            if u in orig:
                assert h==orig[u]["curve"]
            elif u in prev.native19.NEW:
                prev.score_receipt(prev.OLD,k,u,b.audit["s2"],b.audit["work"],d["truth"],h)
            elif old[u]=="fresh":
                prev.score_receipt(P/"night18",k,u,prev.native19.OLD,
                    "aac8a1ec177a2710cff24dfbd7db04c339c82726baa012ffabf3fe4a3e4ddd78",d["truth"],h)
            else:
                assert h in pins.values()
        pins[a]=h
    meta=b.meta(k)
    ref=blind18.read(prev.m.B/d["lane"]/(k+".json"),d["meta"])["outside"]
    case=meta["h"]["case"]
    o=meta["ctx"]["plans"]["W0_M0"]
    n=d["n"]
    ctx=ref["pools"]["CTX"]
    assert o==ref["output"]["CTX/5"] and o["starts"]==ctx[:5] and meta["ctx"]["old"]==ctx
    assert case["n"]==n and meta["h"]["seal"]==blind18.bridge18.seal(case)
    assert d0[k]["centers"]==d["centers"] and d0[k]["p0"]==case["anchors"]
    assert sorted(set(case["anchors"]+d["centers"]+o["marks"]))==case["keep"]
    loc.ctx_windows(n,o["marks"],o["starts"])
    first=ref["first"]
    domain,_=blind18.supply16.shared.outside(n,case["boxes"],first)
    for a in ctx:
        domain=domain[abs(domain-a)>=61]
    assert np.array_equal(domain,legal(n,case["boxes"],first,ctx))
    e=loc18.Events(y.astype(bool),case["boxes"],first,d["centers"])
    z=e.measure(o)
    past=b.previous(k,"locate")["data"]["outside"]["CTX/5"]
    assert all(z[f]==past[f] for f in ("single","visible_single","paid","normal","repeat_global","new"))
    sample=b.cfg["inputs"][k]
    with np.load(blind18.s.check(prev.OLD/"input"/(k+".npz"),sample["bundle"]),allow_pickle=False) as a:
        signal=a["x"]
    assert sample["x"]==digest(signal) and signal.shape==(n,) and sample["j"]==pins["J14"]
    assert signal.dtype==np.float64 and np.isfinite(signal).all()
    with np.load(blind18.s.check(prev.m.B/"visual"/(k+".npz"),d["visual"]),allow_pickle=False) as a:
        ink=a["ink"]
    assert ink.shape==(n,) and np.isfinite(ink).all()
    raster=save(H/"render"/(k+".npz"),dict(x=signal))
    tracks=save(H/"historical"/(k+".npz"),dict(ink=ink,**{a:curves[a] for a in ("J14","C20","C_BREAK","C_SHIFT")}))
    geo=write(H/"geometry"/(k+".json"),dict(case=case,ctx=ctx,o=o,first=first))
    return k,dict(n=n,raster=raster,signal=sample["x"],geometry=geo,tracks=tracks,pins=pins,
                  visible=z["visible_single"],exact=z["single"],targets=len(e.targets),
                  cpu=time.process_time()-cpu,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def export(workers):
    global b,book,d0
    start=time.time()
    audit,b,book=parent()
    d0=load(blind18.H/"d0.json",blind18.D0)
    assert shutil.disk_usage(H).free>120_000_000_000
    for name in ("render","geometry","historical"):
        (H/name).mkdir()
    with ProcessPoolExecutor(workers) as pool:
        rows=dict(pool.map(checked,sorted(b.keys,key=lambda k:-b.items[k]["n"])))
    full=[rows[b.keys[i]] for i in b.panels["Full822"]]
    counts=[sum(v[f] for v in full) for f in ("visible","exact")]
    assert counts==[977,671] and len(full)==822 and sum(v["targets"]>0 for v in full)==125
    def subset(*keys):
        return {k:{f:v[f] for f in keys} for k,v in rows.items()}
    index=write(H/"render/index.json",subset("n","raster","signal"))
    geo=write(H/"geometry/index.json",subset("geometry","tracks"))
    sample=write(H/"render/sample.json",sorted(b.repeat))
    print("OLD",len(rows)*46,"CTX",counts,"sample",len(b.repeat))
    print("EXPORT",index,geo,sample)
    print("H21",write(H/"host.json",dict(index=index,geo=geo,sample=sample,files=rows,
          parent=audit["s2"],ledger=audit["ledger"],evaluator=audit["evaluator"],roster=b.cfg["roster"],
          start=start,utc=time.time(),cpu=sum(r["cpu"] for r in rows.values()),
          rss=max(r["rss"] for r in rows.values()),counts=counts,code=sha(__file__))))

if __name__=="__main__":
    env()
    export(int(sys.argv[1]))
