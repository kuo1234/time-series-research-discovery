"""Independent S1 and S2 verification. Never import the evaluation environment."""
import sys,time,datetime,re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import H,P,env,sha,digest,write,load,arrays,encode,s,np,loc,axis,check_bank,legal,restrict
from pay21 import SUPPLY,OLD
from resume21 import PRIOR,FAIL

LANES=dict(g21="global",phase21="phase",base21="z0",extra21="z1",local21="synth_local",peer21="synth_peer")
BOOKS=("supply","fixed","transfer")
S0="a96818d4c5b90fecf36e07e6414dcf50cac41df2cc3f7862e9018c6c77f894b3"
TRANSPORT="444bb194408e009a7cf2ece37cd002d03f80cc9d6f92b3f0f3c85b0c9b7fd9fe"
ADAPTER="e9aa3627bff0cf46910c18c9c5ea17b368b14da6"

def transport():
    ext=load(H/"transport.json",TRANSPORT)
    assert ext["revision"]==ADAPTER and ext["s0"]==S0 and ext["prior"]==PRIOR and ext["failure"]==FAIL
    assert all(sha(H/name)==h for name,h in ext["code"].items())
    assert sha(H/"run_record_v1/primary1_failure/SHA256SUMS")==FAIL
    assert sha(H/"archive_repro1.log")==ext["repro"] and sha(H/"archive_contract1.log")==ext["test"]
    return ext

def bank(data,n):
    # Rebuild directly from the canonical transport fields, independently of archive21.
    widths=s.ZOOM if n==120 else s.GLOBAL
    expected={f"t{w}" for w in widths}|{f"w{w}_l{l}" for w in widths for l in s.LAYERS}
    if n==120:
        expected.update(f"dup{l}" for l in s.LAYERS)
    assert set(data)==expected
    return {w:(data[f"t{w}"],{l:data[f"w{w}_l{l}"] for l in s.LAYERS}) for w in widths}

def validate_keys(expected,actual):
    assert len(expected)==len(actual)==len(set(actual)) and set(expected)==set(actual)

def validate_rank(x,n):
    fields=set(s.ARMS)
    for w in s.GLOBAL:
        t,_,b=axis(n,w)
        visible=np.zeros(n,bool)
        for i in t[b]:
            visible[i:i+w]=True
        mask=x[f"dual{w}"]
        assert mask.dtype==bool and np.array_equal(mask,visible)
        fields.add(f"dual{w}")
        for arm in s.MAIN:
            key=f"{arm}_{w}_"
            a,v,u=[x[key+k] for k in ("a","b","both")]
            assert np.array_equal(u,np.where(visible,np.minimum(a,v),a)) and not v[~visible].any()
            fields.update(key+k for k in ("a","b","both"))
    for arm in s.MAIN:
        key=arm+"_winner"
        fields.add(key)
        scores=np.stack([x[f"{arm}_{w}_both"] for w in s.GLOBAL])
        assert np.array_equal(x[key],np.array(s.GLOBAL)[scores.argmax(0)])
        assert np.array_equal(x[arm],scores.max(0)) and np.array_equal(x[arm+"_60"],scores[0])
        assert np.array_equal(x[arm+"_ONE"],np.maximum.reduce([x[f"{arm}_{w}_a"] for w in s.GLOBAL]))
    assert set(x)==fields
    for name,u in x.items():
        assert u.shape==(n,) and np.isfinite(u).all()
        if name in s.ARMS:
            assert u.dtype==np.float64 and (u>=0).all()

def validate_job(unit,job,k,a,parent,actual):
    assert unit==(k if a is None else f"{k}_{a}") and job==[k,a] and parent==actual

def validate_payment(n,o,r,transfer):
    ws=o["starts"]
    old=loc.ctx_windows(n,o["marks"],ws)
    new=loc.ctx_windows(n,r["marks"],r["starts"])
    assert r["starts"][:4]==ws[:4] and (transfer or r["starts"]==ws)
    assert [len(old[a]) for a in ws]==[len(new[a]) for a in r["starts"]]
    if transfer:
        assert all(old[a]==new[a] for a in ws[:4])
    else:
        assert all(len(set(old[a])-set(new[a]))<=1 for a in ws)

def check_block(r,n,z):
    assert r["real"]==n and r["pad"]==32-n and 0<n<=32 and len(r["token"])==3
    assert all(re.fullmatch("[0-9a-f]{64}",h) for h in [r["image"],*r["token"]])
    assert r["descriptor"]==[digest(np.ascontiguousarray(v)) for v in z]

def inspect(job):
    folder,unit,expected=job
    stage=LANES[folder]
    gpu,read=books[folder],books[folder+"_read"]
    p=H/folder
    rec=load(p/(unit+".json"),gpu["files"][unit])
    assert rec["pin"]==gpu["recipe"] and rec["unit"]==unit and rec["job"]==expected
    assert gpu["start"]<rec["utc"]<=gpu["utc"] and rec["size"]==(p/(unit+".npz")).stat().st_size
    receipt=read["files"][unit]
    assert receipt["input"]==gpu["files"][unit]
    scores=arrays(H/(folder+"_read")/(unit+".npz"),receipt["output"])
    assert receipt["fields"]=={a:digest(np.ascontiguousarray(z)) for a,z in scores.items()}
    data=arrays(p/(unit+".npz"),rec["out"])
    rows=rec["log"]
    if stage.startswith("synth"):
        assert expected["h"]==rec["parent"] and sum(map(len,rows.values()))==304
        x=arrays(H/stage/(unit+".npz"),expected["h"])["x"]
        assert x.shape==(expected["n"],1440) and digest(x)==rec["input"]
        for w in s.GLOBAL:
            assert np.array_equal(data[f"t{w}"],axis(1440,w)[0])
        for a in (540,600,660):
            for w in s.ZOOM:
                assert np.array_equal(data[f"z{a}t{w}"],axis(120,w)[0])
        assert all(v.shape[0]==expected["n"] and np.isfinite(v).all() for v in scores.values())
        assert all(scores[a].shape[1:]==(1440,) for a in s.ARMS)
        for a in (540,600,660):
            assert all(scores[f"z{a}{arm}"].shape[1:]==(120,) for arm in s.MICRO)
        for key,blocks in rows.items():
            for i,r in enumerate(blocks):
                check_block(r,expected["n"],[data[f"{key}_{l}"][:,i] for l in s.LAYERS])
        return expected["n"]
    k,a=expected
    d=index[k]
    n=d["n"]
    validate_job(unit,rec["job"],k,a,d["signal"],rec["parent"])
    if a is None:
        assert rec["input"]==d["signal"]
    else:
        assert rec["input"]==slices[unit]
    if stage=="global":
        check_bank(bank(data,n),n,False,rows["bank"])
        validate_rank(scores,n)
        for w in s.GLOBAL:
            t=data[f"t{w}"]
            blocks=rows[str(w)]["blocks"]
            assert len(blocks)==(len(t)+31)//32
            for j,block in enumerate(blocks):
                sl=slice(j*32,j*32+32)
                assert block["axis"]==digest(t[sl])
                check_block(block,len(t[sl]),[data[f"w{w}_l{l}"][sl] for l in s.LAYERS])
    elif stage=="phase":
        for w in s.GLOBAL:
            t=axis(n,w)[0]
            q=t[sorted({0,len(t)//2,len(t)-1})]
            assert np.array_equal(data[f"t{w}"],q)
            for tag in ("base","dup","left","right"):
                row=rows[f"{w}/{tag}"]
                assert row["axis"]==digest(q)
                check_block(row,len(q),[data[f"{tag}{w}_{l}"] for l in s.LAYERS])
            assert rows[f"{w}/dup"]==rows[f"{w}/base"]
            for l in s.LAYERS:
                for arm in s.MAIN:
                    prefix=f"{arm}_{w}_{l}_"
                    assert np.array_equal(scores[prefix+"base"],scores[prefix+"repeat"])
    else:
        check_bank(bank(data,120),120,True,rows["bank"])
        assert rows["order"]==digest(np.resize(data["t60"],25))
        check_block(rows["real"],25,[np.concatenate([data[f"w{w}_l{l}"] for w in s.ZOOM]) for l in s.LAYERS])
        check_block(rows["control"],25,[data[f"dup{l}"] for l in s.LAYERS])
        assert all(scores[a].shape==(120,) and scores[a].dtype==np.float64 for a in s.MICRO)
        assert np.array_equal(scores["Z21"],np.minimum(scores["Z15"],scores["Z30"]))
    return 1

def payments(k):
    v=load(H/"geometry"/(k+".json"),geom[k]["geometry"])
    c,o=v["case"],v["o"]
    n=index[k]["n"]
    assert c["n"]==n
    sup,fix,trans=[load(H/f/(k+".json"),books[f]["files"][k]) for f in BOOKS]
    assert set(sup["raw"])==set(SUPPLY) and sup["count"]==min(map(len,sup["raw"].values()))
    domain=legal(n,c["boxes"],v["first"],v["ctx"])
    assert sup["domain"]==digest(domain)
    for a,pool in sup["raw"].items():
        assert loc.spaced(pool,61) and all(w in domain for w in pool) and len(pool)<=4
        assert sup["pools"][a]==pool[:sup["count"]]
    assert set(fix["z0"])==set((*s.MICRO,"Z60_REPEAT",*OLD,*s.MAIN))
    for r in fix["z0"].values():
        validate_payment(n,o,r,False)
        pts=set(o["marks"])
        for w,d,p in r["attempts"]:
            assert p in r["offers"][str(w)] and d in pts and d not in c["anchors"]
            pts.remove(d)
            pts.add(p)
        assert bool(r["fallback"])==(len(pts)<25 or not loc.spaced(pts))
        assert sorted(o["marks"] if r["fallback"] else pts)==sorted(r["marks"])
    assert set(trans)==set((*SUPPLY,"MIS_ORDER"))
    for a,r in trans.items():
        validate_payment(n,o,r,True)
        validate_payment(n,o,dict(r,marks=r["ink"]),True)
        assert r["extra"]==sup["pools"]["P21" if a=="MIS_ORDER" else a]
        assert r["starts"][-1] in [o["starts"][-1],*r["extra"]]
        assert r["changed"]==(r["starts"]!=o["starts"])
    assert set(fix["inside"])==set((*s.ARMS,*OLD[1:]))
    for r in fix["inside"].values():
        assert set(r)=={"all","two"}
        for name,p in r.items():
            assert int(p is not None)==c["k"]
            if p is not None:
                opt=c["options"][0]
                assert opt["lo"]<=p<opt["hi"] and all(abs(p-q)>=3 for q in c["keep"])
                assert name=="all" or p in (opt["stay"],opt["other"])
    return 1

def verify(workers):
    global books,geom,index,slices
    cfg=load(H/"freeze.json",S0)
    paths=[H/n for n in (*BOOKS,*LANES,*(n+"_read" for n in LANES),"geometry","render",
             "synth_peer","synth_local","freeze.json","z0_crops.json","z1_crops.json",
             "smoke2","run_record_v1/peer_smoke.json")]
    # post21.py is checked before entering the restricted domain.
    assert all(sha(P/n)==h for n,h in cfg["code"].items())
    ext=transport()
    restrict(paths,[H/"historical",H/"history",H/"synth_peer_truth.json",H/"synth_local_truth.json"])
    index=load(H/"render/index.json",cfg["render"])
    geom=load(H/"geometry/index.json",cfg["geometry"])
    sample=load(H/"render/sample.json",cfg["sample"])
    smoke=load(H/"smoke2/done.json",cfg["probes"][0])
    peer=load(H/"run_record_v1/peer_smoke.json",cfg["probes"][1])
    assert len(index)==870 and len(sample)==len(set(sample))==42 and set(sample)<=set(index)
    assert digest(encode(sorted(index)))==cfg["keys"] and index.keys()==geom.keys()
    names=[*LANES,*(n+"_read" for n in LANES),*BOOKS]
    pins={f:sha(H/f/"done.json") for f in names}
    books={f:load(H/f/"done.json",pin) for f,pin in pins.items()}
    assert all(pins[name]==h and books[name]["utc"]<ext["utc"] for name,h in PRIOR.items())
    for name in ("g21_read","base21_read","extra21_read"):
        assert books[name]["transport"]==TRANSPORT and ext["utc"]<books[name]["start"]
    assert ext["utc"]<books["supply"]["start"] and books["supply"]["utc"]<=books["extra21"]["start"]
    for f in BOOKS:
        d=books[f]
        assert d["s0"]==S0 and d["index"]==cfg["geometry"] and d["stage"]==f
        assert all(h==pins[name] and books[name]["utc"]<=d["start"] for name,h in d["inputs"].items())
        validate_keys(index,d["files"])
        validate_keys(index,[p.stem for p in (H/f).glob("*.json") if p.name not in ("done.json","crops.json")])
    crops=[load(H/"z0_crops.json",cfg["crops"]),load(H/"z1_crops.json",books["supply"]["crop"])]
    slices={}
    for k,d in index.items():
        x=arrays(H/"render"/(k+".npz"),d["raster"])["x"]
        assert digest(x)==d["signal"]
        v=load(H/"geometry"/(k+".json"),geom[k]["geometry"])
        pools=load(H/"supply"/(k+".json"),books["supply"]["files"][k])["raw"]
        starts={loc.zoom_start(a,len(x)) for a in v["o"]["starts"]}
        extra={loc.zoom_start(a,len(x)) for a in sum(pools.values(),[])}-starts
        assert sorted(starts)==crops[0][k] and sorted(extra)==crops[1][k]
        for a in starts|extra:
            slices[f"{k}_{a}"]=digest(x[a:a+120])
    counts={}
    with ProcessPoolExecutor(workers) as pool:
        for f,stage in LANES.items():
            gpu,read=books[f],books[f+"_read"]
            recipe=load(H/f/"recipe.json",gpu["recipe"])
            synthetic=stage.startswith("synth")
            assert recipe["stage"]==read["stage"]==stage and recipe["s0"]==read["s0"]==S0
            assert read["gpu"]==pins[f] and cfg["utc"]<gpu["start"]<gpu["utc"]<=read["start"]<read["utc"]<time.time()
            assert recipe["device"]==cfg["devices"][int(synthetic)]
            assert len(recipe["blank"])==3 and recipe["blank"]==(peer if synthetic else smoke)["blank"]
            if stage=="phase":
                assert recipe["extra"]==cfg["sample"]
            if synthetic:
                h=cfg[stage.split("_")[1]]
                expected=load(H/stage/"index.json",h)
            else:
                h=cfg["render"]
                if stage in ("z0","z1"):
                    extra=cfg["crops"] if stage=="z0" else books["supply"]["crop"]
                    assert recipe["extra"]==extra
                    expected={f"{k}_{a}":[k,a] for k,v in crops[int(stage=="z1")].items() for a in v}
                else:
                    expected={k:[k,None] for k in (sample if stage=="phase" else index)}
            assert recipe["index"]==h and digest(encode(expected))==recipe["jobs"]
            assert recipe["count"]==len(expected)
            for name in (f,f+"_read"):
                validate_keys(expected,books[name]["files"])
                validate_keys(expected,[p.stem for p in (H/name).glob("*.npz")])
            counts[f]=sum(pool.map(inspect,((f,k,j) for k,j in expected.items()),chunksize=2))
            if stage=="global":
                k=max(sorted(index),key=lambda k:index[k]["n"])
                rec=load(H/f/(k+".json"),gpu["files"][k])
                for w,item in smoke["longest"].items():
                    stock=arrays(H/"smoke2"/f"long{w}.npz",item["pin"])
                    assert all(digest(stock[str(l)])==rec["log"]["bank"][w][str(l)] for l in s.LAYERS)
            print("verified",f,counts[f],flush=True)
        counts["payments"]=sum(pool.map(payments,sorted(index)))
    assert counts["g21"]==counts["payments"]==870 and counts["phase21"]==42
    assert counts["base21"]==4350 and counts["peer21"]+counts["local21"]==12600
    return dict(s0=S0,books=pins,counts=counts,keys=cfg["keys"],arms=list(s.ARMS),revision=cfg["revision"],
                transport=TRANSPORT,adapter=ADAPTER)

def isolated(workers):
    # Landlock persists after verify returns. The parent only records the checked digests.
    with ProcessPoolExecutor(1) as pool:
        return pool.submit(verify,int(workers)).result()

def announcement(r):
    date=datetime.datetime.fromtimestamp(r["utc"],datetime.timezone.utc).isoformat(timespec="microseconds")
    return "\n".join(["## NIGHT21｜S1 盲預測封存",f"UTC `{date}`，870 個匿名鍵、14 條排名臂、Z0／Z1／H21、42 鍵相位對照及 12,600 組合成案例已封存。CPU 反檔序重播一致，尚未開標。",
        "",f"- S0 實作 `{r['revision']}`",f"- S0 `{r['s0']}`",
        f"- 讀取轉接器 `{r['adapter']}`，補充封存 `{r['transport']}`",
        f"- S1 `{sha(H/'S1.json')}`","",
        "首次全檔 CPU 讀取因真實與合成特徵欄名不同而中止，未產生全檔曲線。"
        "續跑前另封讀取轉接器，按規約解析原始 `w{W}_l{L}` 欄位；全檔、局部各一份與原型逐位核對通過。"
        "原 S0 的 26 項檔案、GPU 產物、排名公式與付款規則均未改動。"])

def main(action,workers,*args):
    env()
    code=sha(__file__)
    start=time.time()
    if action=="seal":
        assert not (H/"S1.json").exists()
        seal=isolated(workers)
        print("S1",write(H/"S1.json",dict(seal,check=code,start=start,utc=time.time())))
    else:
        assert action=="open"
        pin,comment=args
        seal=load(H/"S1.json",pin)
        posted=load(H/"announcement.json",comment)
        assert posted["url"]=="https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-"+str(posted["id"])
        assert posted["body"].strip()==announcement(seal)
        when=datetime.datetime.fromisoformat(posted["created_at"]).timestamp()
        assert seal["start"]<seal["utc"]<when<=start and seal["check"]==code
        result=isolated(workers)
        assert all(seal[k]==v for k,v in result.items())
        print("S2",write(H/"opened.json",dict(result,s1=pin,comment=comment,start=start,utc=time.time(),check=code)))

if __name__=="__main__":
    main(*sys.argv[1:])
