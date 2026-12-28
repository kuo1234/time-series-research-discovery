"""Host-side seal checker; no labels, source registry or scoring records read here."""
import hashlib,json,sys,time,os
from pathlib import Path as P
import numpy as np
H=P(__file__).resolve().parent
R=H.parent
B=R/"night16_all870"
sys.path[:0]=[str(H),str(R/"night17_plan")]
import seal17 as s
from rank17 import NEW,need

PRIOR="80340a6c936084571c4d319ac81567609cbd50b950d7adbd2641e5a6f4c0802b"
OP="83ae5d5decbb178b17f1470090cada9623d6c54a0f3447f7b9826c73728b4389"
OLD=tuple("M2 J14 R_FLOOR R15 R_IN R_OUT R_TAPER R_ALL L8 L30 L60 R16 R_NOF R_SHIFT R_PICK R_PICK16 R_SAFE16".split())
ARMS=OLD+NEW
TASKS=("rank","loc")
PRIMARY=["Full822/R17-J14/VUS-PR","Full822/A17-M2/Bi/points/author_macro","Full822/C17-CTX/K5/single"]


def unique(pairs):
    obj=dict(pairs)
    need(len(obj)==len(pairs),"duplicate key")
    return obj


def read(path,h):
    return json.loads(s.check(path,h).read_bytes(),object_pairs_hook=unique)


def verify(lane,pin,items):
    d=H/lane
    obj=read(d/"sealed.json",pin)
    cfg=read(d/"freeze.json",obj["freeze"])
    need(cfg["task"]==lane and not cfg["smoke"] and cfg["inputs"]==s.PINS and cfg["code"]==s.code(),"configuration")
    need(cfg["utc"]<obj["utc"]<=time.time() and obj["replayed"]==870 and obj["files"].keys()==items.keys(),"coverage")
    expect={"freeze.json","sealed.json"}
    for k,row in obj["files"].items():
        expect.add(k+".json")
        m=read(d/(k+".json"),row["meta"])
        if lane=="rank":
            expect.add(k+".npz")
            with np.load(s.check(d/(k+".npz"),row["pred"]),allow_pickle=False) as z:
                need(tuple(z)==NEW and set(m)=={"rank"} and not m["rank"]["guard"][-1]["failed"],"curves")
        else:
            need(set(m)=={"outside"} and set(m["outside"])=={f"{a}/{b}" for a in
                ("C17","C17_SHIFT","C17_TOKEN") for b in (1,3,5)},"windows")
    need({p.name for p in d.iterdir()}==expect,"output inventory")
    return dict(freeze=obj["freeze"],sealed=pin,start=cfg["utc"],end=obj["utc"],n=870)


def signature():
    files=["night17/bind17.py","night17/score17.py","night17/test_host.py","night17/run17.sh",
           "night16_all870/score870.py","night16_all870/verify_overlap.py","night16/native16.py",
           "night16/review/review_cases.py","night16_plan/evidence16.py","night16_plan/capacity16.py",
           "night13/alarm13.py","night13/rankwork.py","night13_plan/judge13.py","night14_plan/score14.py",
           "night10/run.sh","scorecache02/cache.py","vit_parallel4/post/native4.py"]
    return {n:s.digest(R/n) for n in files}


def bind(rank,loc):
    items=s.roster(B)
    lanes={a:verify(a,p,items) for a,p in zip(TASKS,(rank,loc))}
    s.check(R/"night17_plan/SHA256SUMS","01a4df3b03c6798a73b8ff432e72c1181c132469a6ec8e3fd91af45482d2c46f")
    for line in (R/"night17_plan/SHA256SUMS").read_text().splitlines():
        h,n=line.split()
        s.check(R/"night17_plan"/n,h)
    s.check(B/"prepare.py","70171112103d06b4caf408bde859634718213debc03d845e5ad5f7c86e52523b")
    import ast
    lists=ast.literal_eval(next(a.value for a in ast.parse((B/"prepare.py").read_bytes()).body
                        if isinstance(a,ast.Assign) and getattr(a.targets[0],"id","")=="LISTS"))
    for suffix,h in lists.items():
        s.check(R/f"tsb-ad-data/File_List/TSB-AD-U{suffix}.csv",h)
    sm="639fb091a3ecfa257dce44118016f865a4af4d2eed39292e806317a15e07a0ea"
    need(read(H/"smoke/sealed.json",sm)["replayed"]==4,"smoke")
    obj=dict(lanes=lanes,code=signature(),inputs=s.PINS,plan=s.code(),lists=lists,arms=ARMS,
             primary=PRIMARY,prior=PRIOR,smoke=sm,utc=time.time())
    print("COMMITTED",s.save(H/"freeze_public.json",obj))


def opening(pin,epoch):
    obj=read(H/"freeze_public.json",pin)
    assert obj["code"]==signature() and obj["utc"]<=float(epoch)<time.time()
    items=s.roster(B)
    for lane,r in obj["lanes"].items():
        assert verify(lane,r["sealed"],items)==r
    print("OPEN",s.save(H/"opened.json",dict(public=pin,announcement=float(epoch),utc=time.time())))


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    {"bind":bind,"open":opening}[sys.argv[1]](*sys.argv[2:])
