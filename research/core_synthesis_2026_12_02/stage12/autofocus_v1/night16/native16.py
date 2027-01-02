"""Run from night14. One shared CPU slot per process, one lock per file."""
import fcntl
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from commitment import PRE, check_all, io, require, ROOT
from score16 import check_aliases, NAMES, prev

PRIOR_CHECKS = "20c9e643d7eb6c5672bc3a5c9dc4575e09fb97affc931bcc932aac5fce7f9334"
PRIOR_OPEN = "54fea5382c7b88453a6decb07c5ab032de3a4b80131a3ee06c6ffda0d94fd907"
PRIOR_LEDGER = "ba5e843e9a4047f3459c6343ea12aa9da45074129096e3b3d49d6f6e488f791d"


def check_time(sealed,announcement,now):
    require(sealed<=announcement<now,"publication order")


def order(rows):
    return sorted((k for k,row in rows.items() if not row["clean"]),key=lambda k:-rows[k]["n"])


def validate(v,opt,point,keys):
    require(set(v)==keys and all(np.isfinite(t) for t in v.values()) and
            all(0<=v[k]<=1 for k in ("AP","VUS-PR","Standard-F1")),"native metrics")
    err = [abs(v["VUS-PR"]-opt),abs(v["AP"]-v["AUC-PR"]),
           abs(v["Standard-F1"]-float(point)),abs(v["check"])]
    require(all(x<=1e-9 for x in err),"native cross-check")
    return err


def open_run(public,announcement):
    pub = io.read(HERE/"freeze_public.json",public)
    check_time(pub["at"],float(announcement),time.time())
    io.check(HERE/"commitment.py",pub["checker"])
    times,files = check_all(io.read(HERE/"precommit.json",PRE),pub["lanes"])
    require(pub["precommit"]==PRE and times==pub["times"],"seal times")
    stamp = dict(at=time.time(),announcement=float(announcement),public=public,
                 book=prev.BOOK,driver=io.sha(Path(__file__)))
    print("OPENED",io.save(HERE/"opened.json",stamp),flush=True)
    for lane,data in files.items():
        check_aliases(HERE/lane,data,lane)
    import opening14 as op
    book = op.load(prev.BOOK)
    require(book["duplicates"]==30 and len(order(book["rows"]))==350,"book")
    print("ALIASES 30 x 3; U350 + CLEAN16")


def opened(pin):
    rec = io.read(HERE/"opened.json",pin)
    io.check(Path(__file__),rec["driver"])
    require(rec["book"]==prev.BOOK,"book")
    pub = io.read(HERE/"freeze_public.json",rec["public"])
    check_time(pub["at"],rec["announcement"],rec["at"])
    return pub["lanes"]


def run(pin):
    lanes = opened(pin)
    import opening14 as op
    import score14, rankwork, cache
    from judge13 import native
    from rank14 import normalized
    book = op.load(prev.BOOK)
    io.check(Path(cache.__file__),rankwork.CACHE)
    io.check(Path(cache.basic_metrics.__file__),score14.UPSTREAM)
    fn,store = rankwork.evaluator(cache),cache.Store("native")
    files = io.read(HERE/"rank/sealed.json",lanes["rank"])["files"]
    old = ROOT/"night15"
    prior = io.read(old/"ledger.json",PRIOR_LEDGER)
    checks = io.read(old/"opt_checks.json",PRIOR_CHECKS)
    require(prior["pin"]==PRIOR_OPEN and io.read(old/"opened.json",PRIOR_OPEN)["book"]==prev.BOOK,
            "prior protocol")
    out = HERE/"native"
    out.mkdir(exist_ok=True)
    done = 0
    for k in order(book["rows"]):
        target = out/f"{k}.json"
        if target.exists():
            continue
        with target.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if target.exists():
                continue
            row = book["rows"][k]
            lab = op.array(op.VP/"private/REAL/labels"/(row["key"]+".npz"),row["truth"])
            y,w = lab["y"].astype(int),int(lab["w"])
            require(0<w==lab["w"] and np.array_equal(y,lab["y"]) and np.isin(y,[0,1]).all(),"inputs")
            curves = op.array(HERE/f"rank/{k}.npz",files[k]["pred"])
            parents = op.curves(book,k)
            require(tuple(curves)==NAMES and all(np.array_equal(curves[a],parents[a])
                    for a in ("M2","J14")),"baseline")
            data,seen = {},{}
            for a,x in curves.items():
                require(x.dtype==np.float64 and x.shape==y.shape and np.isfinite(x).all(),"curve")
                h = cache.digest(x)
                start = time.monotonic()
                val,state,_ = store.score(x,y,w,lanes["rank"],native=fn)
                stop = time.monotonic()
                require(state in ("HIT","MISS"),"cache")
                if a in NAMES[:8]:
                    name = f"{k}_{a}.json"
                    record = io.read(old/"native"/name,prior["files"][name])
                    require(record["curve"]==h and record["value"]==val and record["pin"]==PRIOR_OPEN,
                            "prior result")
                checkfile = f"{k}_{h}.check"
                if h in seen:
                    label,opt = "shared",seen[h]
                elif checkfile in checks:
                    record = io.read(old/"native"/checkfile,checks[checkfile])
                    require(record["curve"]==h and record["pin"]==PRIOR_OPEN,"opt receipt")
                    label,opt = "historical",record["vus"]
                else:
                    label,opt = "new",float(native(y,x,w,cache.basic_metrics.generate_curve))
                seen[h] = opt
                point = cache.basic_metrics.basic_metricor().metric_PointF1(y,normalized(x),preds=None)
                errors = validate(val,opt,point,cache.native_keys)
                data[a] = dict(metrics=val,state=state,curve=h,errors=errors,independent=label,
                               opt=opt,seconds=stop-start,check_s=time.monotonic()-stop)
            tmp = target.with_suffix(f".{os.getpid()}.tmp")
            io.save(tmp,dict(pin=lanes["rank"],opened=pin,book=prev.BOOK,job="native",data=data))
            os.link(tmp,target)
            tmp.unlink()
            done += 1
    store.close()
    print("DONE",done,"RSS_KiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    os.umask(0o077)
    require(__debug__ and Path.cwd().resolve()==ROOT/"night14","lab working directory")
    {"open":open_run,"worker":run}[sys.argv[1]](*sys.argv[2:])
