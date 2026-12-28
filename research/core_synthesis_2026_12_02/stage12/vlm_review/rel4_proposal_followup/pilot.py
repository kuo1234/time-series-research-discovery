"""Local integration helpers. No time series, truth, model or file writes here."""
from collections import defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
path = ROOT.parent / "relation_v4_position_review" / "controls.py"
if sha256(path.read_bytes()).hexdigest() != "9cc004107b9f6af5c69d90448c5b7b3a514807c72fe21734d481641a706e6bab":
    raise ValueError("REL4 controls digest")
spec = spec_from_file_location("rel4_pinned_controls", path)
ctl = module_from_spec(spec)
spec.loader.exec_module(ctl)
FOCUS = {"S17":18, "S18":2, "S19":13}
SEED = 4218435
VALID = ("points", "none", "uncertain")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def token(*values):
    b = json.dumps([SEED,*values],ensure_ascii=True,separators=(",",":")).encode("ascii")
    return sha256(b).hexdigest()


def sample_h(roster):
    """Trusted scheduling only. Caller first checks scope/permissions. Not D selection."""
    require(len(roster)==822 and all(type(k) is str and k for k in roster), "Full822 keys")
    groups = defaultdict(list)
    for k,s in roster.items():
        groups[s].append(k)
    require(set(groups)=={f"S{i:02d}" for i in range(23)}, "source mapping")
    require({s:len(groups[s]) for s in FOCUS}==FOCUS, "focus sizes")
    focus = sorted(k for k in roster if roster[k] in FOCUS)
    rest = sorted((k for k in roster if roster[k] not in FOCUS),key=lambda k:(token("rest",k),k))[:39]
    cal = [k for pool in (focus,rest) for k in sorted(pool,key=lambda k:(token("cal",k),k))[:12]]
    return focus,rest,cal


def plan_h(roster):
    """Private schedule. No stratum, file name, or parent key in the question."""
    focus,rest,cal = sample_h(roster)
    rows = []
    for part, pool in (("find",focus+rest),("read",cal)):
        batch = []
        for k in pool:
            for w in range(5):
                # CAL marker is independent of marks, scores and labels.
                marker = int(token("dot",k,w),16)%61 if part=="read" else None
                for rev in (False,True):
                    qid = token("question",part,k,w,rev)
                    batch.append((qid,part,k,w,rev,marker))
        rows.extend(sorted(batch))
    require(len(rows)==len({r[0] for r in rows})==960, "request count")
    return rows


def combine(start, forward, reverse):
    """Both arguments are (finish_reason, text), in presealed direction order."""
    f, x = ctl.decode(start,False,*forward)
    r, y = ctl.decode(start,True,*reverse)
    common = tuple(p for p in x if p in y)
    return dict(f=f,r=r,valid=f in VALID and r in VALID,forward=x,reverse=y,
                common=common, same_order=bool(x) and x==y, same_set=bool(x) and set(x)==set(y))


def replay(rows, receipts, starts):
    """Require one explicit record per question. Failures still have a record.

    The trusted caller verifies task, bytes, finish, revision and timestamps
    against the sealed manifest before passing (qid, finish, text).
    """
    answers = {}
    for qid,finish,text in receipts:
        require(qid not in answers, "duplicate receipt")
        answers[qid] = (finish,text)
    require(len(rows)==len(answers) and {u[0] for u in rows}==set(answers), "receipt set")
    pairs = defaultdict(dict)
    for qid,part,k,w,rev,marker in rows:
        a = starts[k]
        require(len(a)==5 and 0<=w<5 and type(rev) is bool and part in ("find","read"), "geometry")
        require(all(type(x) is int and x>=0 for x in a) and
                all(y-x>=61 for x,y in zip(a,a[1:])), "window order")
        require(qid==token("question",part,k,w,rev), "orientation or task")
        require(marker==(int(token("dot",k,w),16)%61 if part=="read" else None), "marker")
        pairs[part,k,w,marker][rev] = answers[qid]
    result = {}
    for (part,k,w,dot), views in pairs.items():
        require(set(views)=={True,False}, "missing direction")
        a = starts[k][w]
        record = combine(a,views[False],views[True])
        if part=="read":
            record["correct"] = record["forward"]==record["reverse"]==(a+dot,)
        result[part,k,w] = record
    return result


def strict_window(start, original, proposals):
    """No donor selection. Return original order, unfiltered offers and a distance-only subset."""
    u = tuple(proposals)
    require(len(u)<=2 and len(set(u))==len(u) and all(
        type(p) is int and start<=p<start+61 for p in u), "sites")
    old = ctl.ordered(original)
    require(len(old)==25 and ctl.spaced(old), "O")
    return u, tuple(p for p in u if min(abs(p-q) for q in old)>=3)
