"""M2-only independent development extension. No event data is loaded."""
from collections import Counter, defaultdict
from pathlib import Path
import fcntl
import os
import sys
import numpy as np
import dev_views as D
from dev_audit import check_receipts
from localize import add

F,U = D.F,D.U
R = F.R
ROOT = D.DATA/"v1"
PROMPTS = {
    "second":dict(answers=list("ABCDEFGHIJKL")+["SAME_BIN","ONE_ONLY","UNSURE"],
        user="Top is a comparison and bottom is the target on the same scale. A thin red line marks a known departure. Apart from that departure, which lettered section contains a separate departure in the bottom trace relative to the top? Choose its letter, SAME_BIN if both are in the marked section, ONE_ONLY if there is only one, or UNSURE if unclear."),
    "second_micro":dict(answers=list("ABCDE")+["SAME_EVENT","NONE","UNSURE"],
        user="Top is a comparison, bottom is the target. The red line marks the known departure, or a red arrow points toward it off screen. Which lettered bottom sample best locates another separate departure? Choose SAME_EVENT for continuation of the known event, NONE if none, UNSURE if unclear.")
}


def choose(cells,box):
    l,r,p = box
    options = []
    for i,t in enumerate(cells):
        j = 60*t["j"]
        if t["W"]!=60 or t["how"]!="outbox" or F.sign(t)!=1 or not (j<r and l<j+60):
            continue
        m = t.get("micro")
        a = m if type(m) is int else p
        if j<=a<j+60 and l<=a<r:
            options.append(((m!="MULTIPLE",not j<=p<j+60,i),t,a))
    return min(options,key=lambda x:x[0])[1:] if options else None


def picture(rows,anchor,letters,micro):
    fig = R._new_fig()
    n = len(rows[0])
    for vals,top in zip(rows,(60,480)):
        ax = R._ax(fig,60,top,1224,380)
        R._series(ax,np.arange(n),vals,(-.5,n-.5),1,markers=True)
        if not micro:
            for x in range(5,60,5):
                ax.axvline(x-.5,color="#999999",lw=.8,zorder=1)
        if 0<=anchor<n:
            ax.axvline(anchor,color="#c42525",lw=1.5,zorder=1.5)
        else:
            side = int(anchor>=n)
            ax.annotate("",xy=(side,1.06),xytext=(.12+.76*side,1.06),
                        xycoords="axes fraction",arrowprops=dict(arrowstyle="->",color="#c42525",lw=2))
    for i,c in enumerate(letters):
        mid = i+4.5 if micro else 5*i+2.5
        fig.text((60+1224*mid/n)/R.W_PX,1-920/R.H_PX,c,ha="center",va="center",
                 fontsize=24,fontweight="bold",color=R.MARK)
    return R._png(fig)


def render(folder,z,q,section=None):
    micro = section is not None
    label = "second_micro" if micro else "second"
    start = 60*q["j"]+(5*section-4 if micro else 0)
    size = 13 if micro else 60
    starts = [start]+[x+start-60*q["j"]+60 for x in q["refs"]]
    assert all(0<=x<=len(z)-size for x in starts)
    target,*refs = F.ro5.local([z[x:x+size] for x in starts])
    views = []
    for v,ref in enumerate(refs):
        letters = "ABCDE" if micro else "ABCDEFGHIJKL"
        k = (2 if micro else 5)*v
        letters = letters[k:]+letters[:k]
        png = picture([ref,target],q["anchor"]-start,letters,micro)
        views.append(dict(letters=letters,**F.K.request(folder,png,label)))
    assert len({v["png"] for v in views})==2
    return dict(q,section=section,views=views)


def decode(q,answers):
    picks = []
    for v in q["views"]:
        a = answers[v["body"]]
        if a in list(v["letters"]):
            a = v["letters"].index(a)
        if a=="SAME_BIN":
            a = (q["anchor"]%60)//5
        picks.append(a)
    if len(picks)!=2 or picks[0]!=picks[1]:
        return "split"
    value = picks[0]
    if type(value)!=int or q["section"] is None:
        return value
    x = q["j"]*60+5*q["section"]+value
    l,r,p = q["box"]
    return x if l<=x<r and x not in (q["anchor"],p) else "invalid_position"


def ask(stage,queue):
    directory = F.ROOT/"M2"/stage
    F.K.write(directory,"queue.jsonl",queue)
    assert max(Counter(q["key"] for q in queue).values(),default=0)<=4
    if not queue:
        (directory/"answers.jsonl").touch()
        return {}
    F.ask("M2",stage)
    _,ans = F.load("M2",stage)
    check_receipts(ans,F.K.lines(directory/"answers.jsonl"),{})
    assert set(ans)=={v["body"] for q in queue for v in q["views"]}
    for q in queue:
        for v in q["views"]:
            assert ans[v["body"]] in PROMPTS[stage]["answers"]
    return {(q["key"],tuple(q["box"])):decode(q,ans) for q in queue}


def run():
    assert not ROOT.exists()
    counts = Counter()
    for stage in U.STAGES:
        counts.update(D.send("M2",stage))
        folder = F.ROOT/"M2"/stage
        check_receipts(F.K.answers(folder),F.K.lines(folder/"answers.jsonl"),{})
    D.seal("M2",counts)
    cells = defaultdict(list)
    for t in F.route("M2").values():
        if t["views"]:
            cells[t["key"]].append(t)
    base = F.ROOT/"M2"
    original = {r["key"]:r["readouts"]["Bi_0.1"] for r in F.K.lines(base/"predictions.jsonl")}
    F.ROOT = ROOT
    F.K.B4.CFG["prompts"].update(PROMPTS)
    folder = F.folder("M2","second")
    U.save(ROOT/"prompts.json",prompts=PROMPTS,model=F.K.B4.CFG["model"],system=F.K.B4.CFG["system"])
    series = {s[0]:F.K.load(s)[:2] for s in D.series("M2")}
    queue,skip = [],Counter()
    for key,(z,d) in series.items():
        n = 0
        for box,_,_,_ in sorted(original[key],key=lambda b:(-d[b[0][2]],*b[0][:2])):
            choice = choose(cells[key],box)
            if not choice or n==4:
                skip["budget" if choice else "no_anchor"]+=1
                continue
            t,a = choice
            q = dict(key=key,box=box,j=t["j"],anchor=a,refs=t["ref"])
            queue.append(render(folder,z,q))
            counts[key]+=2
            n+=1
    regions = ask("second",queue)
    folder = F.folder("M2","second_micro")
    micro = []
    for q in queue:
        k = q["key"]
        sec = regions[k,tuple(q["box"])]
        if type(sec)==int:
            micro.append(render(folder,series[k][0],q,sec))
            counts[k]+=2
    points = ask("second_micro",micro)
    assert max(counts.values())<=120
    rows = []
    for k,group in original.items():
        d = series[k][1]
        parents = []
        for b,_,old,height in group:
            x = points.get((k,tuple(b)))
            h = add(b,[],d)["HEIGHT_ALL"]
            new = [x] if type(x)==int and h else []
            search = new or old
            assert len(search)<=1 and (not search or h)
            parents.append(dict(box=b,ADD1=old,SEARCH1=search,HEIGHT=h if search else [],
                                NEW=new,OLD_FIRST=old or new,
                                HIGH=sorted(old+new,key=lambda p:(-d[p],p))[:1]))
        rows.append(dict(key=k,parents=parents))
    F.K.write(ROOT,"predictions.jsonl",rows)
    U.save(ROOT/"seal.json",base=U.digest(base/"seal.json"),views=counts,skipped=skip,
           second=len(queue),micro=len(micro),code=U.digest(Path(__file__)),
           files={str(p.relative_to(ROOT)):U.digest(p) for p in ROOT.rglob("*.json*")})


if __name__=="__main__":
    assert __debug__ and os.nice(0)==19 and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert U.digest(D.DATA/"inputs.json")=="e2f923a70dde5f505a4b9d54cb08a5d02da1a0a1bc8be89d0140a48e543dbfb0"
    lock = (D.DATA/"sender.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (D.DATA/"opened.json").exists()
    D.setup("M2")
    if sys.argv[1:]==["plan"]:
        if not (F.ROOT/"M2/q1/queue.jsonl").exists():
            F.plan("M2")
        D.inspect("M2","q1",False)
    elif sys.argv[1:]==["send"]:
        run()
    else:
        raise ValueError("unknown mode")
