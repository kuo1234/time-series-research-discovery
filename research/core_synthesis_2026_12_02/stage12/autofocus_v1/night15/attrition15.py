"""Post-open only: partition losses along the already frozen inner/outer factorial."""
from pathlib import Path
from collections import Counter, defaultdict
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from native15 import io, opened, s
from analysis15 import head, save, gate
import rank15 as r


def collisions(old, inner, outer, both):
    lost = old & ~both
    return dict(old=int(old.sum()), new=int(both.sum()),gain=int((~old&both).sum()),
                lost=int(lost.sum()),inner_only=int((lost&~inner&outer).sum()),
                outer_only=int((lost&inner&~outer).sum()),either=int((lost&~inner&~outer).sum()),
                joint_only=int((lost&inner&outer).sum()),rescued=int((old&both&~inner&~outer).sum()),
                saved_inner=int((old&both&~inner).sum()),saved_outer=int((old&both&~outer).sum()))


def run(pin):
    _,files = opened(pin)
    import opening14 as op
    import score14, alarm13
    book = op.load(s.BOOK)
    counts = defaultdict(Counter)
    cohorts = Counter()
    for k,p,y,meta,_,_ in op.cases(book):
        if p["clean"]:
            continue
        z = dict(op.curves(book,k),**op.array(HERE/f"rank/{k}.npz",files[k]["pred"]))
        info = io.read(HERE/f"rank/{k}.json",files[k]["meta"])
        group = ["off","low","high","full"][gate([info["gate"]])[0]]
        labels = ("U350",group,book["rows"][k]["group"])
        cohorts.update(labels)
        t = alarm13.Truth(y)
        for mode in ("Bi","CAP240","raw_B"):
            a = {}
            for arm in ("M2","J14","R_IN","R_OUT","R15"):
                if mode=="raw_B":
                    v = z[arm]
                    mask = alarm13.top(v,sum(b-a for a,b in meta["boxes"]))
                else:
                    v = r.smooth(z[arm],mode=="CAP240")
                    mask = v > v.mean()+r.ndtri(.9)*v.std()
                a[arm] = t.measure(v,mask)
            for ref in ("J14","M2"):
                for kind in ("hit","exact") if mode!="raw_B" else ("hit",):
                    for name,where in t.group.items():
                        data = [a[arm][kind]&where for arm in (ref,"R_IN","R_OUT","R15")]
                        d = collisions(*data)
                        if ref=="M2":
                            lost = data[0]&~data[-1]
                            d.update(already_lost_j14=int((lost&~a["J14"][kind]).sum()))
                        for panel in labels:
                            counts[panel,mode,ref,name,kind].update(d)
    rows = [dict(head("R15",ref,mode,panel,cohorts[panel]),length=name,endpoint=kind,**v)
            for (panel,mode,ref,name,kind),v in counts.items()]
    path = HERE/"attrition.csv"
    save(path,rows)
    print("ATTRITION",len(rows),io.sha(path))


if __name__ == "__main__":
    run(sys.argv[1])
