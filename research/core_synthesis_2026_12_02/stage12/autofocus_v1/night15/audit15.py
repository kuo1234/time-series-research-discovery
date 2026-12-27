"""Read-only cross-check of all sealed curve hashes and the origin of retained true points."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from native15 import opened, ARMS, io, ROOT, s


def redistribution(old,new):
    lost = old[(old>0)&(new==0)]
    gain = new[(new>0)&(old==0)]
    common = (old>0)&(new>0)
    return dict(one=int((lost==1).sum()),few=int((lost<=5).sum()),lost=len(lost),
                output=int(lost.sum()),gained=len(gain),added=int(gain.sum()),
                added_held=int((new[common]-old[common]).sum()),retained=int(common.sum()))


def audit(pin,expected=None):
    import opening14 as op
    import score14, alarm13, cache
    _,files = opened(pin)
    path = ROOT/"audit_curves.json"
    original = io.read(path,expected) if expected else {}
    counts = Counter()
    book = op.load(s.BOOK)
    for k,p,y,m,_,_ in op.cases(book):
        if p["clean"]:
            continue
        z = dict(op.curves(book,k),**op.array(ROOT/f"rank/{k}.npz",files[k]["pred"]))
        digests = {a:cache.digest(z[a]) for a in ARMS}
        if expected:
            assert digests == original[k]
        else:
            original[k] = digests
        ids = np.cumsum(np.diff(y.astype(int),prepend=0)>0)*y
        budget = sum(b-a for a,b in m["boxes"])
        points = [np.bincount(ids[alarm13.top(z[a],budget)],minlength=int(ids.max())+1)[1:]
                  for a in ("J14","R15")]
        counts.update(n=1,distinct=len(set(digests.values())),**redistribution(*points))
    assert len(original)==counts["n"]==350
    print(dict(counts))
    if not expected:
        print("DIGEST_ROSTER",io.save(path,original))


if __name__ == "__main__":
    audit(*sys.argv[1:])
