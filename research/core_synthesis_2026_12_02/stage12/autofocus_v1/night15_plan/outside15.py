"""Score side only. Preserve the entire baseline and bill the extra windows separately."""
import numpy as np


def supplement(y, plan, meta):
    if not plan:
        return {}
    expected = meta["windows"]["context"]
    old = plan["output"]["CTX/5"]
    if (expected["starts"] != old["starts"] or old["marks"] != expected["arms"]["ink_g3_r0"]
            or plan["first"] != meta["short"]["first"]):
        raise ValueError("NIGHT14 P2 regression")
    ids = np.cumsum(np.diff(y.astype(int), prepend=0)>0)*y
    lengths = np.bincount(ids, minlength=1)
    free = np.ones(len(y), bool)
    for a, b in meta["boxes"]:
        free[a:b] = False
    free[plan["first"]:plan["first"]+61] = False
    seen = set(ids[~free]) | {0}
    def group(s):
        size = lengths[list(s)]
        return [int((size == 1).sum()),int(((size > 1) & (size <= 60)).sum()),int((size > 60).sum())]
    def singles(s):
        return {j for j in s if lengths[j] == 1}
    results = {}
    for name, row in plan["output"].items():
        count = name.split("/")[1]
        starts, pts = row["starts"], np.array(row["marks"], int)
        ref = np.array(plan["output"]["CTX/"+count]["marks"], int)
        prior = set(ids[ref])-seen
        positions = [i for l in starts for i in range(l, l+61)]
        if (len(pts) != len(ref) or len(pts) != 5*len(starts) or len(set(positions)) != len(positions)
                or not set(pts) <= set(positions) or not free[positions].all()
                or (np.diff(np.sort(pts)) < 3).any()):
            raise ValueError("outside issue")
        got = set(ids[pts])-seen
        windows = [singles(set(ids[l:l+61])-seen) for l in starts]
        results[name] = dict(n=len(starts), sent=len(pts), normal=int((ids[pts]==0).sum()),
                             normal_window=int((ids[positions]==0).sum()),
                             empty=sum(not y[l:l+61].any() for l in starts),
                             repeated=int(y[pts].sum()-len(set(ids[pts])-{0})),
                             events=group(got), gain=group(got-prior), lost=group(prior-got),
                             found=bool(singles(got)), visible=len(singles(set(ids[positions])-seen)),
                             single_windows=sum(bool(w) for w in windows),
                             dense=sum(len(w)>1 for w in windows),
                             dense_full=sum(len(w)>1 and w<=got for w in windows))
    return results
