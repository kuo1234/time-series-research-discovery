"""One fixed, series-local rule. No fitted parameters or access to other groups."""
import json
import numpy as np

from diagnose import windows, order, peaks


def proposals(x, z, starts, s, idx, trace):
    cut = starts[0]
    a, b = (v[:cut][np.isfinite(v[:cut])] for v in (x,z))
    test = z[cut:starts[-1]+240]
    if not len(a) or not len(b) or not np.isfinite(test).any():
        return [None]
    mx = test[np.isfinite(test)].max()
    pct = (b <= mx).mean()
    margin = np.diff(np.quantile(a,[.25,.75]))[0]/4
    options = []
    for t in np.flatnonzero(test==mx)+cut:
        cover = idx[(starts[idx]<=t)&(starts[idx]+240>t)]
        if not options:
            trace.update(peak=t,pct=pct,margin=margin,
                         gap=s[idx[0]]-s[cover[0]] if len(cover) else None)
        if pct>=.99 and len(cover) and s[idx[0]]-s[cover[0]] <= margin:
            options.extend(cover[s[cover]==s[cover[0]]])
        else:
            options.append(None)
    return options


def alternatives(s, idx, k, forced):
    # Branch only when tied entrants can change the selected set.
    def visit(left, chosen):
        while len(chosen)<k:
            n = np.searchsorted(-s[left],-s[left[0]],side='right')
            if n>1:
                for i in left[:n]:
                    yield from visit(left[abs(left-i)>=2],chosen+[i])
                return
            i = left[0]
            chosen = chosen+[i]
            left = left[abs(left-i)>=2]
        yield chosen
    for i in forced:
        yield from visit(idx,[]) if i is None else visit(idx[abs(idx-i)>=2],[i])


def evaluate(row, starts, ev, xs, k, ref):
    s = windows(xs[0], starts)
    idx = order(s)
    out = dict(row,K=k,invalid=json.dumps(np.flatnonzero(~np.isfinite(s)).tolist()),
               peak=None,pct=None,margin=None,gap=None)
    opts = proposals(*xs,starts,s,idx,out)
    late = np.lexsort((-starts,-s))
    late = late[np.isfinite(s[late])]
    tied = bool(np.any(np.diff(s[idx])==0))

    def pick(o, first):
        selected = peaks(starts,s,o if first is None else np.r_[first,o],k)
        assert len(selected)==k
        return selected

    def measure(selected):
        st = starts[selected]
        hits = (st[:,None]<ev[:,1]) & (st[:,None]+240>ev[:,0])
        return hits.any(0), int((~hits.any(1)).sum())

    for arm,choices in [('base',[None]),('rule',opts)]:
        chosen = pick(idx,choices[0])
        hit, normal = measure(chosen)
        if arm=='base':
            assert starts[chosen].tolist()==json.loads(ref['starts']), row['id']
            assert hit.sum()==int(ref['event_hits'] or 0)
            base = hit
        else:
            out.update(gain=int((hit&~base).sum()),loss=int((base&~hit).sum()))
        low = high = int(hit.sum())
        if tied or len(choices)>1:
            values = [int(measure(c)[0].sum()) for c in alternatives(s,idx,k,choices)]
            low, high = min(values),max(values)
        out[arm] = int(hit.sum())
        out[arm+'_starts'] = json.dumps(starts[chosen].tolist())
        out[arm+'_normal'] = normal
        out[arm+'_late'] = int(measure(pick(late,choices[-1]))[0].sum())
        out[arm+'_min'],out[arm+'_max'] = low,high
    return out
