"""D28 masks only. Perform one blind transaction at a time on a private copy."""
import numpy as np
from vision28 import runs, vector


def bitmask(x,n):
    z = np.asarray(x)
    if z.dtype.kind!='b' or z.shape!=(n,):
        raise ValueError('boolean mask')
    return z


def run_delta(mask,add,remove):
    """Exact net change of predicted runs, including neighbors altered together."""
    if set(add)&set(remove) or len(set(add))!=len(add) or len(set(remove))!=len(remove):
        raise ValueError('duplicate')
    edit = {i:True for i in add}
    edit.update({i:False for i in remove})
    if any(i<0 or i>=len(mask) or mask[i]==edit[i] for i in edit):
        raise ValueError('invalid transaction')
    boundary = {k for i in edit for k in (i,i+1) if k<len(mask)}
    def starts(t,changes):
        return int(changes.get(t,mask[t]) and (t==0 or not changes.get(t-1,mask[t-1])))
    return sum(starts(t,edit)-starts(t,{}) for t in boundary)


def exchange(base,priority,fixed,parents,offers,mode='pair',limit=None):
    """Preserve one original peak per run; require <=0 run change in single/pair modes.
    Pair search is local and greedy, not a combinatorial optimum.
    """
    v = vector(priority)
    n = len(v)
    b = bitmask(base,n)
    f = bitmask(fixed,n)
    block = f|bitmask(parents,n)|(v==v.max())
    proposed = np.asarray(offers)
    if (mode not in ('free','single','pair') or proposed.ndim!=1
            or (proposed.size and proposed.dtype.kind not in 'iu')
            or (proposed<0).any() or (proposed>=n).any()
            or len(np.unique(proposed))!=len(proposed)):
        raise ValueError('offers or mode')
    if limit is not None and (not isinstance(limit,(int,np.integer)) or limit<0):
        raise ValueError('limit')
    donors = []
    for a,r in runs(b):
        p = a+np.argmax(v[a:r])
        pool = [int(t) for t in (a,r-1) if t!=p and not block[t]]
        if pool:
            donors.append(min(pool,key=lambda t:(v[t],-t)))
    donors.sort(key=lambda t:(v[t],-t))
    entry = [int(i) for i in proposed if not f[i] and not b[i]]
    m,paid,log = b.copy(),0,[]
    cap = len(donors) if limit is None else min(len(donors),limit)
    # Pair a rejected isolated offer with a future gap closure.
    used = set()
    for j,t in enumerate(entry):
        if j in used:
            continue
        if paid>=cap:
            log.append(('limit',[t],[],0))
            continue
        add,remove = [t],donors[paid:paid+1]
        d = run_delta(m,add,remove)
        if mode=='pair' and d>0 and cap-paid>=2:
            for k in range(j+1,min(len(entry),j+17)):
                if k in used:
                    continue
                h = entry[k]
                if not (0<h<n-1 and m[h-1] and m[h+1]):
                    continue
                supply = donors[paid:paid+2]
                alt = run_delta(m,[t,h],supply)
                if alt<=0:
                    add,remove,d = [t,h],supply,alt
                    used.add(k)
                    break
        if d>0 and mode!='free':
            log.append(('runs',add,remove,d))
            continue
        m[add],m[remove] = True,False
        paid += len(add)
        log.append(('paid',add,remove,d))
    if (b.sum()!=m.sum() or (m[f]!=b[f]).any() or (m&~b).sum()!=paid
            or len(runs(m))-len(runs(b))!=sum(d for tag,_,_,d in log if tag=='paid')):
        raise RuntimeError('payment or topology ledger')
    return m,dict(eligible=len(entry),donors=len(donors),entered=paid,
                  skipped_locked=int(f[proposed.astype(int)].sum()),
                  skipped_old=int((b&~f)[proposed.astype(int)].sum()),transactions=log)


def offers28(objects, u, mode='both'):
    """Never use estimated truth lengths. Each eligible anchor proposes one position."""
    fine = vector(u)
    if mode not in ('both','unresolved','short','uncertain'):
        raise ValueError('entry class')
    pool = [o for o in objects if (o.kind in ('unresolved','short') if mode=='both'
                                  else o.kind==mode)]
    if any(not 0<=o.anchor<len(fine) for o in pool):
        raise ValueError('axis')
    order = sorted(pool,key=lambda o:(-o.confidence,-fine[o.anchor],o.anchor))
    return np.array(list(dict.fromkeys(o.anchor for o in order)),dtype=np.int64)
