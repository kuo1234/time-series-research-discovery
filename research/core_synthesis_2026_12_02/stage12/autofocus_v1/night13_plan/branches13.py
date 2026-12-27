"""Blind CPU arms for NIGHT13. Zero-based, half-open, one file at a time."""
import numpy as np
from scipy.ndimage import maximum_filter1d
import rank13 as r
import shared12 as s

MAPS = 'd w2 c c2 deep fine local ink'.split()
INPUTS = set(MAPS) | {'R6', 'R7', 'boxes'}


def top(v, legal, k, gap=1):
    ids = np.flatnonzero(legal)
    if not len(ids) or k == 0:
        return []
    out = []
    for p in ids[np.argsort(-v[ids], kind='stable')]:
        if all(abs(p-q) >= gap for q in out):
            out.append(int(p))
            if len(out) == k:
                break
    return out


def put(base, delta, where):
    z = base.copy()
    if len(where):
        z[where] += delta[where]
    return z


def singleton(x):
    # Contrast to flanks on the VISUAL ink residual only. No raw sequence.
    ink = x['ink']
    a = np.pad(ink, 8, mode='edge')
    flanks = np.stack([a[8+j:8+j+len(ink)] for j in (-8,-6,-4,-3,3,4,6,8)])
    residual = np.maximum(ink - np.median(flanks, axis=0), 0)
    fine = np.minimum(r.midrank(x['fine']), r.midrank(x['local']))
    score = .50*r.midrank(residual) + .25*r.midrank(ink) + .25*fine
    peak = score == maximum_filter1d(score, size=3, mode='nearest')
    active = peak & (ink > 0) & (residual > 0) & (fine >= .90) & (score >= .97)
    return score, active, fine


def long_sites(x):
    q = np.minimum.reduce([r.midrank(x[k]) for k in ('c','c2','deep')])
    band = r.eligible(q)
    # Weight the sustained interior; a weak link splits regions even if narrow.
    weight = np.zeros_like(q)
    centers = []
    for a,b in r.runs(band):
        left = np.arange(1, b-a+1)
        weight[a:b] = np.minimum(1, np.minimum(left, left[::-1])/31) * (q[a:b]-.70)/.30
        centers.append((int(a + weight[a:b].argmax()), [int(a),int(b)]))
    return weight, band, sorted(centers, key=lambda row: -weight[row[0]])[:5]


def placebos(w, band, lock, perm):
    """Keep run lengths and at least one intervening zero. No rejection sampling."""
    ranges = r.runs(band)
    rng = np.random.default_rng(13)
    mask = np.zeros_like(band)
    shuffled = w.copy()
    lengths = []
    for a,b in ranges:
        if not np.array_equal(np.sort(perm[a:b]), np.sort(w[a:b])):
            raise ValueError('PERM changed the band histogram')
        ids = a+np.flatnonzero(~lock[a:b])
        shuffled[ids] = w[rng.permutation(ids)]
        lengths.append(int(b-a))
    if lengths:
        lengths.sort(reverse=True)
        k = len(lengths)
        gaps = rng.multinomial(len(w)-sum(lengths)-k+1,np.full(k+1,1/(k+1)))
        start = int(gaps[0])
        for length,space in zip(lengths,gaps[1:]):
            mask[start:start+length] = True
            start += length+1+int(space)
    if sorted(b-a for a,b in r.runs(mask))!=sorted(lengths):
        raise ValueError('placebo geometry')
    _,placebo = r.local_reorder(w,mask,lock)
    return placebo,shuffled,int((mask&~lock).sum()),bool(np.array_equal(mask,band))


def marks(x, boxes, score, active, fine):
    # Reuse NIGHT12 window lists exactly. Window starts and marks are absolute.
    old = s.predict({k:x[k] for k in s.KEYS}, boxes)
    first = old['first']['peak']
    free = np.ones(len(score), dtype=bool)
    for a,b in boxes:
        free[a:b] = False
    in_box = ~free
    free[first[0]:first[0]+61] = False
    payload = {}
    for name in ['context','group','single','m2']:
        starts = [a for a,_ in old['arms'][name][:5]]
        inside = np.zeros_like(free)
        for a in starts:
            inside[a:a+61] = True
        if inside.sum() != 61*len(starts) or (inside & ~free).any():
            raise ValueError('window overlap')
        compare = {}
        for method,v,gap in [('ink3',x['ink'],3), ('clip3',fine,3),
                             ('s3',score,3), ('s2',score,2), ('s1',score,1)]:
            compare[method] = [a+j for a in starts for j in top(
                v[a:a+61], np.ones(61, bool), 5, gap)]
        compare['shift'] = [a+(j+30)%61 for a in starts for j in top(
            score[a:a+61], np.ones(61, bool), 5, 2)]
        compare['uniform'] = [a+j for a in starts for j in (6,18,30,42,54)]
        k = 5*len(starts)
        compare['pool'] = top(score, inside, k, 2)
        compare['reject'] = top(score, inside & active, k, 2)
        m = len(compare['reject'])
        compare['budget_s'] = compare['pool'][:m]
        compare['budget_ink'] = top(x['ink'], inside, m, 2)
        compare['budget_clip'] = top(fine, inside, m, 2)
        for arm,points in compare.items():
            if len(points) != (m if arm.startswith('budget_') or arm == 'reject' else k):
                raise ValueError('mark count')
            if len(set(points)) != len(points) or not inside[points].all():
                raise ValueError('mark positions')
        payload[name] = dict(starts=starts, marks=compare)
    # Same number of dots, different inspection footprint. No window claim.
    free_ids = top(score, free, 25, 2)
    extra = dict(free=free_ids, free_ink=top(x['ink'], free, 25, 2),
                 free_clip=top(fine, free, 25, 2), free_w2=top(x['w2'], free, 25, 2),
                 free_reject=top(score, free & active, 25, 2))
    # A fixed total of at most 25 extra marks, allowing inside-box repairs.
    mixed = free | in_box
    k = len(top(score, mixed, 25, 2))
    split = top(score, in_box, min(5,k), 2)
    clear = free.copy()
    for j in split:
        clear[max(0,j-1):j+2] = False
    split += top(score, clear, k-len(split), 2)
    joint = dict(all_s=top(score,mixed,k,2), all_ink=top(x['ink'],mixed,k,2),
                 all_clip=top(fine,mixed,k,2), split=split,
                 all_reject=top(score,mixed & active,k,2))
    return dict(first=first, windows=payload, direct=extra, joint=joint)


def predict(inputs):
    if set(inputs) != INPUTS:
        raise ValueError('only frozen visual fields and M2 geometry allowed')
    x = {k:np.asarray(inputs[k], dtype=np.float64) for k in MAPS+['R6','R7']}
    n = len(x['d'])
    if n < 61 or any(v.shape != (n,) or not np.isfinite(v).all() for v in x.values()):
        raise ValueError('expected aligned finite maps')
    boxes = np.asarray(inputs['boxes'])
    if (boxes.ndim != 2 or boxes.shape[1] != 2 or boxes.dtype.kind not in 'iu'
            or not len(boxes) or (boxes[:-1,1] >= boxes[1:,0]).any()):
        raise ValueError('expected disjoint original boxes')
    curves, diag = r.predict(x)
    curves['R7'] = x['R7'].copy()
    span = max(1,n//100)
    curves['N2'] = x['R7']-.25*r.bi(x['R7']-x['d'],span)
    curves['U2'] = x['R6']-r.bi(x['R6']-x['d'],span)
    score, active, fine = singleton(x)
    weight, band, long_list = long_sites(x)
    w = x['w2']
    selected = top(score, active, 25, 2)
    scale = float(np.ptp(w))
    short = put(np.zeros_like(w), .05*scale*score, selected)
    lock = (fine >= .975) & (fine == maximum_filter1d(fine, 9, mode='nearest'))
    lift = .05*scale*weight
    lift[lock] = 0
    base = curves['PERM']
    curves.update(C_LONG=base+lift, C_SHORT=base+short, C_JOINT=base+lift+short,
                  C_SHIFT=base+lift+np.roll(short,n//2), S_ONLY=w+short)
    for name,control in [('C_CLIP',fine),('C_INK',x['ink'])]:
        ids = top(control, np.ones(n,bool), len(selected), 2)
        change = np.zeros_like(w)
        change[ids] = short[selected]
        curves[name] = base+lift+change
    curves['PLACEBO'],curves['SHUFFLE'],free,same = placebos(w,band,lock,base)
    diag.update(placebo_free=free, placebo_same=same)
    # Independent amplitude and number of sites for each single-evidence short path.
    for name,signal in [('C_FONLY',fine),('C_IONLY',r.midrank(x['ink']))]:
        allowed = (signal >= .975) & (signal == maximum_filter1d(signal,3,mode='nearest'))
        if name=='C_IONLY':
            allowed &= x['ink'] > 0
        ids = top(signal,allowed,25,2)
        curves[name] = put(base+lift,.05*scale*signal,ids)
        diag[name+'_sites'] = len(ids)
    for name,v in curves.items():
        if not np.isfinite(v).all():
            raise ValueError(name)
    diag.update(short_sites=len(selected), joint_sites=int((lift*short > 0).sum()),
                long_sites=int((lift > 0).sum()), constant=bool(scale == 0))
    review = marks(x, boxes, score, active, fine)
    return curves, dict(diag=diag, review=review, targets=dict(
        short=selected, long=[p for p,_ in long_list], bands=[ab for _,ab in long_list],
        outside=review['direct']['free'][:5]))
