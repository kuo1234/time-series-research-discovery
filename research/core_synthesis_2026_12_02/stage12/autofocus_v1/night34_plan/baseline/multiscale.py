"""Frozen multi-depth interval graph and conditional local measurements."""
import numpy as np

from experts33 import ARMS, check, columns, decode, proposals
from io33 import digest
from nest33 import NEST_ARMS, nested

DEPTHS = (4, 8, 12)
CONTROLS = (*NEST_ARMS, 'INTRA_ONLY', 'L4', 'L8', 'L12', 'DROP4', 'DROP8', 'DROP12', *ARMS[1:])
POLICIES = ('CONTEXT', 'W90', 'W120', 'W180', 'HIGH90', 'HIGH60')
TRACE = 'parent score arm pulse8 state8 child8'
GRAPH = TRACE+' centers high layers widths strength null_max'
PAIR = 'parent graph policy score mirror centers starts third'


def mixture(layers):
    """One event can be explained by any layer. Integrate depth BEFORE decoding."""
    edges = []
    for group in zip(*layers, strict=True):
        k, d, _ = group[0]
        check(all(a == k and b == d for a, b, _ in group), 'different lattices')
        logw = np.logaddexp.reduce([w for _, _, w in group]) - np.log(len(group))
        edges.append((k, d, logw))
    return edges


def intra_only(m, edges):
    """Within-type exclusion with independent types, on ONE phase's lattice."""
    return np.stack([decode(m, edges, name)[j]
                     for j, name in enumerate(('PULSE','STATE','ORDER'))])


def route(n, pulse, event, roles):
    # At least one layer must identify the same pulse in BOTH registrations.
    g = max(0, (n-120)//240)
    ids = np.arange(15, 15+30*g)
    ids = ids[ids*8+100 <= n]  # common legal crop domain, including W180
    dual = pulse.min(axis=1)
    strength = dual.max(axis=0)
    null = []
    if g >= 20:
        for s in (range(1, g) if g <= 64 else (np.arange(1, 64)*g)//64):
            shifted = 15+(ids-15-30*s) % (30*g)
            null.append(np.minimum(pulse[:, 0, ids], pulse[:, 1, shifted]).max())
    cutoff = np.sort(null)[-((len(null)+1)//20)] if null else np.inf
    high = (strength >= .8) & (strength > cutoff)
    picked = []
    # Remaining seats are for local context. This pool never spends a W60 image.
    for strict, priority in ((True, strength), (False, event.min(axis=0))):
        eligible = ids[(high[ids] == strict) & (priority[ids] > 0)]
        for i in eligible[np.argsort(-priority[eligible], kind='stable')]:
            if len(picked) >= (2 if strict else 4):
                break
            if all(abs(j-i) >= 8 for j in picked):
                picked.append(i)
    loc = np.asarray(picked, dtype=np.int64)
    # PULSE, STATE and ORDER need different context. Choose before local images.
    widths = np.array([90, 180, 120])[roles[:, loc].argmax(axis=0)]
    widths[high[loc]] = 60
    return dict(centers=8*loc+4, high=high[loc], layers=dual[:, loc].argmax(axis=0),
                widths=np.array(widths, np.int64), strength=strength[loc],
                null_max=np.asarray(null, dtype=float))


def scan(data, arm='MIX'):
    n = data['n']
    check(n.shape == () and n.dtype.kind in 'iu' and int(n) > 0, 'n')
    check(arm in ('MIX', *CONTROLS), 'arm')
    n = int(n)
    size = (n+7)//8
    pulse = np.zeros((3, 2, size))
    event = np.zeros((2, size))
    counts = np.zeros(size)
    roles = np.zeros((3, size))
    children = np.zeros(size)
    for phase in range(2):
        g = max(0, (n-phase*120)//240)
        x = columns(data[f'phase{phase}'], (3, g, 15, 30))
        if not g:
            continue
        offset = 15*phase
        sl = slice(offset, offset+30*g)
        selected = [j for j,l in enumerate(DEPTHS)
                    if arm != f'DROP{l}' and (not arm.startswith('L') or arm == f'L{l}')]
        layers = [proposals(x[j]) for j in selected]
        if arm == 'MIX':
            for j, edges in enumerate(layers):
                pulse[j, phase, sl] = np.repeat(decode(15*g, edges)[0], 2)
        edges = mixture(layers)
        if arm in NEST_ARMS:
            occ, child = nested(15*g, edges, arm)
            children[sl] += np.repeat(child, 2)
        elif arm == 'INTRA_ONLY':
            occ = intra_only(15*g, edges)
        else:
            occ = decode(15*g, edges, arm if arm in ARMS else 'JOINT')
        if arm in ('FREE','INTRA_ONLY'):
            v = 1-np.prod(1-occ, axis=0)
        elif arm == 'MAX':
            v = occ.max(axis=0)
        else:
            v = np.clip(occ.sum(axis=0), 0., 1.)
        roles[:, sl] += np.repeat(occ, 2, axis=1)
        event[phase, sl] = np.repeat(v, 2)
        counts[sl] += 1
    score = np.repeat(event.sum(axis=0) / np.maximum(counts, 1), 8)[:n]
    result = dict(parent=np.array(digest(data)), score=score, arm=np.array(arm))
    if arm in ('MIX', 'INTRA_ONLY', *NEST_ARMS):
        # Union coverage counts the parent only. Location includes the inner pulse.
        den = np.maximum(counts, 1)
        result.update(pulse8=(roles[0]+children)/den, state8=roles[1]/den, child8=children/den)
    if arm == 'MIX':
        result.update(route(n, pulse, event, roles))
    return result


def requests(main, policy):
    check(main['arm'].item() == 'MIX' and policy in POLICIES, 'policy or parent')
    h, c = main['high'], main['centers']
    check(h.dtype == bool and h.shape == c.shape and h.sum() <= 2 and len(c) <= 4
          and np.all(c % 8 == 4) and np.all(np.diff(np.sort(c)) >= 64)
          and np.all((c >= 90) & (c+96 <= len(main['score']))), 'illegal center')
    take = h if policy.startswith('HIGH') else ~h
    widths = main['widths'][take] if policy == 'CONTEXT' else np.full(
        take.sum(), int(policy.removeprefix('HIGH').removeprefix('W')), dtype=np.int64)
    check(np.isin(widths, (60,) if policy == 'HIGH60' else (90,120,180)).all(), 'width')
    if policy == 'HIGH60' and h.any():
        null = main['null_max']
        strength = main['strength'][take]
        check(len(null) >= 19 and np.all(strength >= .8)
              and np.all(strength > np.sort(null)[-((len(null)+1)//20)]), 'weak W60')
    left = c[take]-widths//2
    return np.column_stack((widths, left, left+widths//30))


def ranks(view):
    # [3,15,30] -> per-layer local turn ranks. Ties share the lower rank.
    x = view[:, :, :15]
    e = np.linalg.norm(x[:, 1:-1]-.5*(x[:, :-2]+x[:, 2:]), axis=2)
    return np.sum(e[:, :, None] > e[:, None, :], axis=2)/12.


def validate(packet, parent, starts):
    check(packet['parent'].item() == digest(parent)
          and packet['starts'].dtype.kind == 'i' and np.array_equal(packet['starts'], starts),
          'wrong crop order, geometry or parent')
    return columns(packet['views'], (len(starts), starts.shape[1]-1, 3, 15, 30))


def pair(main, policy, packet):
    starts = requests(main, policy)
    views = validate(packet, main, starts)
    mask = main['high'] == policy.startswith('HIGH')
    centers = main['centers'][mask]
    score, mirror = main['score'].copy(), main['score'].copy()
    third = []
    for c, layer, (w,a,b), crops in zip(centers, main['layers'][mask], starts, views):
        offsets = np.arange(c-4, c+4)
        values = []
        for start, view in zip((a,b), crops):
            col = (offsets-start)//(w//15)
            values.append(ranks(view)[:, col-1])
        common = np.minimum(*values)
        # Preserve an independent depth's proposal in HIGH. No vote required.
        v = common[layer] if policy.startswith('HIGH') else common.max(axis=0)
        p = score[c-4:c+4]
        check(np.all(p == p[0]), 'parent cell')
        delta = p[0]*(1-p[0])*(v-v.mean())
        mirror[c-4:c+4] += delta[::-1]
        p += delta
        if policy == 'HIGH60':
            top = offsets[v == 1.]
            if len(top) == 2 and top[1] == top[0]+1:
                # One new image. Place the boundary between the surviving points.
                third.append((c, layer, top[1]))
    return dict(parent=np.array(digest(packet)), graph=np.array(digest(main)),
                policy=np.array(policy), score=score,
                mirror=mirror, centers=centers, starts=starts,
                third=np.asarray(third, np.int64).reshape(-1,3))


def split_requests(result):
    check(result['policy'].item() == 'HIGH60', 'third requires HIGH60')
    c, layer, right = result['third'].T
    check(len(c) <= 2 and len(set(c)) == len(c) and np.isin(c,result['centers']).all()
          and np.isin(layer, range(3)).all() and np.isin(right-c, [-3,-1,1,3]).all(),
          'split geometry')
    return np.column_stack((np.full(len(c),60,dtype=np.int64),right-28))


def split(result, packet):
    starts = split_requests(result)
    views = validate(packet, result, starts)
    score = result['score'].copy()
    mirror = score.copy()
    for (_, layer, right), (view,) in zip(result['third'], views):
        a, b = ranks(view)[layer, 5:7]  # columns 6 and 7
        p = score[right-1]
        check(p == score[right], 'pair not tied')
        step = p*(1-p)*(b-a)
        score[right-1:right+1] += [-step, step]
        mirror[right-1:right+1] += [step, -step]
    return dict(parent=np.array(digest(packet)), graph=result['graph'], score=score, mirror=mirror,
                centers=result['centers'])


def combine(main, context, high, policy):
    """Reuse disjoint cells. No new crops or replacement of an entire file."""
    check(policy in ('HIGH90','HIGH60','SPLIT'), 'fine policy')
    check(context['policy'].item() == 'CONTEXT', 'context policy')
    check(context['graph'].item() == high['graph'].item() == digest(main), 'different graph')
    if policy == 'SPLIT':
        check('policy' not in high, 'expected split')
    else:
        check(high['policy'].item() == policy, 'fine input')
    score = main['score'].copy()
    for branch, mask in ((context,~main['high']), (high,main['high'])):
        c = main['centers'][mask]
        check(np.array_equal(branch['centers'],c), 'centers')
        ix = c[:,None]+np.arange(-4,4)
        v = branch['score']
        check(v.shape == score.shape and np.isfinite(v).all() and (v >= 0).all()
              and (v <= 1).all(), 'scores')
        score[ix] = v[ix]
        check(np.count_nonzero(v != main['score']) == np.count_nonzero(v[ix] != main['score'][ix]),
              'unexpected changes')
    return dict(score=score, centers=main['centers'],
                parent=np.array([digest(d) for d in (main,context,high)]))
