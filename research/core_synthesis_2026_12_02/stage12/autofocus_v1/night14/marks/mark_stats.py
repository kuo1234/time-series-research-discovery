"""Paired source bootstrap, with a fresh highest-averages allocation on every draw."""
import hashlib
from itertools import combinations

import numpy as np


def tie(key):
    return hashlib.sha256(('14/'+key).encode()).digest()


def refit(keys, cap, demand, reserve, groups, weights):
    """Exactly batch14.allocate, with repeated copies ordered after their own key.

    Sort the possible awards once, stable in frozen tie order. A draw expands
    each award by that source's multiplicity. Locate the last 256-award block
    by binary search, then assign the partial block (including partial ties).
    Output q awards per copy plus one for the first `extra` copies.
    """
    floor = np.minimum(cap, reserve)
    size = len(keys)
    order = sorted(range(size), key=lambda j: tie(keys[j]))
    counts = (cap-floor)[order]
    owner = np.repeat(order, counts)
    denominator = np.arange(1, len(owner)+1)-np.repeat(counts.cumsum()-counts, counts)
    score = np.maximum(1, demand[owner])/denominator
    owner = owner[np.argsort(-score, kind='stable')]
    block = 256
    # The sentinel block also covers the zero-capacity and exact-exhaustion cases.
    nblocks = len(owner)//block+1
    flat = np.arange(len(owner))//block*size+owner
    prefix = np.bincount(flat, minlength=nblocks*size).reshape(-1, size)
    prefix = np.vstack([np.zeros(size, int), prefix[:-1].cumsum(axis=0)])
    owner = np.pad(owner, (0, block*nblocks-len(owner)), constant_values=size).reshape(-1,block)
    grouped = np.array([prefix[:,groups == i].sum(1) for i in range(weights.shape[1])]).T
    for start in range(0, len(weights), 256):
        sl = slice(start, start+256)
        w = weights[sl]
        copies = w[:,groups]
        budget = copies @ (np.minimum(cap,25)-floor)
        lo, hi = np.zeros(len(w), int), np.full(len(w), nblocks, int)
        while np.any(hi-lo > 1):
            mid = (lo+hi)//2
            fit = (grouped[mid]*w).sum(1) <= budget
            lo, hi = np.where(fit, mid, lo), np.where(fit, hi, mid)
        allocated = (prefix[lo]+floor)*copies
        left = budget-(grouped[lo]*w).sum(1)
        ids = owner[lo]
        num = np.take_along_axis(np.pad(copies, ((0,0),(0,1))), ids, axis=1)
        tail = np.clip(left[:,None]-num.cumsum(1)+num, 0, num)
        rows, cols = np.nonzero(tail)
        np.add.at(allocated, (rows, ids[rows,cols]), tail[rows,cols])
        if np.any(allocated.sum(1) != copies @ np.minimum(cap,25)) or np.any(allocated > copies*cap):
            raise ValueError('bootstrap budget drift')
        q, extra = np.divmod(allocated, np.maximum(1,copies))
        yield sl, q, extra


def prefix_counts(t, detail):
    """Lookups for every feasible batch spend, including zero; unique event per file."""
    ids = t.ids[np.asarray(detail['batch_prefix'], int)]
    unique, first = np.unique(ids, return_index=True)
    novelty = np.zeros(len(ids), bool)
    novelty[first] = [j != 0 and j not in t.seen for j in unique]
    repeated = ids > 0
    repeated[first] = False
    sent = np.arange(len(ids)+1)
    def cum(mask):
        return np.r_[0, mask.cumsum()]
    lengths = t.c['size'][ids]
    single = cum(lengths == 1)
    return dict(sent=sent, new_single=single, new_total=cum(novelty),
                new_short2=cum(novelty & (lengths > 1) & (lengths <= 60)),
                new_long=cum(novelty & (lengths > 60)),
                normal=cum(ids == 0), repeats=cum(repeated), zero_files=sent == 0,
                new_single_files=single > 0, fill=np.maximum(0, sent-detail['supply']))


RATIOS = {'recall_single': ('new_single', 'remaining', 1),
          'outside_recall': ('outside_single', 'missing', 1),
          'per100_single': ('new_single', 'sent', 100),
          'normal_per_single': ('normal', 'new_single', 1)}
COSTS = {'normal','normal5','normal61','normal_per_single','repeats','sent','fill','zero_files'}


def divide(a,b):
    return np.divide(a,b,out=np.full(np.shape(a), np.nan),where=b > 0)


def finite(x):
    return float(x) if np.isfinite(x) else 'NA'


class Study:
    def __init__(self, sources, draws=10000):
        labels, self.ix = np.unique(sources, return_inverse=True)
        self.g = g = len(labels)
        self.draws = draws
        self.n = np.bincount(self.ix)
        draw = np.random.default_rng(14).integers(g, size=(draws, g))
        self.leave = [(), *((i,) for i in range(g)), *combinations(range(g), 2)]
        self.w = np.ones((draws+len(self.leave), g), int)
        self.w[:draws] = 0
        np.add.at(self.w, (np.arange(draws)[:,None], draw), 1)
        for i, drop in enumerate(self.leave, draws):
            self.w[i,list(drop)] = 0

    def reallocate(self, rows, rule):
        demand, reserve = rule.split('_')
        keys = [row['key'] for row in rows]
        cap = np.array([row['capacity'] for row in rows])
        needs = np.array([row[demand] for row in rows])
        offsets = (cap+1).cumsum()-cap-1
        ledger = {k: np.concatenate([row['prefix'][k] for row in rows])
                  for k in rows[0]['prefix']}
        totals = {k: np.empty(len(self.w), int) for k in ledger}
        for sl,q,extra in refit(keys, cap, needs, int(reserve), self.ix, self.w):
            copies = self.w[sl][:,self.ix]
            lo = offsets+q
            hi = lo+(extra > 0)
            if sl.start <= self.draws < sl.start+len(q):
                original = q[self.draws-sl.start]
                if any(row['quota'][rule] != v for row,v in zip(rows,original,strict=True)):
                    raise ValueError('full-draw batch replay mismatch')
            for k, lookup in ledger.items():
                totals[k][sl] = ((copies-extra)*lookup[lo]+extra*lookup[hi]).sum(1)
        return totals

    def pair(self, a, b, metric, fresh=None):
        """File means or ratios of totals. Do not turn missing denominators into zero."""
        key, den, scale = RATIOS.get(metric,(metric,None,1))
        def summarize(data, refitted):
            x = np.asarray(data[key], float)
            n = np.ones(len(x)) if den is None else np.asarray(data[den], float)
            sx = np.bincount(self.ix, weights=x)
            sn = np.bincount(self.ix, weights=n)
            def total(k, v):
                return refitted[k] if refitted and k in refitted else self.w @ v
            numerator = total(key,sx)
            denominator = total(den,sn)
            values = divide(numerator*scale,denominator)
            if not np.isclose(values[self.draws], divide(sx.sum()*scale,sn.sum()), equal_nan=True):
                raise ValueError('source reconstruction')
            return (divide(scale*x,n), divide(scale*sx,sn), values, numerator, denominator)
        fa,sa,va,xa,na = summarize(a,fresh)
        fb,sb,vb,xb,nb = summarize(b,None)
        delta, file_diff, src_diff = va-vb, fa-fb, sa-sb
        ix = self.draws
        common = np.isfinite(src_diff)
        positive = np.where(common, src_diff, 0.)
        # Additive contribution for counts; paired source rate difference for ratios.
        contribution = positive if den else np.bincount(self.ix,weights=file_diff)
        order = np.argsort(-contribution,kind='stable')
        top = tuple(sorted(j for j in order[:2] if contribution[j] > 0))
        cut = ix+self.leave.index(top)
        ci = dict(metric=metric, draws=ix, sources=self.g, valid_sources=int(common.sum()),
                  numerator=int(xa[ix]), denominator=int(na[ix]), reference_numerator=int(xb[ix]),
                  reference_denominator=int(nb[ix]), dropped_positive=len(top),
                  drop_top_two_positive=finite(delta[cut]))
        for name, values, source in (('absolute',va,sa), ('reference_mean',vb,sb), ('delta',delta,src_diff)):
            prefix = '' if name == 'delta' else name+'_'
            sample = values[:ix]
            valid = sample[np.isfinite(sample)]
            lo,hi = np.quantile(valid,[.025,.975]) if len(valid) else ('NA','NA')
            ci.update({name:finite(values[ix]), prefix+'low':lo, prefix+'high':hi,
                       prefix+'valid_draws':len(valid),
                       prefix+'equal_source':float(source[common].mean()) if common.any() else 'NA'})
        for name, values in (('file', file_diff), ('source', src_diff)):
            for label, mask in [('positive',values>0), ('negative',values<0), ('zero',values==0),
                                ('undefined',~np.isfinite(values))]:
                ci[name+'_'+label] = int(mask.sum())
        loo = delta[ix+1:ix+1+self.g]
        ok = loo[np.isfinite(loo)]
        ci.update(loo_min=float(ok.min()) if len(ok) else 'NA',
                  loo_max=float(ok.max()) if len(ok) else 'NA',
                  loo_nonpositive=int((ok <= 0).sum()), loo_valid=len(ok))
        dropped = []
        for rank,j in enumerate([*(ix+1+order),cut], 1):
            dropped.append(dict(metric=metric, omitted_rank=rank if rank <= self.g else 'top_two_positive',
                                n=int(self.w[j] @ self.n), omitted=self.g-int(self.w[j].sum()),
                                numerator=int(xa[j]), denominator=int(na[j]), reference_numerator=int(xb[j]),
                                reference_denominator=int(nb[j]), absolute=finite(va[j]),
                                reference_mean=finite(vb[j]), delta=finite(delta[j])))
        worst = np.sort(file_diff[np.isfinite(file_diff)])
        if metric in COSTS:
            worst = worst[::-1]
        tail = [dict(metric=metric, worst_rank=j, delta=v, adverse='higher' if metric in COSTS else 'lower')
                for j,v in enumerate(worst[:10],1)]
        return ci, dropped, tail
