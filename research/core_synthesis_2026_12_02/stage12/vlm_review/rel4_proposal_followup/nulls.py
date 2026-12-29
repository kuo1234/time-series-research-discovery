"""Post-opening only. Chance baselines for exact target hits, not protected adoption."""
from math import comb
import numpy as np


def distribution(windows, mode="uniform"):
    """Input rows (local ordered proposals, local target set), zero-based 0..60.

    Fix each realized count k, including zero. Independently randomize each
    window. 'shift' preserves the two-point circular separation.
    """
    if mode not in ("uniform","shift"):
        raise ValueError("null")
    pmf = np.ones(1)
    actual = 0
    for proposed, target in windows:
        t = set(target)
        p = tuple(proposed)
        k = len(p)
        if len(set(p))!=k or k>2 or not (t|set(p))<=set(range(61)):
            raise ValueError("local indices")
        actual += len(t.intersection(p))
        if not k or not t:
            continue
        if mode=="uniform":
            counts = [comb(len(t),i)*comb(61-len(t),k-i) for i in range(k+1)]
        else:
            counts = [0]*(k+1)
            for d in range(61):
                counts[sum((x+d)%61 in t for x in p)] += 1
        pmf = np.convolve(pmf,np.asarray(counts,dtype=float)/sum(counts))
    if abs(pmf.sum()-1)>1e-9:
        raise ValueError("PMF")
    return actual, float(np.dot(pmf,np.arange(len(pmf)))), float(pmf[actual:].sum()), pmf


def within_file(blocks, draws=10000):
    """Shuffle ordered lists over the five windows of the same file, including abstentions.

    blocks is in fixed private key order. Each block is five (proposals, target)
    pairs in time order; ONLY local coordinates are accepted. This placebo keeps
    within-file index preferences. It does not preserve the query-specific k.
    """
    rng = np.random.default_rng(4218436)
    count = np.zeros(draws,dtype=np.int64)
    actual = 0
    for block in blocks:
        if len(block)!=5:
            raise ValueError("five windows")
        distribution(block)
        score = np.array([[len(set(p)&set(t)) for p,_ in block] for _,t in block])
        actual += int(np.trace(score))
        if score.any():
            perm = rng.permuted(np.tile(np.arange(5),(draws,1)),axis=1)
            count += score[np.arange(5),perm].sum(axis=1)
    return actual, float(count.mean()), (1+int((count>=actual).sum()))/(draws+1)
