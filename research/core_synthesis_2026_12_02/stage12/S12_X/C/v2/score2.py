"""CPU: v2 cycle scores from cached column features. Score of a tuple goes to its last cycle."""
import json, os, sys, time
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
out_dir = here/'scores'


def dist(q, ref):
    q = q.reshape(len(q), -1).astype(np.float64)
    ref = ref.reshape(len(ref), -1).astype(np.float64)
    mu = ref.mean(0)
    q, ref = q-mu, ref-mu  # cancels in the difference; numerical only
    a, b = np.einsum('ij,ij->i', q, q), np.einsum('ij,ij->i', ref, ref)
    return np.maximum(0, (a[:, None]+b[None]-2*q@ref.T)/q.shape[1])


def tuple_scores(n, r, k, blocks):
    """blocks[m] = distance matrix between query cycle i+m and reference cycle j+m (i,j tuple starts)."""
    nq, nr = n-k+1, r-k+1
    d = sum(b[:nq, :nr] for b in blocks)/len(blocks)
    mask = np.abs(np.arange(nq)[:, None]-np.arange(nr)) >= k
    v = np.where(mask, d, np.inf).min(1)
    v[~mask.any(1)] = np.nan
    test = mask[r-k+1:]
    legal = dict(refs=nr, fraction=float(test.mean()), empty=float((~test.any(1)).mean()), fallback=0)
    return np.r_[np.full(k-1, np.nan), v], legal


def arms(col1, col3, col5, r):
    n = len(col1)
    out, legal = {}, {}

    def add(name, k, blocks):
        out[name], legal[name] = tuple_scores(n, r, k, blocks)

    full = dist(col1, col1[:r])  # full[t, s] = d(cycle t, cycle s)
    shifted = lambda m, d=full: d[m:, m:]
    if r >= 2:
        add('C0s', 2, [shifted(1)])                       # current cycle only, pair references
        diff = np.diff(col1, axis=0)
        add('C1s', 2, [dist(diff, diff[:r-1])])
        add('C2s', 2, [shifted(0), shifted(1)])
    pooled = {15: full, 5: dist(col1.reshape(n, 5, 3, -1).mean(2), col1[:r].reshape(r, 5, 3, -1).mean(2)),
              3: dist(col1.reshape(n, 3, 5, -1).mean(2), col1[:r].reshape(r, 3, 5, -1).mean(2))}
    for k, names, cols, long_col in [(3, ('C3', 'C3p5'), (15, 5), col3), (5, ('C5x15', 'C5p3'), (15, 3), col5)]:
        if r < k:
            continue
        for name, c in zip(names, cols):
            add(name, k, [shifted(m, pooled[c]) for m in range(k)])
        if long_col is not None:
            assert len(long_col) == n-k+1
            add('L'+str(k), k, [dist(long_col, long_col[:r-k+1])])
    return out, legal


def save(name, e, y, cut, p, col, extra):
    t = time.process_time()
    r = int((e <= cut).sum()-1)
    out, legal = arms(col[1], col.get(3), col.get(5), r)
    out_dir.mkdir(exist_ok=True)
    labels = extra.pop('labels', {})
    np.savez_compressed(out_dir/f'{name}.npz', e=e, y=y, **out, **{'y_'+k: v for k, v in labels.items()})
    (out_dir/f'{name}.json').write_text(json.dumps(dict(cut=int(cut), p=int(p), r=r, legal=legal,
        cpu_s=time.process_time()-t, **extra)))
    print(name, r, sorted(out), flush=True)


def synthetic():
    from synth import samples
    for name, x, y, cut, p, e, kind, labels, ev in samples():
        col = {k: np.load(here/f'cache/{name}_{k}.npy') for k in (1, 3, 5)}
        save(name, e, y, cut, p, col, dict(kind=kind, event_cycle=int(ev), labels=labels,
                                            window=None))


def real():
    from TSB_AD.utils.slidingWindows import find_length_rank
    os.chdir(here.parent)  # v1 inputs() reads selected.csv / periods.csv from C/
    from encode import inputs
    for name, x, y, cut, p, e, group in inputs(True):
        col = {}
        for k in (1, 3, 5):
            path = Path(f'cache/{name}_{k}.npy')
            if path.exists():
                g = np.load(path, mmap_mode='r')
                col[k] = np.concatenate([g[i:i+64].mean(1) for i in range(0, len(g), 64)])
        save(name, e, y, cut, p, col, dict(group=group,
             window=int(find_length_rank(x[cut:, None], rank=1)), T=len(x)))


if __name__ == '__main__':
    {'synth': synthetic, 'real': real}[sys.argv[1]]()
