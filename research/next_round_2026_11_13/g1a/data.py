"""Synthetic feature fixtures; not CLIP or time-series evidence."""
import numpy as np

def derangement(n, rng):
    if n < 2:
        raise ValueError('derangement requires at least two rows')
    while True:
        p = rng.permutation(n)
        if np.all(p != np.arange(n)):
            return p

def sample(scenario, n, seed):
    rng = np.random.default_rng(seed)
    if scenario == 'linear_relation':
        a = rng.normal(size=(n,2))
        b = a + rng.normal(scale=.15, size=(n,2))
    elif scenario == 'nonlinear_relation':
        t = rng.uniform(-np.pi,np.pi,n)
        a = (1+rng.normal(scale=.05,size=n))[:,None]*np.column_stack([np.cos(t),np.sin(t)])
        u = 2*t+rng.normal(scale=.1,size=n)
        b = (1+rng.normal(scale=.05,size=n))[:,None]*np.column_stack([np.cos(u),np.sin(u)])
    elif scenario in ('independent_null','marginal_shift'):
        a, b = rng.normal(size=(2,n,2))
    else:
        raise ValueError(scenario)
    return np.column_stack([a,b])

def fixture(scenario, seed):
    streams = np.random.SeedSequence(seed).spawn(5)
    ref = sample(scenario,1024,streams[0])
    cal = sample(scenario,512,streams[1])
    original = sample(scenario,1024,streams[2])
    test = original.copy()
    rng = np.random.default_rng(streams[3])
    idx = rng.permutation(1024)[:512]
    labels = np.zeros(1024,dtype=np.int8)
    labels[idx] = 1
    if scenario == 'marginal_shift':
        test[idx,2] += 3
    else:
        test[idx,2:] = original[idx[derangement(len(idx),rng)],2:]
        # Compare row multisets, not just each coordinate's marginal.
        order = lambda x: x[np.lexsort(x.T[::-1])]
        np.testing.assert_array_equal(order(test[:,2:]),order(original[:,2:]))
        np.testing.assert_array_equal(test[:,:2],original[:,:2])
    return ref, cal, test, labels, original


def relation_diagnostic(scenario, x):
    """Generator-truth diagnostic only; never passed to a detector or pair filter."""
    if scenario not in ('linear_relation', 'nonlinear_relation'):
        return {'applicable': False}
    a, b = x[:, :2], x[:, 2:]
    if scenario == 'linear_relation':
        expected, radius = a, .30
    else:
        angle = 2 * np.arctan2(a[:, 1], a[:, 0])
        expected = np.column_stack([np.cos(angle), np.sin(angle)])
        radius = .20
    distance = np.linalg.norm(b - expected, axis=1)
    return dict(applicable=True, radius=radius, rows=len(x),
                fraction_within_radius=float(np.mean(distance <= radius)),
                median_distance=float(np.median(distance)))
