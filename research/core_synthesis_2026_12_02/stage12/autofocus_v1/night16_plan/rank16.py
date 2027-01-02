"""One-file proposals from sealed visual score maps, with no labels or lookups."""
import numpy as np
from scipy.ndimage import maximum_filter1d
from base16 import old, require

SCALES = (8, 30, 60)
LIBRARY = ("J14", "R_IN", "R_OUT", "R15", "R_TAPER", "R_ALL")
EXTENDED = ("J14", "R_FLOOR", "L8", "L30", "L60", "R16")
NAMES = ("M2", "J14", "R_FLOOR", "R15", "R_IN", "R_OUT", "R_TAPER", "R_ALL",
         "L8", "L30", "L60", "R16", "R_NOF", "R_SHIFT", "R_PICK", "R_PICK16", "R_SAFE16")


def shoulders(w, q, band, radius):
    """Min of left/right means, center excluded. Never bridge a band gap."""
    n = len(w)
    idx = np.arange(radius, n-radius)
    valid = np.zeros(n, bool)
    target = np.zeros(n, float)
    if not len(idx):
        return target, valid
    def sides(values):
        c = np.r_[0., np.cumsum(values, dtype=float)]
        return np.minimum(c[idx]-c[idx-radius], c[idx+radius+1]-c[idx+1]) / radius
    # A supported interval alone is insufficient; both flanks must persist.
    valid[idx] = band[idx] & (sides(band) == 1.) & (sides(q) >= .80)
    target[idx] = sides(w)
    return target, valid


def route(curves, proxy, library=LIBRARY):
    """Blind six-arm selector. Equal vote per 61-sample tile at three budgets."""
    values, n = {}, len(proxy)
    tile = np.arange(0, n, 61)
    for name in library:
        order = np.argsort(-curves[name], kind="stable")
        parts = []
        for fraction in (.01, .05, .10):
            considered = order[:max(1, int(fraction*n))]
            vote = np.zeros(n)
            vote[considered] = proxy[considered]
            parts.append(float(np.maximum.reduceat(vote, tile).mean()))
        values[name] = parts
    # Equal weights; first maximum is J14 on a full tie.
    return max(library, key=lambda name: sum(values[name])), values


def predict(x, parents):
    prev, info = old.rank(x, parents)
    j, w, floor = parents["J14"], parents["W2"], prev["R_FLOOR"]
    q, band = old.support(x)
    f = np.minimum(old.mid(x["fine"]), old.mid(x["local"]))
    lock = ((f >= .975) & (f == maximum_filter1d(f, 9, mode="nearest"))) | (j > parents["P1_CORE"])
    locked = maximum_filter1d(lock.astype(np.uint8), 9, mode="constant") > 0
    free = band & ~locked
    require(np.all(floor >= j) and np.array_equal(floor[~free], j[~free]), "floor mask")
    curves = {a: parents[a] for a in ("M2", "J14")}
    curves.update({a: prev[a] for a in NAMES[2:8]})
    delta, scale = np.zeros(len(j)), np.zeros(len(j), dtype=np.int16)
    for h in SCALES:
        target, valid = shoulders(w, q, band, h)
        gain = .5*np.maximum(target-j, 0.)
        use = free & valid & (gain > 0)
        curves["L"+str(h)] = np.maximum(floor, j+np.where(use, gain, 0.))
        # Longest eligible positive proposal, not the largest amplitude.
        delta[use], scale[use] = gain[use], h
    curves["R16"] = np.maximum(floor, j+delta)
    curves["R_NOF"] = j+delta
    lift = curves["R16"]-floor
    noise = floor.copy()
    for l, r in old.runs(band):
        idx = l+np.flatnonzero(free[l:r])
        if len(idx):
            noise[idx] += np.roll(lift[idx], len(idx)//2)
    curves["R_SHIFT"] = noise
    picked, votes = route(curves, np.maximum(q, f))
    curves["R_PICK"] = curves[picked].copy()
    selected, votes16 = route(curves, np.maximum(q, f), EXTENDED)
    curves["R_PICK16"] = curves[selected].copy()
    curves["R_SAFE16"], weight = old.protect(parents["M2"], curves["R16"])
    require(tuple(curves) == NAMES and all(np.isfinite(v).all() for v in curves.values()), "arms")
    require(np.all(curves["R16"] >= floor) and np.array_equal(curves["R16"][~free], j[~free]),
            "unprotected change")
    return curves, dict(parent=info, eligible={str(h):int((scale == h).sum()) for h in SCALES},
                        added=int((lift > 0).sum()), lift=float(lift.sum()),
                        picked=picked, votes=votes, picked16=selected, votes16=votes16,
                        safe_weight=weight)
