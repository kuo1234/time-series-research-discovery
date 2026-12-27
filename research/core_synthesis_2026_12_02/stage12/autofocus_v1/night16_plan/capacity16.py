"""Opening-only exact diagnostic. Never feed selected positions back into a predictor."""
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from base16 import require


def upper(y, boxes, first, pool, reference, keep="long", seconds=60.):
    """Pick k disjoint windows of this fixed pool and exactly 5k free marks, gap >=3.

    keep is 'none', 'long' or 'all' for the CTX additional event IDs to retain.
    Only new singles outside historic coverage earn credit. No solution is published.
    """
    y = np.asarray(y)
    k = len(reference["starts"])
    require(y.ndim == 1 and np.isin(y, [0, 1]).all() and keep in ("none","long","all"), "input")
    require(0 < k <= len(pool) <= 10 and len(reference["marks"]) == 5*k, "capacity")
    require(all(0 <= l <= len(y)-61 for l in pool) and
            all(b-a >= 61 for a, b in zip(sorted(pool), sorted(pool)[1:])), "overlap")
    old = np.zeros(len(y), bool)
    for l, r in boxes:
        old[l:r] = True
    old[first:first+61] = True
    eid = np.cumsum(np.diff(y.astype(int), prepend=0) > 0)*y.astype(int)
    lengths = np.bincount(eid)
    ignored = set(eid[old]) | {0}
    mandatory = set(eid[reference["marks"]])-ignored
    if keep != "all":
        mandatory = {t for t in mandatory if keep == "long" and lengths[t] >= 61}
    starts = np.sort(pool)
    points = (starts[:, None]+np.arange(61)).ravel()
    require(not old[points].any(), "not outside")
    ids = eid[points]
    if not mandatory <= set(ids):
        return dict(status="INFEASIBLE", missing=len(mandatory-set(ids)))
    m, n = len(starts), len(points)
    hits = np.array([int(t not in ignored and lengths[t] == 1) for t in ids])
    # First m binary variables choose windows. Each following bit pays one mark.
    rows, cols, data, lo, hi = [], [], [], [], []
    def add(indices, low, high, coeff=None):
        indices = list(indices)
        rows.extend([len(lo)]*len(indices))
        cols.extend(indices)
        data.extend([1]*len(indices) if coeff is None else coeff)
        lo.append(low)
        hi.append(high)
    add(range(m), k, k)
    add(range(m, m+n), 5*k, 5*k)
    for i, p in enumerate(points):
        add([m+i, i//61], -np.inf, 0, [1, -1])
        end = points.searchsorted(p+3)
        if end > i+1:
            add(range(m+i, m+end), 0, 1)
    for t in sorted(mandatory):
        add(m+np.flatnonzero(ids == t), 1, np.inf)
    a = coo_matrix((data, (rows, cols)), shape=(len(lo), m+n)).tocsr()
    res = milp(np.r_[np.zeros(m), -hits], integrality=np.ones(n+m), bounds=Bounds(0, 1),
               constraints=LinearConstraint(a, lo, hi),
               options={"time_limit":seconds, "mip_rel_gap":0.})
    if res.status == 2:
        return dict(status="INFEASIBLE", missing=0)
    if not res.success or res.status != 0 or res.mip_gap > 1e-9:
        return dict(status="UNRESOLVED", solver_status=int(res.status))
    z = np.rint(res.x).astype(int)
    require(np.max(abs(res.x-z)) <= 1e-6 and np.all((z == 0) | (z == 1))
            and np.all(a@z >= lo) and np.all(a@z <= hi), "invalid witness")
    take = z[m:].astype(bool)
    value = int(hits[take].sum())
    require(abs(value+res.fun) < 1e-6 and np.all(np.diff(points[take]) >= 3)
            and mandatory <= set(ids[take]) and take.sum() == 5*k, "witness mismatch")
    return dict(status="OPTIMAL", exact=value, retained=len(mandatory))
