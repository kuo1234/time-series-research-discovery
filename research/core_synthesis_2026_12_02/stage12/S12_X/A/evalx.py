"""CPU event metrics shared by workstreams A and B (plan section 3)."""
import math

import numpy as np

GRID_W, GRID_S, GRID_NMS, BUDGET = 240, 60, 120, .01


def event(y, cut):
    e = (np.flatnonzero(np.diff(np.r_[0, y[cut:], 0]))+cut).reshape(-1, 2)
    assert len(e) == 1
    return int(e[0, 0]), int(e[0, 1])


def candidates(st, W=GRID_W, S=GRID_S):
    starts = np.arange(0, len(st)-W+1, S, dtype=np.int64)
    c = np.concatenate([[0.], np.cumsum(st, dtype=np.float64)])
    mean = (c[starts+W]-c[starts])/W
    return starts, mean


def pooled(st, starts, W, how):
    if how == 'mean':
        c = np.concatenate([[0.], np.cumsum(st, dtype=np.float64)])
        return (c[starts+W]-c[starts])/W
    from numpy.lib.stride_tricks import sliding_window_view
    v = sliding_window_view(st.astype(np.float64), W)[starts]
    if how == 'max':
        return v.max(1)
    k = max(1, int(round(W*.1)))
    return -np.sort(-v, 1)[:, :k].mean(1)


def nms_order(starts, scores, nms):
    """Full greedy NMS order (S7 fixed_candidate_budget_recall tie-break: earlier start)."""
    order = np.lexsort((starts, -scores))
    chosen = []
    available = np.ones(len(starts), bool)
    radius = (nms-1)//int(starts[1]-starts[0]) if len(starts)>1 else 0
    for c in order:
        if available[c]:
            chosen.append(int(c))
            available[max(0,c-radius):c+radius+1] = False
    return np.array(chosen, dtype=np.int64)


def grid_metrics(st, a, b, W=GRID_W, S=GRID_S, nms=GRID_NMS, how='mean', prefix=''):
    """a, b in test coordinates. Rank of first event-overlapping alert after NMS, budget hit."""
    if len(st) < W:
        return {prefix+'usable': 0}
    starts, _ = candidates(st, W, S)
    scores = pooled(st, starts, W, how)
    over = (starts < b) & (starts+W > a)
    budget = max(1, math.ceil(BUDGET*len(starts)))
    best = int(np.flatnonzero(over)[np.argmax(scores[over])]) if over.any() else -1
    pre = int(1+np.sum((scores > scores[best]) | ((scores == scores[best]) & (starts < starts[best])))) if best >= 0 else -1
    sel = nms_order(starts, scores, nms)
    hits = np.flatnonzero(over[sel])
    ath = int(hits[0]+1) if len(hits) else -1
    first = sel[:budget]
    return {prefix+'usable': 1, prefix+'n_cand': int(len(starts)), prefix+'budget': budget,
            prefix+'hit': int(0 < ath <= budget), prefix+'ath': ath, prefix+'rank_pre_nms': pre,
            prefix+'best_event_win': float(scores[best]) if best >= 0 else float('nan'),
            prefix+'top_win': float(scores.max()),
            prefix+'selected': ','.join(map(str, starts[first])),
            prefix+'nms_blocked_by': ','.join(map(str, starts[first[(first!=best)&(abs(starts[first]-starts[best])<nms)]])) if best>=0 else '',
            prefix+'false_alarms_in_budget': int(budget-over[first].sum()),
            prefix+'alarm_start': int(starts[sel[hits[0]]]) if len(hits) else -1}


def threshold_metrics(s, y, cut, a, b, W):
    out = {}
    pre = s[:cut]
    pre = pre[np.isfinite(pre)]
    st, yt = s[cut:], y[cut:]
    nn = max(1, int((yt == 0).sum()))
    for tag, tau in (('tmax', pre.max() if len(pre) else np.nan), ('t99', np.quantile(pre, .99) if len(pre) else np.nan)):
        if not np.isfinite(tau):
            out[tag+'_usable'] = 0
            continue
        fp = int(((st > tau) & (yt == 0)).sum())
        lo, hi = a, b
        idx = np.flatnonzero(s[lo:hi] > tau)
        out.update({tag+'_usable': 1, tag+'_fp_points': fp, tag+'_fp_per10k': 1e4*fp/nn,
                    tag+'_event_over': int(s[a:b].max() > tau),
                    tag+'_delay': int(lo+idx[0]-a) if len(idx) else None})
    return out


def official(st, yt, x_test):
    from sklearn.metrics import average_precision_score
    from TSB_AD.utils.slidingWindows import find_length_rank
    win = int(find_length_rank(x_test[:, None], rank=1))
    return dict(VUS=vus(yt, st, win), AUC=float(average_precision_score(yt, st)))


def all_metrics(s, y, x, cut, W, S, vus=True, stop=None):
    if stop is None:
        stop = len(s)//60*60
    s, y, x = s[:stop], y[:stop], x[:stop]
    a, b = event(y, cut)
    st, yt = s[cut:].astype(np.float64), y[cut:]
    assert np.isfinite(st).all()
    out = dict(pct=float(100*np.mean(st < s[a:b].max())), peak=float(s[a:b].max()))
    if vus:
        out.update(official(st, yt, x[cut:]))
    out.update(grid_metrics(st, a-cut, b-cut))
    out.update(grid_metrics(st, a-cut, b-cut, how='max', prefix='max_'))
    out.update(grid_metrics(st, a-cut, b-cut, how='top10', prefix='top_'))
    if W and S and len(st) >= W:
        out.update(grid_metrics(st, a-cut, b-cut, W=W, S=S, nms=(W+1)//2, prefix='nat_'))
    out.update(threshold_metrics(s, y, cut, a, b, W or GRID_W))
    return out


def check_against_s7(s, y, cut, hit):
    """Our grid hit must equal S7 fixed_candidate_budget_recall."""
    import s7_p1 as b0
    r = b0.fixed_candidate_budget_recall(s[cut:], y[cut:], window=240, stride=60, nms_distance=120,
                                         proportions=[.01])[0]
    assert int(r['event_recall']) == hit, (r['event_recall'], hit)


# From S12_X/C/evaluate.py: TSB-AD opt for exactly one event.
def vus(y,s,w):
    a,b=np.flatnonzero(y)[[0,-1]]
    pos=y.sum()
    assert b-a+1==pos
    thresholds=np.sort(s)[::-1][np.linspace(0,len(s)-1,250).astype(int)]
    count=len(s)-np.searchsorted(np.sort(s),thresholds)
    ids=np.arange(max(0,a-w//2),min(len(y),b+w//2+1))
    dist=np.maximum(0,np.maximum(a-ids,ids-b))
    pred=(s[ids,None]>=thresholds).astype(float)
    widths=np.arange(w+1)[:,None]
    weights=np.sqrt(np.maximum(0,1-dist/np.maximum(1,widths)))*(dist<=widths//2)
    tp=weights@pred
    recall=np.minimum(1,tp/(pos+(tp-pred[dist==0].sum(0))/2))
    return float((np.diff(recall,axis=1,prepend=0)*tp/count).sum(1).mean())


