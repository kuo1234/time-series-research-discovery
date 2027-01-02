"""Private scoring helpers. Never import in the feature worker."""
import numpy as np

from experts33 import check
from gate33 import EFFECT_FIELDS, marks


def positions(y, centers, scores):
    """Event sets at equal marker count. Each contiguous positive run is one event."""
    y = np.asarray(y)
    check(y.ndim == 1 and np.isin(y,[0,1]).all(), 'binary labels')
    changes = np.diff(np.r_[0,y.astype(np.int8),0])
    a, b = np.flatnonzero(changes==1), np.flatnonzero(changes==-1)
    check(len(centers)==len(set(centers)) and np.all((4 <= centers) & (centers+4 <= len(y)))
          and (np.diff(np.sort(centers)) >= 8).all(), 'seats')
    hits = {}
    for k, score in scores.items():
        check(score.shape == y.shape and np.isfinite(score).all(), 'score')
        ix = marks(score,centers)
        events = np.unique(np.searchsorted(a,ix[y[ix] == 1],side='right')-1)
        d = (b-a)[events]
        hits[k] = dict(single=set(events[d == 1]), short=set(events[(d>1)&(d<=60)]),
                       long=set(events[d>60]), normal=int((y[ix]==0).sum()))
    return hits


def diff(old, new):
    return dict(gain=len(new['single']-old['single']), lost=len(old['single']-new['single']),
                long_lost=len(old['long']-new['long']), short_lost=len(old['short']-new['short']),
                normal_before=old['normal'], normal_after=new['normal'])


def measure(arm, y, centers, scores, native, touched=None):
    """One file. All local curves and references use the SAME seats.
    native maps arm -> (native VUS-PR, AP), from the site's original evaluator.
    """
    hits = positions(y,centers,scores)
    def compare(k, base):
        return dict(**diff(hits[base], hits[k]), dv=float(native[k][0]-native[base][0]),
                    dap=float(native[k][1]-native[base][1]))
    refs = ('mirror','W90','W120','W180') if arm=='CONTEXT' else ('mirror','HIGH90')
    row = dict(seats=len(centers), old_exact=len(hits['MIX']['single']),
               total=compare(arm,'MIX'),
               refs={k:dict(exact=len(hits[k]['single']),dv=compare(k,'MIX')['dv']) for k in refs})
    if arm=='SPLIT':
        check(touched is not None and np.isin(touched,centers).all(), 'third seats')
        # Gross event losses are checked on all seats. A third image can change only
        # one marker. Count normal before/after over that subset for the rate gate.
        step = compare(arm,'HIGH60')
        part = positions(y,touched,{'pair':scores['HIGH60'],'third':scores[arm]})
        step.update(normal_before=part['pair']['normal'],normal_after=part['third']['normal'])
        row.update(step=step, third_real=len(touched))
    return row


def summarize(rows, pair, third=None):
    """Use the complete ordered list, including zero-request files."""
    check(len(rows) > 0, 'no files')
    def mean(values):
        return float(np.mean(values))
    def aggregate(k):
        return {**{f:sum(r[k][f] for r in rows) for f in EFFECT_FIELDS},
                **{f:mean([r[k][f] for r in rows]) for f in ('dv','dap')}}
    row = dict(seats=sum(r['seats'] for r in rows),old_exact=sum(r['old_exact'] for r in rows),
               total=aggregate('total'),pair=pair,refs={})
    for k in rows[0]['refs']:
        row['refs'][k] = dict(exact=sum(r['refs'][k]['exact'] for r in rows),
                              dv=mean([r['refs'][k]['dv'] for r in rows]))
    if third is not None:
        check(sum(r['third_real'] for r in rows)==third['real'], 'third count')
        row.update(step=aggregate('step'), third=third)
    return row


def peak_cells(pulse, n):
    """Top positive full cells, 64 points apart. The annotation is never read."""
    check(pulse.shape == ((n+7)//8,) and np.isfinite(pulse).all(), 'pulse grid')
    ids = np.flatnonzero(pulse[:n//8] > 0)
    chosen = []
    for i in ids[np.argsort(-pulse[ids],kind='stable')]:
        if all(abs(j-i) >= 8 for j in chosen):
            chosen.append(int(i))
            if len(chosen) == 4:
                break
    return chosen


def nest_metrics(y, results, source):
    """Eight-point location, not exact-point detection. Count each run only once."""
    y = np.asarray(y)
    check(y.ndim == 1 and np.isin(y,[0,1]).all(), 'binary labels')
    check(set(results)=={'MIX','INTRA_ONLY','NEST','SHIFT_CHILD'}, 'missing comparison')
    check(len({r['parent'].item() for r in results.values()}) == 1, 'mixed inputs')
    cells = {}
    for arm, r in results.items():
        check(r['arm'].item() == arm and r['score'].shape == y.shape, 'wrong result')
        cells[arm] = peak_cells(r['pulse8'],len(y))
    k = min(map(len, cells.values()))
    changes = np.diff(np.r_[0,y.astype(np.int8),0])
    a,b = np.flatnonzero(changes==1),np.flatnonzero(changes==-1)
    out = dict(source=source, seats=k)
    short, long = {}, {}
    for arm, ids in cells.items():
        ix = (8*np.asarray(ids[:k],dtype=np.int64)[:,None]+np.arange(8)).ravel()
        events = np.unique(np.searchsorted(a,ix[y[ix]==1],side='right')-1)
        d = (b-a)[events]
        short[arm],long[arm] = set(events[d<=60]),set(events[d>60])
        out[arm] = dict(natural=len(ids),single=int((d==1).sum()), short=len(short[arm]),
                        long=len(long[arm]),normal=int((y[ix]==0).sum()))
    out.update(gain=len(short['NEST']-short['MIX']),lost=len(short['MIX']-short['NEST']),
               long_lost=len(long['MIX']-long['NEST']))
    return out


def nest_summary(rows):
    """Fold paired event counts locally. Source labels stay on the trusted side."""
    by_source = {}
    for r in rows:
        s = r['source']
        by_source[s] = by_source.get(s,0) + r['gain']-r['lost']
    keys = ('seats','gain','lost','long_lost')
    totals = {k:sum(r[k] for r in rows) for k in keys}
    return dict(**totals,files=len(rows),positive_sources=sum(v>0 for v in by_source.values()),
                short={k:sum(r[k]['short'] for r in rows)
                       for k in ('MIX','NEST','INTRA_ONLY','SHIFT_CHILD')},
                normal_before=sum(r['MIX']['normal'] for r in rows),
                normal_after=sum(r['NEST']['normal'] for r in rows))
