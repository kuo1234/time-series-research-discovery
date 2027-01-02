"""Label-side evaluation. An event may intersect many windows but counts once."""
import numpy as np


def first(y,boxes,peak):
    if y.ndim != 1 or not np.isin(y,[0,1]).all():
        raise ValueError('binary labels required')
    changes = np.diff(y.astype(np.int8),prepend=0,append=0)
    l,r = np.flatnonzero(changes>0),np.flatnonzero(changes<0)
    ids = (changes[:-1]>0).cumsum()
    ids[y==0] = 0
    used = np.zeros(len(y),bool)
    for a,b in boxes:
        used[a:b] = True
    old = set(ids[used])-{0}
    i,p = peak
    assert 0 <= i <= p < i+61 <= len(y)
    used[i:i+61] = True
    seen = old | (set(ids[i:i+61])-{0})
    occ = np.r_[0,used.cumsum()]
    return dict(ids=ids,size=np.r_[0,r-l],old=old,seen=seen,legal=occ[61:] == occ[:-61],
                prefix=np.r_[0,y.cumsum()],first=set(ids[i:i+61])-{0})


def oracle(c,k):
    """Label-only maximum distinct unseen singletons with at most k legal windows."""
    if not k:
        return 0
    targets = c['size'] == 1
    targets[list(c['seen'])] = False
    prefix = np.r_[0,targets[c['ids']].cumsum()]
    weights = prefix[61:]-prefix[:-61]
    starts = np.flatnonzero(c['legal'] & (weights>0))
    prev = starts.searchsorted(starts-60)
    table = np.zeros(len(starts)+1,int)
    for _ in range(k):
        table[1:] = np.maximum.accumulate(table[prev]+weights[starts])
    return int(table[-1])


def hits(c,windows):
    ids = c['ids']
    return [set(ids[l:l+61])-{0} for l,p in windows]


def counts(c,events,prefix):
    lengths = c['size'][list(events)]
    short = int((lengths<=60).sum())
    return {prefix+'short':short,prefix+'long':len(events)-short,prefix+'total':len(events),
            prefix+'single':int((lengths==1).sum())}


def evaluate(c,windows,ref):
    last = -61
    for l,p in sorted(windows):
        if not (last+61 <= l <= p < l+61 <= len(c['ids']) and c['legal'][l]):
            raise ValueError('invalid, overlapping or protected window')
        last = l
    all_hits = hits(c,windows)
    distinct = set().union(*all_hits)
    new = distinct-c['seen']
    before = set().union(*hits(c,ref))-c['seen']
    novel = [s-c['seen'] for s in all_hits]
    anchor = {c['ids'][p] for _,p in windows}-{0}
    single = [sum(c['size'][i]==1 for i in s) for s in novel]
    normal = sum(61-int(c['prefix'][l+61]-c['prefix'][l]) for l,_ in windows)
    hit = sum(map(bool,all_hits))
    r = dict(files=1,active=int(bool(windows)),sent=len(windows),normal=normal,
             hit=hit,empty=len(windows)-hit,hit_files=int(bool(distinct)),new_files=int(bool(new)),
             first_or_more=int(bool(c['first'] or distinct)),new_windows=sum(map(bool,novel)),
             multi=sum(len(s)>=2 for s in novel),multi_single=sum(int(v>=2) for v in single),
             single_extra=sum(max(0,int(v)-1) for v in single),repeat=sum(map(len,novel))-len(new),
             anchor_hits=sum(int(c['ids'][p]>0) for _,p in windows))
    for name,events in [('new_',new),('gain_',new-before),('lost_',before-new),
                        ('anchor_',anchor-c['seen']),('review_',distinct|c['first'])]:
        r.update(counts(c,events,name))
    assert r['new_total'] == r['new_windows']+sum(max(0,len(s)-1) for s in novel)-r['repeat']
    return r
