"""Aggregate group comparisons. Source-cluster uncertainty for fixed policies."""
from collections import Counter
import sys
import numpy as np
from seal12 import get,put,file


def totals(records):
    c = Counter()
    for r in records:
        c.update(r)
    return dict(c)


def paired(rows):
    sources,ids = np.unique([r['source'] for r in rows],return_inverse=True)
    n = len(sources)
    idx = np.random.default_rng(12).integers(n,size=(10000,n))
    w = np.zeros((10000,n))
    np.add.at(w,(np.arange(10000)[:,None],idx),1)
    out = {}
    for a,b in [('group','single'),('group','m2'),('context','group'),('context','shift')]:
        tab = {}
        for key in ('new_short','new_single','new_long','new_total','hit','normal','new_files','multi_single'):
            vals = [r['arms']['k5'][a][key]-r['arms']['k5'][b][key] for r in rows]
            v = np.bincount(ids,weights=vals)
            d = int(v.sum())
            avg = (w @ v)/(w @ np.bincount(ids))
            tab[key] = dict(delta=d,win=int((v>0).sum()),loss=int((v<0).sum()),
                            file_win=sum(x>0 for x in vals),file_loss=sum(x<0 for x in vals),
                            loo=[int(d-v.max()),int(d-v.min())],ci_per_file=np.quantile(avg,[.025,.975]).tolist())
        out[a+'_'+b] = tab
    return out


def panel(rows,clean=False):
    first = {a:totals(r['first'][a] for r in rows) for a in rows[0]['first']}
    arms = {t:{a:totals(r['arms'][t][a] for r in rows) for a in block}
            for t,block in rows[0]['arms'].items()}
    p = dict(base=totals(r['base'] for r in rows),first=first,arms=arms)
    if not clean:
        p.update(sources=len({r['source'] for r in rows}),paired=paired(rows))
    return p


def main(pin):
    rec = get('receipt.json',pin)
    data = list(get('rows.json',rec['rows']).values())
    rr = [r for r in data if not r['clean']]
    panels = dict(U350=panel(rr),U279=panel([r for r in rr if r['outside']]),
                  OMIT30=panel([r for r in rr if not r['pilot']]),
                  CLEAN=panel([r for r in data if r['clean']],True))
    assert [p['base']['files'] for p in panels.values()] == [350,279,320,16]
    print('SUMMARY',put('summary.json',dict(receipt=pin,code=file(__file__),panels=panels)))


if __name__ == '__main__':
    main(sys.argv[1])
