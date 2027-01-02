"""Post-hoc source sensitivity; no prediction access and no case identifiers exported."""
import sys
import numpy as np
from seal import get, put


def describe(rows):
    keys, ix = np.unique([r['source'] for r in rows], return_inverse=True)
    n = len(keys)
    draws = np.random.default_rng(10).integers(n, size=(10000, n))
    size = np.bincount(ix)

    def effect(values):
        v = np.asarray(values, float)
        sums = np.bincount(ix, weights=v)
        by_source = sums / size
        loo = (v.sum()-sums)/(len(v)-size)
        sampled = sums[draws].sum(1)/size[draws].sum(1)
        return dict(mean=v.mean(), ci=np.percentile(sampled,[2.5,97.5]), loo=[loo.min(),loo.max()],
                    sources_up=int((by_source > 1e-12).sum()),
                    sources_down=int((by_source < -1e-12).sum()),
                    drop_best_two=float(np.sort(v)[:-2].mean()))

    out = {}
    for arm in ('R6','R7','U2','U4'):
        entry = {}
        for ref in ('R0','R1'):
            entry[ref] = dict(vus=effect([r['rank'][arm]['fast250']-r['rank'][ref]['fast250']
                                          for r in rows]))
            for field in ('short','single','long','normal','empty'):
                entry[ref][field] = effect([r['alpha'][arm][field]-r['alpha'][ref][field] for r in rows])
        out[arm] = entry
    for arm in ('L6','L7'):
        loc = [r['locations'][arm] for r in rows]
        out[arm] = {k: effect([r[k]-r['ref_'+k] for r in loc])
                    for k in ('short','single','long','normal','normal5','empty')}
    return out


def main(pin):
    receipt = get('receipt.json',pin)
    rows = list(get('rows.json',receipt['rows']).values())
    assert len(rows) == 350
    print(put('sensitivity.json',describe(rows)))


if __name__ == '__main__':
    main(sys.argv[1])
