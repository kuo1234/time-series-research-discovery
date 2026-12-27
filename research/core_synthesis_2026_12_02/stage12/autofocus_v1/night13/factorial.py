"""Source-paired decomposition of the two boosts on identical sealed files."""
from ranktables import collect, paired, stats, save, partitions
from rankwork import get, P, sys, np


def effects(v):
    long = v['C_LONG']-v['PERM']
    short = v['C_SHORT']-v['PERM']
    joint = v['C_JOINT']-v['PERM']
    return dict(long=long,short=short,joint=joint,interaction=joint-long-short)


def top_loss(x):
    return {f'worst_{i}':float(value) for i,value in enumerate(np.sort(x)[:10],1)}


def main(pin,dest):
    rows = get(P('roster.json'),pin)['rows']
    v,_ = collect(pin,rows,'quick')
    rr = list(rows.values())
    c = paired([r['source'] for r in rr])
    groups = partitions(rr)
    groups['c2_substitute'] = np.array([r['n']<2640 for r in rr])
    groups['two_scales'] = ~groups['c2_substitute']
    groups['no_support'] = np.array([r['diag']['bands']==0 for r in rr])
    groups['support'] = ~groups['no_support']
    groups['no_short'] = np.array([r['diag']['short_sites']==0 for r in rr])
    groups['short_enabled'] = ~groups['no_short']
    fraction = np.array([v[k]['PERM']['changed']/r['n'] for k,r in rows.items()])
    groups['changed_ge_10pct'] = fraction>=.1
    groups['changed_lt_10pct'] = fraction<.1
    details,results = [],[]
    for metric in ('fast250','AP','standard'):
        x = {a:np.array([v[k][a][metric] for k in rows]) for a in v[next(iter(rows))]}
        pairs = [('PERM',a) for a in ('W2','PLACEBO','SHUFFLE','NO_LOCK','SHIFT','LOCAL')]
        pairs += [('C_JOINT',a) for a in ('W2','R7','M2','C_SHIFT','C_FONLY','C_IONLY','C_CLIP','C_INK')]
        for a,b,z in [(a,b,x[a]-x[b]) for a,b in pairs]+[(a,'PERM',z) for a,z in effects(x).items()]:
            info = dict(arm=a,reference=b,policy=metric)
            results.append(dict(info,panel='U350',status='OK',n=len(z),**stats(c,z),**top_loss(z)))
            for g,mask in groups.items():
                n = int(mask.sum())
                details.append(dict(info,panel=g,status='OK' if n else 'EMPTY',n=n,
                    mean=z[mask].mean() if n else 'NA',contribution=z[mask].sum()/len(z),
                    wins=int((z[mask]>0).sum()),losses=int((z[mask]<0).sum())))
    d = P(dest)
    d.mkdir()
    save(d/'contrasts.csv',results)
    save(d/'decomposition.csv',details)


if __name__=='__main__':
    main(*sys.argv[1:])
