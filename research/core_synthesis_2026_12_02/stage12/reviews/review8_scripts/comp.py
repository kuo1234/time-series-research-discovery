import glob, json, numpy as np, csv, collections, sys
A={r['id']:r for r in csv.DictReader(open('/home/p76141495/explore_2612/S12_WHITEN/pr123_review6_aliases.csv'))}
single={i for i in A if i.split('::')[1][:3] in ('780','797','806')}
gsize=collections.Counter(r['group'] for r in A.values())
res=collections.defaultdict(list); comp=collections.defaultdict(list); uniq=collections.defaultdict(set)
quota=collections.Counter(); ident=collections.Counter()
for f in sorted(glob.glob('/home/p76141495/explore_2612/S12_WHITEN/cache/*/windows.npz')):
    z=np.load(f, allow_pickle=False)
    if 'A_PCW_SC_index' not in z.files: continue
    over=z['over']
    ids={b:[str(x) for x in z[b+'_id']] for b in ('v3','A','B','C')}
    quota[tuple(sorted(collections.Counter(A[i]['group'] for i in ids['v3']).values()))]+=1
    ident[tuple(len({ids[b][k] for b in 'ABC'}) for k in range(16))]+=0
    # identical-ID count across A,B,C
    same=sum(len({ids[b][k] for b in ('A','B','C')})==1 for k in range(16))
    comp['ABC_same_id_slots'].append(same)
    for b in ids:
        isS=np.array([i in single for i in ids[b]])
        comp[b+'_single_slots'].append(isS.sum()); uniq[b].update(ids[b])
        for mode in ('L2','pos','PCW'):
            key=f'{b}_{mode}_SC'
            k=key+'_index'
            if k not in z.files:
                r=z[key+'_reuse'] if key+'_reuse' in z.files else None
                if r is None: continue
                k=str(r)+'_index'
            idx=z[k]   # win x 225 x 5
            fr_all=isS[idx].mean()
            fr_ev=isS[idx[over]].mean(); fr_no=isS[idx[~over]].mean()
            res[(b,mode)].append((fr_all,fr_ev,fr_no))
print('quota patterns',quota.most_common(5))
for k,v in comp.items(): print(k, np.mean(v), min(v), max(v))
for b in uniq: print(b,'unique donor IDs',len(uniq[b]))
print('bank mode  frac_top5_from_singletons all / event-overlap / normal (ID mean)')
for (b,m),v in sorted(res.items()):
    a=np.array(v); print(b,m,a.mean(0).round(3), 'n',len(a))
