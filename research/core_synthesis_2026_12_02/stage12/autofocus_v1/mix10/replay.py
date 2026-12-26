"""MIX10: independent evaluator and paired controls. Aggregate only."""
from base import *
from collections import Counter
from bisect import bisect_left
n=0;replayed=0;report=Counter();files=get('inputs.json','3ce0b6ae1fb4088c0709316b2b4fc96954ea7cccdffc86cdd1dd2083a0f733a5');mp=get('private.json',files['roster'])
truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth']
for suffix,h in [('', 'f1d2b8b2c0a716862a8683c3428d5050b2fdcb9da5efce45ab97c52ba5cfe3ff'),('2','d045e9fdbac274e7d2ad1f22f04f362392ef6085556582baa2387f290e35f127')]:
    def src(f):return f+suffix+'.json'
    rec=get(src('receipt'),h);o=get(src('opened'),rec['opened']);s=get(src('sealed'),o['seal']);fr=get(src('freeze'),s['freeze']);assert s['time']<o['time'] and fr['inputs']==file('inputs.json') and all(file(k)==d for k,d in fr['code'].items());assert o['code' if not suffix else 'script']==file('evaluate'+suffix+'.py');rows=get(src('rows'),rec['rows']);total=get(src('summary'),rec['summary']);assert s['files'].keys()==mp.keys()==rows.keys()
    for j,k in enumerate(sorted(mp)):
        _,b,_,v=mp[k];x=array(P('in')/(k+'.npz'),files['files'][k]);pred=get(P('output'+suffix)/(k+'.json'),s['files'][k]);D=set(x['pts'].tolist());p0=set(x['p0'].tolist());y=array(P('../vit_parallel4/private/REAL/labels')/(b+'.npz'),truth[b])['y'];T=len(y)
        edges=np.nonzero(np.diff(np.r_[0,y,0]))[0].reshape(-1,2).tolist();S={i for i,(a,z) in enumerate(edges) if z-a<=60};L=set(range(len(edges)))-S
        def event(p):
            a=sorted(p);return {i for i,(l,r) in enumerate(edges) if bisect_left(a,l)!=bisect_left(a,r)}
        old=event(D);assert S and L
        if suffix:
            tests=pred['arms'];assert len(tests)==132
            for name in ('TWO','INK99','GAIN'):
                dropped,news=map(set,tests[name]);assert dropped<=D-p0 and not news&D
                report[name+'_old_normal']+=sum(not y[t] for t in dropped);report[name+'_new_normal']+=sum(not y[t] for t in news)
                assert event(D-dropped)==old
            hits=lambda nm:event((D-set(tests[nm][0]))|set(tests[nm][1]))
            report['TWO_vs_INK_diff']+=len(hits('TWO')^hits('INK99'));report['GAIN_not_TWO']+=len(hits('GAIN')-hits('TWO'))
        else:
            tests={m+'_'+key:([pred['drop'],val[:len(pred['drop'])]] if m=='swap' else [[],val]) for m in ['swap','plus'] for key,val in pred['Q'].items()};assert len(tests)==34
        for name,(out,q) in tests.items():
            p=(D-set(out))|set(q);a=sorted(p);assert p0<=p and len(p)==len(D)+len(q)-len(out)
            for t in out:
                i=bisect_left(a,t);lo=a[i-1] if i else -1;hi=a[i] if i<len(a) else T;assert hi-lo<=61
            H=event(p);r=rows[k][name];assert not ((old-H)&L) and r['hit_l']==len(H&L) and r['hit_s']==len(H&S) and r['lost_s']==len((old-H)&S) and r['normal']==sum(not y[t] for t in p);replayed+=1
    for name,z in total['arms'].items():
        for stat in ['hit_l','hit_s','lost_s','normal','dup','lost_l','win','lose']:
            assert z[stat]==sum(r[name][stat] for r in rows.values());n+=1
print('VERIFIED',replayed,n,dict(report));assert replayed==1660
