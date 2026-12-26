"""Create a corrected, repeatable reporting layer for R2/R3/R4; never overwrite openings."""
from base import *
from collections import Counter
from multiprocessing import get_context
from importlib import import_module
if __name__=='__main__':
    outdir=P('corrected');outdir.mkdir()
    truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];meta={r['key']:r['source'] for r in csv.DictReader(io.StringIO(read('../vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))}
    fr=get('freeze.json','ef70f42aa7e7ca7ac78421426c1ef779aa36d7f080dacb982a72e82e4ad285c4');manifest=get('inputs.json',fr['inputs']);idx=manifest['files'];mp=get('private.json',manifest['roster']);panels=get('groups.json',fr['groups'])['panels']
    assert len(sys.argv)==5
    for i,h in enumerate(sys.argv[1:],1):
        t=str(i) if i>1 else '';mod=import_module(['score','score2','rescore','rescore4'][i-1]);rec=get('receipt'+t+'.json',h);op=get('opened'+t+'.json',rec['opened']);s=get('seal'+t+'.json',op['seal']);assert s['end']<=op['time']<=rec['end'];mod.out={k:get(P('output'+t)/(k+'.json'),pin) for k,pin in s['files'].items()};assert mod.out.keys()==mp.keys()
        mod.truth=truth;mod.idx=idx;mod.mp=mp
        if i==1:first=s['files']
        if i==2:mod.first=first;gold=s['files']
        if i>=3:mod.gold2=gold
        old=get('rows'+t+'.json',rec['rows']);raw=get('summary'+t+'.json',rec['summary']);stats=raw.get('results',raw)
        with get_context('fork').Pool(3) as pool:rows={k:[b,r] for k,b,r in pool.map(mod.one,sorted(mp))}
        assert old==rows
        for panel,keys in panels.items():
            src={k:meta[mp[k][-1]] for k in keys};labels=set(src.values());base=Counter()
            for k in keys:base.update(rows[k][0])
            base['sources']=len(labels);saved=stats[panel]['base'];assert saved['sources']==(0 if i in (2,3) else len(labels));saved['sources']=len(labels);assert saved==dict(base)
            for name,totals in stats[panel]['arms'].items():
                rebuilt=Counter();loo=[]
                for k in keys:rebuilt.update(rows[k][1][name])
                for label in labels:loo.append(sum(rows[k][1][name]['gain_s']-rows[k][1][name]['lost_s'] for k in keys if src[k]!=label))
                rebuilt['loo_min']=min(loo);assert dict(rebuilt)==totals
        print(i,put(outdir/('summary'+t+'.json'),raw))
