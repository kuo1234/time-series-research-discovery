from base import *
from collections import Counter
from method import check
from bisect import bisect_left
from multiprocessing import get_context

def validate(k):
    x=array(P('in')/(k+'.npz'),idx[k]);D=set(x['pts'].tolist());p0=set(x['p0'].tolist());y=array(P('../vit_parallel4/private/REAL/labels')/(mp[k][1]+'.npz'),truth[mp[k][1]])['y'];n=len(y)
    a,b=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2).T;types={'s':set(np.flatnonzero(b-a<=60)),'l':set(np.flatnonzero(b-a>=61)),'i':set(np.flatnonzero(b-a==1))}
    def which(p):
        j=bisect_left(b,p+1);return j if j<len(b) and a[j]<=p else -1
    orig={which(j) for j in D}-{-1};trials=0;sets={};contrast={}
    for i,z in enumerate(seals):
        suffix=['','2','3','4'][i];ans=get(P('output'+suffix)/(k+'.json'),z['files'][k])['arms'];saved=rows[i][k][1]
        assert ans.keys()==saved.keys() and len(ans)==[135,98,18,30][i]
        for name,(drop,take) in ans.items():
            keep=D-set(drop);final=keep|set(take);assert p0<=keep and check(n,D,final) and len(final)==len(D)+len(take)*name.startswith('ADD_')
            if not name.startswith('PLUS_'):assert check(n,D,keep)
            if name.startswith('TIGHT_'):assert check(n,D,keep,31)
            if name.startswith('LOCK_'):assert check(n,D,keep,2)
            hit={which(j) for j in final}-{-1};r=saved[name];assert r['normal']==sum(which(j)<0 for j in final) and r['lost_l']==0
            for group,v in types.items():
                assert (len(hit&v),len((hit-orig)&v),len((orig-hit)&v))==(r['hit_'+group],r['gain_'+group],r['lost_'+group])
            sets[i,name]=hit;trials+=1
    for parent in ['ADD_AGREE_','GAIN_']:
        for i,m,j,c in [(2,'DEEP',2,'EDGE'),(2,'FUSE',2,'EDGE'),(3,'DEEP',3,'UP-DEEP'),(3,'DEEP',2,'DEEP'),(3,'DEEP',2,'EDGE')]:
            left=sets[i,parent+m];right=sets[j,parent+c];label=parent+str(i+1)+m+'-vs-'+str(j+1)+c
            contrast[label]={g:[len((left-right)&s),len((right-left)&s)] for g,s in types.items()}
    return k,trials,contrast

if __name__=='__main__':
    truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];meta={r['key']:r['source'] for r in csv.DictReader(io.StringIO(read('../vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))}
    fr=get('freeze.json','ef70f42aa7e7ca7ac78421426c1ef779aa36d7f080dacb982a72e82e4ad285c4');manifest=get('inputs.json',fr['inputs']);idx=manifest['files'];mp=get('private.json',manifest['roster']);panels=get('groups.json',fr['groups'])['panels'];seals=[];rows=[];proof={};corrected={}
    assert len(sys.argv)==5
    for suffix,h in zip(['','2','3','4'],sys.argv[1:]):
        rec=get('receipt'+suffix+'.json',h);op=get('opened'+suffix+'.json',rec['opened']);s=get('seal'+suffix+'.json',op['seal']);assert s['end']<=op['time']<=rec['end'];seals.append(s);rows.append(get('rows'+suffix+'.json',rec['rows']));stats=get('summary'+suffix+'.json',rec['summary']);stats=stats.get('results',stats)
        for panel,keys in panels.items():
            num=len({meta[mp[k][-1]] for k in keys});assert stats[panel]['base']['sources']==(0 if suffix in ('2','3') else num)
            corrected[panel]=num
            for name,r in stats[panel]['arms'].items():
                tot=Counter()
                for k in keys:tot.update(rows[-1][k][1][name])
                assert all(tot[t]==r[t] for t in r if t!='loo_min')
    with get_context('fork').Pool(3) as pool:res={k:(n,v) for k,n,v in pool.map(validate,sorted(mp))}
    for panel,keys in panels.items():
        contrasts=[res[k][1] for k in keys];proof[panel]={c:{g:np.sum([v[c][g] for v in contrasts],axis=0) for g in ('s','l','i')} for c in contrasts[0]}
    print('AUDIT',put('audit.json',dict(comparisons=proof,corrected_sources=corrected,files=len(res),cases=sum(n for n,v in res.values()))))
