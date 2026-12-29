"""Historical constraints, inversion denominators and diagnostic-only analyses."""
import sys,math
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from report22 import FULL,head,total,np,sources

def ratio(x,n):
    return x/n if n else None

def pairs(rows):
    for r in rows:
        assert r['new_cost2']-r['old_cost2']==r['tie_delta2']+r['strict_delta2']
        assert all(0<=r[a]<=2*r['pairs'] for a in ('new_cost2','old_cost2'))
    z=total({k:v for k,v in r.items() if k not in ('zone','group')} for r in rows)
    use=[r for r in rows if r['pairs']]
    z.update(files=len(use),unsupported=len(rows)-len(use))
    for label,key in [('','new_cost2'),('old_','old_cost2')]:
        z[label+'weighted']=ratio(z[key],2*z['pairs'])
        z[label+'file_mean']=ratio(math.fsum(r[key]/(2*r['pairs']) for r in use),len(use))
    return z

def inversion(tables,arm,scope,rows):
    cells=defaultdict(list)
    for parts in rows:
        assert len(parts)==len({(p['zone'],p['group']) for p in parts})==6
        for p in parts:
            cells[p['zone'],p['group']].append(p)
    assert len(cells)==6
    for (zone,g),parts in sorted(cells.items()):
        tables['top'].append(dict(head(FULL,arm,scope+'/'+zone+'/'+str(g),len(rows)),**pairs(parts)))

def library(rows):
    names=['long','other','normal','empty','f1']
    levels={'separate_M2':(),'long':(0,),'all':(0,1),'normal':(0,1,2),
            'empty':(0,1,3),'cost':(0,1,2,3),'cost_f1':tuple(range(5))}
    result={}
    for label,ix in levels.items():
        scores=[]
        counts=Counter(dict.fromkeys(('rejected_'+k for k in names),0))
        for r in rows:
            assert not any(r['fail']['M2']) and r['fail'].keys()==r['score'].keys()
            ok=[]
            for arm,bad in r['fail'].items():
                assert len(bad)==5 and set(bad)<={0,1}
                fail=[i for i in ix if bad[i]]
                if not fail:
                    ok.append(arm)
                else:
                    counts['rejected_'+names[fail[0]]]+=1
                    counts['multiple_failures']+=int(len(fail)>1)
            counts.update(eligible=len(ok),only_m2=int(ok==['M2']),options=len(r['score']))
            v=max(r['score'][a] for a in ok)
            counts['better_m2']+=int(v>r['score']['M2'])
            scores.append(v)
        assert counts['eligible']+sum(counts['rejected_'+k] for k in names)==counts['options']
        result[label]=dict(counts,mean=math.fsum(scores)/len(rows),score_sum=math.fsum(scores))
    return result

def history(tables,rows,src):
    from report20 import weighted
    n=len(rows)
    assert n==len(src)==822 and all(len(r['score'])==48 for r in rows)
    scores=np.array([r['score']['J14'] for r in rows])
    large=np.array([r['bins']['length']=='large' for r in rows])
    has=np.array([r['targets']>0 for r in rows])
    assert (large.sum(),has.sum(),(large&has).sum())==(125,125,3)
    h=head(FULL,'J14','historical',n)
    tables['strata'].append(dict(h,large=large.sum(),targets=has.sum(),both=(large&has).sum(),
        gap70=math.fsum(.70-scores),large_mean=scores[large].mean(),
        **{k:sum(r[k] for r in rows) for k in ('max_points','max_plateau','overlap','peak_crop','w')}))
    for i,g in enumerate(sources(src)):
        tables['strata'].append(dict(h,scope='source',group=i,units=len(g),large=large[g].sum(),
            targets=has[g].sum(),both=(large[g]&has[g]).sum(),gap70=math.fsum(.70-scores[g])))
    for flag in (False,True):
        z=weighted(rows,src,scores,flag)
        tables['strata'].append(dict(h,scope='match_ratio' if flag else 'match',unmatched=125-z['supported'],**z))
    for field in rows[0]['support']:
        z=total(r['support'][field] for r in rows)
        tables['top'].append(dict(h,scope='historical/'+field.split('/')[1],**z))
    inversion(tables,'P21','historical', [r['pairs'] for r in rows])
    for tag,v in library(rows).items():
        if tag in ('all','cost'):
            assert abs(v['mean']-{'all':.7098960218444624,'cost':.6682429288339351}[tag])<1e-12
        tables['strata'].append(dict(head(FULL,'oracle48',tag,n),**v))
    flags=Counter(''.join(str(j) for j in v) for r in rows for v in r['fail'].values())
    for mask,count in sorted(flags.items()):
        tables['strata'].append(dict(head(FULL,'oracle48','intersection/'+mask,n),options=count))
    for k,v in total(r['prior'] for r in rows).items():
        tables['transfer'].append(dict(head(FULL,k,'prior_bound',n),joint=v))

def reference(tables,arm,rows):
    for field in sorted({k for r in rows for k in r}):
        z=total(r[field] for r in rows)
        if '/' not in field:
            z['absent']=z.pop('missing')
            assert sum(v for k,v in z.items() if k.startswith('n') and k[1:].isdigit())==z['frames']
            assert z['columns']==15*z.get('supported',0)
            assert z.get('same_long',0)<=z.get('contaminated',0)<=z['columns']
        elif 'changed' in z:
            assert z['kept']+z['exits']==z['before'] and z['kept']+z['entries']==z['after']
            z['file_mean']=ratio(math.fsum(r[field]['changed']/r[field]['points'] for r in rows if r[field]['points']),
                                 sum(bool(r[field]['points']) for r in rows))
            z['weighted']=ratio(z['changed'],z['points'])
        tables['reference'].append(dict(head(FULL,arm,field,len(rows)),**z))

def phase(tables,panel,style,rows):
    assert len(rows)==42
    for name in sorted(rows[0]):
        a,scope=name.split('/',1)
        z=total(r[name] for r in rows)
        assert 0<=z['first']<=z['frames'] and z['base_exact']<=z['singles']
        if style=='legacy' and scope=='60/4/aligned':
            assert z['frames']==126 and z['first']=={'P21':3,'T21':5}[a]
        tables['phase'].append(dict(head(panel,a,style+'/'+scope,len(rows)),**z))

def diagnostics(tables,records,full):
    phase(tables,'Probe42','legacy',[r['phase'] for r in records if r['phase']])
    rows=[records[i] for i in full]
    for arm in rows[0]['reference']:
        reference(tables,arm,[r['reference'][arm] for r in rows])
    for a in rows[0]['pairs']:
        inversion(tables,a,'pairs',[r['pairs'][a] for r in rows])
    for field in rows[0]['top']:
        order,a=field.split('/')
        z=total(r['top'][field] for r in rows)
        assert abs(z['exits']-z['below']-z['tied'])<1e-6
        tables['top'].append(dict(head(FULL,a,'top1/'+order,len(rows)),**z))
    for a in ('z21','z15'):
        for field in sorted({f for r in rows for f in r['within'][a]}):
            z=total(r['within'][a].get(field,{}) for r in rows)
            assert z['double']<=z['double_windows'] and 0<=z['cost2']<=2*z['pairs']
            tables['dense'].append(dict(head(FULL,a,'within/'+field,len(rows)),**z,
                weighted=ratio(z['cost2'],2*z['pairs']),window_mean=ratio(z['rate_sum'],z['windows']),
                file_mean=ratio(z['file_sum'],z['files'])))
