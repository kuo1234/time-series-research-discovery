"""Replay public accounting, source contrasts, budgets and limits. No private data."""
import csv
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np

assert __debug__
summary = []
effects = []
total = 0
event_tables = {'review','filter','scope','slots','protected','expanded','queue'}


def table(name,keys,n):
    global total
    groups = defaultdict(dict)
    with open(name+'.csv') as f:
        for r in csv.DictReader(f):
            key = tuple(r.pop(k) for k in keys.split())
            fid = r.pop('file'),r.pop('source')
            assert fid not in groups[key]
            v = {}
            for k,val in r.items():
                if name in event_tables and k in ['visible','exact','lost','lost_peak']:
                    es = set() if val=='-' else set(val.split(';'))
                    assert val=='-' or len(es)==len(val.split(';'))
                    v[k+'_ids'] = es
                    assert all(e[0] in 'SML' and e[1:].isdigit() for e in es)
                    v[k] = len(es)
                    for kind in 'SML':
                        v[k+'_'+kind] = sum(e[0]==kind for e in es)
                else:
                    v[k] = int(val)
                    assert v[k]>=0
            if 'exact' in v:
                assert v['exact_ids']<=v['visible_ids'] and v['exact']<=v['k']
            if 'normal_peak' in v:
                assert v['normal_peak']+v['exact']<=v['k'] and v['empty']<=v['normal_peak']
            if 'correct' in v:
                assert v['correct']<=v['k']
                v['wrong'] = v['k']-v['correct']
            groups[key][fid] = v
            total += 1
    assert len(groups)==n
    for key,part in sorted(groups.items()):
        assert len(part)==350 and {a for a,b in part}=={f'F{i:03}' for i in range(350)}
        assert {b for a,b in part}=={f'S{i:02}' for i in range(23)}
        d = Counter()
        for v in part.values():
            d.update({k:x for k,x in v.items() if not k.endswith('_ids')})
        summary.append(dict(table=name,condition='/'.join(key),**d))
    return dict(groups)


def tally(a,field):
    return sum(v[field] for v in a.values())


def matched(a,b):
    assert a.keys()==b.keys() and all(a[i]['k']==b[i]['k'] for i in a)


# Integer multiplicities of 23 sampled sources, retaining their original file counts.
draw = np.random.default_rng(4218438).integers(23,size=(10000,23))
weights = np.array([np.bincount(x,minlength=23) for x in draw])


def compare(name,a,b,fields):
    assert a.keys()==b.keys() and tally(a,'k')==tally(b,'k')
    counts = np.bincount([int(s[1:]) for _,s in a],minlength=23)
    denom = weights@counts
    for field in fields.split():
        diff = np.zeros(23,dtype=int)
        gain = Counter()
        loss = Counter()
        for i,v in a.items():
            w = b[i]
            diff[int(i[1][1:])] += v[field]-w[field]
            if field+'_ids' in v:
                x,y = v[field+'_ids'],w[field+'_ids']
                gain.update(e[0] for e in x-y)
                loss.update(e[0] for e in y-x)
        if field+'_ids' in v:
            assert sum(gain.values())-sum(loss.values())==diff.sum()
        lo,hi = np.quantile((weights@diff)/denom,[.025,.975])
        effects.append(dict(comparison=name,measure=field,total=int(diff.sum()),
            mean=round(diff.sum()/350,8),lo=round(lo,8),hi=round(hi,8),
            delete_min=int(diff.sum()-diff.max()),delete_max=int(diff.sum()-diff.min()),
            sources_positive=int((diff>0).sum()),sources_negative=int((diff<0).sum()),
            **{p+k:c[k] for k in 'SML' for p,c in [('plus_',gain),('minus_',loss)]}))


supply = table('supply','panel',2)
review = table('review','panel arm policy',78)
filters = table('filter','panel group arm policy',40)
for (panel,arm,policy),part in review.items():
    ref = review[panel,arm,'selected']
    assert all(v['normal_peak']+v['repeated']+v['exact']==v['k']<=1 for v in part.values())
    if policy in ('raw','smooth'):
        matched(ref,part)
    if policy!='selected':
        compare(f'{panel}/{arm}-{policy}',ref,part,'exact visible empty normal_peak')
for (panel,group,arm,policy),part in filters.items():
    if policy=='selected':
        ref = filters[panel,group,arm,'low']
        matched(part,ref)
        compare(f'{panel}/{group}/{arm}-low',part,ref,'wrong lost lost_peak')
assert tally(supply['Bi',],'original')==1902 and tally(supply['Bi',],'empty')==960
old = filters['Bi','old','NEG','selected']
assert [tally(old,k) for k in ('k','correct','lost','lost_peak')]==[60,57,7,0]
scope = table('scope','region',4)
slots = table('slots','arm',5)
for fid,v in scope['all',].items():
    s = supply['Bi',][fid]
    assert [v[k] for k in ('k','empty','seen','visible','exact')]==[s[k] for k in ('out','out_empty','reviewed','new_visible','new_peak')]
    c,f = (scope[g,][fid] for g in ('cross','free'))
    for k in ('k','empty','normal','seen'):
        assert v[k]==c[k]+f[k]
    for k in ('exact_ids','visible_ids'):
        assert v[k]==c[k]|f[k] and slots['RAW',][fid][k]==review['Bi','RAW','selected'][fid][k]
        assert slots['RAW',][fid][k]<=slots['ADD',][fid][k]
for a,b in [('DUAL','RAW'),('CAP','RAW'),('ADD','SECOND')]:
    matched(slots[a,],slots[b,])
    compare(a+'-'+b,slots[a,],slots[b,],'exact visible empty normal_peak')
protected = table('protected','arm policy',63)
for (arm,p),part in protected.items():
    if p!='selected':
        continue
    if arm in ('all_NEG','all_SAME','all_ONE','all_BOTH'):
        f = filters['Bi','out',arm[4:],'selected']
        assert all(part[i][k]==f[i][k] for i in f for k in ('k','correct','lost_ids','lost_peak_ids'))
    matched(part,protected[arm,'low'])
    for ctrl in ('low','batch'):
        compare(arm+'-'+ctrl,part,protected[arm,ctrl],'wrong lost lost_peak')
expanded = table('expanded','group',5)
funnel = table('funnel','group',5)
for (g,),part in funnel.items():
    for i,v in part.items():
        assert v['visible']==expanded[g,][i]['visible_S'] and v['raw']==expanded[g,][i]['exact_S']
        assert v['asked']==v['positive']+v['negative']+v['undecided']
        assert v['visible']>=v['scheduled']>=v['asked']>=v['positive']>=v['first_valid']
        assert v['first_valid']>=v['grid_contains']>=v['micro_asked']>=v['micro_exact']
        assert v['visible']>=v['frames']+v['multi']
queue = table('queue','group arm quota',100)
ceiling = table('ceiling','group arm access',40)
for (g,a,q),part in queue.items():
    pool = expanded[g,]
    assert all(v['lost_ids']<=pool[i]['visible_ids'] and v['lost_peak_ids']<=pool[i]['exact_ids']
               and v['normal']<=v['points']<=pool[i]['points'] and v['wrong']<=v['k'] for i,v in part.items())
    if q!='0':
        assert tally(part,'k')==tally(pool,'k')//int(q)
        if a!='APPEAL':
            compare(f'{g}/1:{q}/APPEAL-{a}',queue[g,'APPEAL',q],part,'wrong lost lost_peak')
    else:
        assert all(part[i]['k']==pool[i][a] for i in pool)
for (g,a,access),part in ceiling.items():
    baseline = queue[g,a,'3']
    matched(part,baseline)
    assert all(v['frozen_true']+v['reviewed_true']==baseline[i]['wrong']
               and v['unavoidable_events']<=baseline[i]['lost'] for i,v in part.items())
    hard = tally(part,'frozen_true')
    # Perfect classification among accessible candidates only, with batch quota.
    optimum = hard+max(0,tally(part,'reviewed_true')-tally(part,'spare_empty'))
    assert optimum<=tally(baseline,'wrong')
routing = table('routing','group method kind budget',90)
for (g,method,kind,budget),part in routing.items():
    baseline = queue[g,'RAW','3']
    assert tally(part,kind)<=int(budget)
    if kind=='boxes':
        assert tally(part,kind)==int(budget)
    for i,v in part.items():
        assert v['boxes']<=v['pool']==baseline[i]['k']
        assert v['reachable']<=min(v['boxes'],v['wrong']) and v['wrong']==baseline[i]['wrong']
        assert v['recoverable']<=v['lost']==baseline[i]['lost']
for name,records in [('summary',summary),('effects',effects)]:
    import io
    f = io.StringIO()
    w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)),lineterminator='\n')
    w.writeheader()
    w.writerows(records)
    path = Path(name+'.csv')
    if '--export' in sys.argv:
        with path.open('x') as dst:
            dst.write(f.getvalue())
    else:
        assert path.read_text()==f.getvalue()
print('Checked',total,'file rows,',len(summary),'conditions and',len(effects),'contrasts.')
