"""Export additive totals only. Keep all identifiers and witnesses private."""
import csv
from collections import Counter,defaultdict
from audit4 import BOUNDS,OPTIONS
from open4 import D,W,setup,read

AUDIT='0ae5571a56f12eb234932061e3673a0789261666bc86f067ee2acd067ff5fb74'
SITES='93cb28991e5f689316c73c629e7c8fffd55243ab67d5e081ff5bea2b0eaa19fe'
PUB=D/'vlm_rel4_results_v1'


def panels(d,t,seen):
    yield 'All870'
    if d['scope']=='tune':
        yield 'Tuning48'
        return
    yield 'Full822'
    if d['parent'] not in seen:
        seen.add(d['parent'])
        yield 'Distinct'
    if not t['P4_O']['gain_O']:
        yield 'Zero'
    if d['scope']=='old':
        yield 'U350'
    else:
        yield 'New472'
        if d['source']!='YAHOO':
            yield 'New248'


def fields(a,b,t):
    yield 'regression','O',a['regression']
    yield 'safety','fixed',a['checks']
    window=b['window'].copy()
    for category in ('empty','covered','fresh'):
        if not window[category]:
            window.setdefault(category+'_marks',0)
            window.setdefault(category+'_normal',0)
    yield 'cost_floor','windows',window
    for arm,row in b['slate'].items():
        yield 'supply',arm,row
    for arm,row in t.items():
        yield 'capacity',arm,row
    yield 'regression','restriction',dict(lost_single=t['P3']['single']-t['P4_O']['single'],
            lost_files=int(t['P3']['single']>t['P4_O']['single']),
            lost_all=int(t['P3']['gain_O']>0 and not t['P4_O']['gain_O']))
    for name in ('paid','legacy','reduced'):
        for arm,row in b[name].items():
            groups=defaultdict(dict)
            for k,v in row.items():
                if k.startswith(('dense','both','pair','gain_pair','lost_pair')):
                    key='dense'
                elif k.startswith(('all_','union_','loss_all','gain_all','loss_union','gain_union','edge_','guard','lost_paid','with_d0')):
                    key='safety'
                else:
                    key='paid'
                groups[key][k]=v
            if name=='paid':
                for group,values in groups.items():
                    yield group,arm,values
            else:
                yield name,arm,row


def main():
    _,items=setup()
    names=sorted({d['source'] for d in items.values()})
    assert names[17:20]==['Stock','TAO','TODS'] and names[22]=='YAHOO'
    bounds=read(W/'bounds.json',BOUNDS)
    options=read(W/'options.json',OPTIONS)
    results=read(W/'audit.json',AUDIT)
    sites=read(W/'sites.json',SITES)['data']
    totals=defaultdict(Counter)
    counts=Counter()
    seen=set()
    for k,d in sorted(items.items()):
        a=read(W/'bounds'/(k+'.json'),bounds[k])
        b=read(W/'options'/(k+'.json'),options[k])
        assert d['truth']==a['truth']==b['truth'] and d['slate']==a['slate']==b['slate']
        source=f'S{names.index(d["source"]):02d}'
        rows=list(fields(a,b['data'],results[k]))
        rows.append(('sites','post',dict(sites[k],opportunity=int(sites[k]['regroup']>a['regression']['original']))))
        for p in panels(d,results[k],seen):
            counts[p,source]+=1
            for group,arm,row in rows:
                totals[p,source,group,arm].update(row)
    with (PUB/'cluster.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('panel','source','n','table','arm','measure','total'))
        for (p,source,g,a),row in sorted(totals.items()):
            for k,v in sorted(row.items()):
                w.writerow([p,source,counts[p,source],g,a,k,v])
    print(sum(map(len,totals.values())),'source totals')


if __name__=='__main__':
    main()
