from base import *
from exact import verify
from donor import decide
from collections import Counter,defaultdict
from itertools import product,combinations
rec=get('result.json','9a2841f5faa56633c6631620cd83dcead3e47e520c2d975998ffec1eae4e0ae4');opened=get('opened.json',rec['opened']);s=get('pred_seal.json',opened['seal']);conf=get('freeze.json',s['pin']);assert all(file(k)==h for k,h in conf['code'].items());summary=get('report.json',rec['summary']);mp=get('mapping.json',conf['mapping']);pp=get('../night01/groups.json','3c6d602a690d86ea63c8bb95b894847fe9f808748fc7881983189e9e5d240fb8')['panels'];idx=get('../night01/inputs.json',conf['inputs']);roster=get('../night01/private.json',idx['roster']);truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];sources={r['key']:r['source'] for r in csv.DictReader(io.StringIO(read('../vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))}
results={}
for group,keys in pp.items():
    pools=[];sizes=defaultdict(list);src=defaultdict(Counter);accepted=defaultdict(set);identities=defaultdict(set);limits=[]
    for k,v in mp.items():
        if v not in keys:continue
        x=array(P('../night01/in')/(v+'.npz'),idx['files'][v]);a=get(P('pred')/(k+'.json'),s['files'][k]);b=roster[v][1];y=array(P('../vit_parallel4/private/REAL/labels')/(b+'.npz'),truth[b])['y'];source=sources[roster[v][3]];old=x['pts'].tolist();p0=x['p0'].tolist();choices=list(zip(*a['GAIN_CENTER']));r=[]
        ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1)
        for mask in product([0,1],repeat=len(choices)):
            pairs=[u for u,z in zip(choices,mask) if z];d=[u for u,t in pairs];c=[t for u,t in pairs];row=verify(y,old,p0,d,c,False);row.update(moves=len(d));r.append(row)
            for name in ('KEEP_CONSENSUS','KEEP_PIX','KEEP_INK'):
                if [d,c]!=a[name]:continue
                sizes[name].append(len(d));src[name][source]+=row['gain_s']-row['lost_s'];accepted[name].update((k,u) for u in d);identities[name].update((k,e) for e in set(ids[sorted((set(old)-set(d))|set(c))]) if e>=0)
        pools.append(r)
    z={};rows=list(product(*pools));assert len(rows)==256
    for name,quota in sizes.items():
        assert len(quota)==10;target=summary['real'][group][name];z[name]=dict(loo_min=sum(src[name].values())-max(src[name].values()),source_count=len(src[name]))
        for label in ('per_file','panel'):
            eligible=[];passes=0;no_loss=0
            for row in rows:
                counts=[x['moves'] for x in row]
                if not (counts==quota if label=='per_file' else sum(counts)==sum(quota)):continue
                tot=Counter()
                for x in row:tot.update(x)
                eligible.append(tot);safe=not (tot['lost_s'] or tot['lost_l']);no_loss+=safe
                passes+=int(safe and not tot['normal_up'] and tot['hit_s']>=target['hit_s'] and tot['hit_l']>=target['hit_l'])
            assert passes>=1
            z[name][label]=dict(n=len(eligible),as_good=passes,kept=no_loss,mean={f:sum(t[f] for t in eligible)/len(eligible) for f in ('hit_s','hit_i','hit_l','lost_s','normal')})
    for tag,sets in [('chosen',accepted),('events',identities)]:
        a,b=sets['KEEP_CONSENSUS'],sets['KEEP_PIX'];z[tag]=[len(a-b),len(b-a),len(a&b)]
    results[group]=z
meta=get('key.json','8049aacf8c0eaae7323040c52ee6374f671b0a7d92e72a0bcd6da45f67146427');syn={k:np.array(v) for k,v in get('syn_pred.json',s['synthetic']).items()};pairs=defaultdict(dict);stress=defaultdict(Counter);within=defaultdict(Counter)
for j,m in enumerate(meta):
    pairs[m['group']][m['width'] or m['kind']]=j
    if m['width']:
        for k,v in syn.items():
            loc=min(range(5),key=lambda z:(-v[j,z],abs(z-2),z))+m['seedpos']-2;within[k][str(m['width'])]+=int(abs(loc-m['center'])<=m['width']//2)
for g,a in pairs.items():
    w=lambda j:{k:syn[k][j] for k in ('PIX','L4','L8','L12')}
    for old,new,label in [('stroke',1,'stroke_to_pulse'),(1,'stroke','pulse_to_stroke'),('none',1,'clean_to_pulse'),(1,'none','pulse_to_clean')]:
        for method,c in decide(w(a[old]),w(a[new])).items():
            stress[method][label]+=int(c)
            if meta[a[1]]['center']==meta[a[1]]['seedpos']:stress[method][label+'_center4']+=int(c)
print('POST',put('post.json',dict(subsets=results,stress=stress,within=within)))
