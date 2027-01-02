"""Post-opening aggregate tables. No per-file records, proofs or source identities in CSV."""
import csv,sys,math,re
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stats22 as st
from stats22 import np,METRICS,PRIMARY,CELLS,CONTROLS

FULL='Full822'
BASE=('J14','M2','R_FLOOR','P21','T21')
D22='318dbf8e68c94e6e15850a13bb95402d83231ebcb92b92abd11f81a81d5fb35c'
REQUIRED='version panel arm scope units missing status'.split()
FORBIDDEN=set('key path private raw answer text prompt token_ids image filename record_id file_id position series coordinates witness marks'.split())

def head(panel,arm,scope,n):
    return dict(version='22.1',panel=panel,arm=arm,scope=scope,units=int(n),missing=0,status='OK')

def save(path,rows):
    assert rows
    fields=list(dict.fromkeys(k for row in rows for k in row))
    assert not {k.lower().strip() for k in fields}&FORBIDDEN
    for row in rows:
        assert set(REQUIRED)<=row.keys() and row['units']>0 and 0<=row['missing']<=row['units']
        if row['status']=='OK':
            assert row['missing']==0
        else:
            assert row['status'] in ('NA','NOT_RUN','INCOMPLETE','CAPACITY_LIMITED','TECHNICAL') and row.get('reason')
        for v in row.values():
            if isinstance(v,np.generic):
                v=v.item()
            assert v is None or type(v) in (str,int,float,bool)
            if isinstance(v,float):
                assert math.isfinite(v)
            elif isinstance(v,str):
                assert re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.:/+-]*',v) and '..' not in v
    with path.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fields,lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:'NA' if row.get(k) is None else row[k] for k in fields})

def total(rows):
    out=Counter()
    for row in rows:
        out.update(row)
    return dict(out)

def sources(src):
    return [np.flatnonzero(src==x) for x in np.unique(src)]

def ranking(tables,panel,src,data,arms):
    n=len(src)
    groups=sources(src)
    rows={}
    if panel==FULL:
        assert (n,len(groups))==(822,23)
    def add(a,ref,f,v):
        summary,parts=st.summarize(v,groups)
        h=dict(head(panel,a,'native',n),metric=f,reference=ref)
        row=rows[panel,a,ref,f]=dict(h,**summary)
        tables['paired'].append(row)
        tables['clusters'].extend(dict(h,**part) for part in parts)
    for metric in METRICS:
        x=data[metric]
        assert set(x)==set(BASE)|set(arms)
        assert all(v.shape==(n,) and (v>=0).all() and (v<=1+1e-9).all() for v in x.values())
        for a,v in x.items():
            add(a,'absolute',metric,v)
            if a!='J14':
                add(a,'J14',metric,v-x['J14'])
            if a in PRIMARY:
                for ref in (*BASE[1:],*(u for u in arms if u.startswith(a+'_'))):
                    add(a,ref,metric,v-x[ref])
        for name,v in st.contrasts(x).items():
            add(name,'contrast',metric,v)
    if panel==FULL:
        mains={a:rows[panel,a,'J14','VUS-PR'] for a in PRIMARY if a in arms}
        adjusted=st.holm({a:row['p'] for a,row in mains.items()})
        for a,row in mains.items():
            row['holm2']=adjusted[a]
    for a in (*BASE,*arms):
        main=rows[panel,a,'absolute','VUS-PR']
        vals={f:rows[panel,a,'absolute',f]['mean'] for f in METRICS}
        tables['ranking'].append(dict(head(panel,a,'NONE',n),sources=len(groups),lo=main['lo'],hi=main['hi'],
                                     **vals,**st.decision(main['mean'],main['lo'])))
    return rows

def ranks(tables,b,panels,rank,history):
    data={f:{a:np.array([r['values'][a][f] for r in rank]) for a in (*BASE,*b.arms)} for f in METRICS}
    values=data['VUS-PR']
    for p,expected in ((FULL,.6671333265465389),('U350',.6948496263364365)):
        assert abs(values['J14'][panels[p]].mean()-expected)<1e-9
    changed={}
    for a in b.arms:
        folder='S22' if a=='R22_REDRAW' else a[:3]
        changed[a]=np.array([b.books[folder][k]['fields'][a]!=b.idx[k]['j'] for k in b.keys])
    paired={}
    stress={}
    for panel,ix in panels.items():
        src=b.prev.src[ix]
        subset={f:{a:v[ix] for a,v in x.items()} for f,x in data.items()}
        paired.update(ranking(tables,panel,src,subset,b.arms))
        for a in (*BASE,*b.arms):
            counts=Counter(rank[i]['status'][a] for i in ix)
            assert counts['legacy']+counts['fresh']+counts['shared']==len(ix)
            tables['cache'].append(dict(head(panel,a,'native',len(ix)),legacy=counts['legacy'],fresh=counts['fresh'],
                shared=counts['shared'],constant=sum(rank[i]['constant'][a] for i in ix),
                repeats=sum(a in rank[i]['replay'] for i in ix),max_error=max(rank[i]['errors'][a] for i in ix)))
            if a in b.arms:
                bound=st.opportunity(values['J14'][ix],values[a][ix],changed[a][ix])
                tables['reference'].append(dict(head(panel,a,'optimistic',len(ix)),**bound))
        for a in ('ViT4TS',*([u for u in b.cfg['ranking'] if u not in b.arms])):
            status='NOT_RUN' if a=='ViT4TS' else b.opened['omissions']['S22']
            reason='no_matched_receipt' if a=='ViT4TS' else 'missing_signed_bank'
            tables['ranking'].append(dict(head(panel,a,'NONE',len(ix)),missing=len(ix),status=status,reason=reason))
    full=panels[FULL]
    strata=defaultdict(list)
    for i in full:
        z=history[i]
        bins=z['bins']
        group=bins['events']
        strata['pure_long' if group.startswith('long') else 'pure_short' if group=='short' else 'mixed'].append(i)
        for f in ('length','positive','ratio','events'):
            strata[f+'_'+str(bins[f])].append(i)
        strata['count_'+('1' if z['events']==1 else '2_9' if z['events']<10 else '10plus')].append(i)
        strata['length_'+bins['length']+'_events_'+group].append(i)
    for label,group in strata.items():
        if len(group)<5:
            continue
        for a in (*BASE,*b.arms):
            v=values[a][group]
            diff=v-values['J14'][group]
            stress[a,label]=float(diff.mean())
            tables['strata'].append(dict(head(FULL,a,label,len(group)),mean=v.mean(),delta=diff.mean(),
                 wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                 targets=sum(history[i]['targets']>0 for i in group)))
    return {a:st.rank_gates(a,paired,stress) for a in PRIMARY if a in b.arms}

def alarms(tables,b,panels,rows):
    gates={}
    for panel,ix in panels.items():
        groups=[ix[g] for g in sources(b.prev.src[ix])]
        for mode,policy in CELLS:
            scope=mode+'/'+policy
            macro,counts={},{}
            for a in ('M2','J14',*b.arms):
                name=scope+'/'+a
                by=[total(rows[i]['alarm'][name] for i in g) for g in groups]
                counts[a]=total(by)
                macro[a]={f:st.macro(by,f) for f in st.F1}
                for j,(g,z) in enumerate(zip(groups,by)):
                    fields={k:z[k] for k in ('events','boxes','points','truth_points','normal_total',
                            'edges','empty','missed','tp11','fp11','fn11','tp_points','normal','fn_points')}
                    tables['f1'].append(dict(head(panel,a,scope,len(g)),group=j,reference='absolute',
                        **fields,**{f:v[j] for f,v in macro[a].items()}))
                tables['alarm'].append(dict(head(panel,a,scope,len(ix)),reference='absolute',**counts[a],
                                             **{f:v.mean() for f,v in macro[a].items()}))
            if panel!=FULL:
                continue
            for a in ('M2','J14',*b.arms):
                for ref in ('M2','J14'):
                    h=dict(head(panel,a,scope,len(ix)),reference=ref)
                    means={f:st.macro_delta(v,macro[ref][f]) for f,v in macro[a].items()}
                    for f,r in means.items():
                        tables['f1'].append(dict(h,metric=f,**r))
                    key=scope+'/'+a+'/'+ref
                    changes={}
                    for field in ('gain_loss','dense','parent_edges'):
                        z=changes[field]=total(rows[i]['delta'][key][field] for i in ix)
                        tables['alarm'].append(dict(h,kind=field,**z))
                    if a in PRIMARY and ref=='M2' and policy!='boxes_points':
                        gates[a+'/'+scope]=st.alarm_decision(means,changes,counts[a],counts[ref])
    assert len(gates)==4*sum(a in b.arms for a in PRIMARY)
    return gates

def capacity(tables,rows,checks,groups):
    # Witness zero is a single complete solution per file. The rest certify union only.
    n=len(rows)
    assert n==len(checks) and all(len(g) for g in groups)
    assert np.array_equal(np.sort(np.concatenate(groups)),np.arange(n))
    pools=rows[0]['capacity']
    for r,c in zip(rows,checks):
        assert r['capacity'].keys()==pools.keys()==c['checked'].keys()
        for arm,levels in r['capacity'].items():
            assert levels.keys()==pools[arm].keys()
            assert sum(len(q['witness']) for q in levels.values())==c['checked'][arm]
    for arm,levels in pools.items():
        for level in levels:
            parts=[r['capacity'][arm][level] for r in rows]
            for q,r in zip(parts,rows):
                assert q['status']=='OPTIMAL' and q['gap']==0 and q['witness']
                assert r['paid']['O']['single']<=q['value']==q['upper']<=q['forced']
                assert len(q['cost'])==len(q['choices'])==5 and min(q['choices'])>=1
                assert 1<=q['combinations']<=math.prod(q['choices'])
            net=[]
            for j,g in enumerate(groups):
                joint=sum(parts[i]['value'] for i in g)
                gain=joint-sum(rows[i]['paid']['O']['single'] for i in g)
                net.append(gain)
                tables['source'].append(dict(head(FULL,arm,'bound/'+level,len(g)),group=j,joint=joint,
                    forced=sum(parts[i]['forced'] for i in g),net=gain,normal=sum(parts[i]['cost'][0] for i in g),
                    repeat=sum(parts[i]['cost'][1] for i in g),repeat_window=sum(parts[i]['cost'][4] for i in g)))
            joint=sum(q['value'] for q in parts)
            edits=Counter(len(q['witness'][0]) for q in parts)
            positive=sum(v>0 for v in net)
            leave=sum(net)-max(net)
            tables['capacity'].append(dict(head(FULL,arm,level,n),joint=joint,upper=joint,net=sum(net),
                forced=sum(q['forced'] for q in parts),gap=0,infeasible=0,unresolved=0,
                witnesses=sum(len(q['witness']) for q in parts),combinations=sum(q['combinations'] for q in parts),
                unchanged=edits[0],one=edits[1],multiple=n-edits[0]-edits[1],
                sources_positive=positive,leave_min=leave,
                reachable=int(sum(net)>=10 and positive>=3 and leave>0) if level=='strict' else None))
            if n==822 and level=='cost' and arm in ('offers','score','geometry'):
                assert joint==dict(offers=690,score=706,geometry=711)[arm]

def paid(tables,panel,rows,groups):
    arms=rows[0]['paid'].keys()
    n=len(rows)
    assert all(len(g) for g in groups) and np.array_equal(np.sort(np.concatenate(groups)),np.arange(n))
    for r in rows:
        assert r['paid'].keys()==arms==r['guard'].keys()
        for a,z in r['paid'].items():
            assert z['windows']==5 and z['paid']==25==z['normal']+z['new']+z['repeat_global']
            assert z['single']-r['paid']['O']['single']==z['gain_single']-z['lost_single']
            if a in CONTROLS:
                assert z['edits']==r['paid']['LC1']['edits']
    totals={}
    for a in arms:
        net=[]
        for j,g in enumerate(groups):
            v=total(rows[i]['paid'][a] for i in g)
            net.append(v['gain_single']-v['lost_single'])
            tables['source'].append(dict(head(panel,a,'paid',len(g)),group=j,net=net[-1],
                 joint=v['single'],gain=v['gain_single'],loss=v['lost_single'],normal=v['normal'],
                 repeat=v['repeat_global'],paid=v['paid'],edits=v['edits']))
        v=totals[a]=total(r['paid'][a] for r in rows)
        g=total(r['guard'][a] for r in rows)
        h=head(panel,a,'actual',n)
        tables['paid'].append(dict(h,**v,net=sum(net),leave_min=sum(net)-max(net),
                                   sources_positive=sum(x>0 for x in net)))
        tables['guard'].append(dict(h,**g,unsafe=n-g['safe']))
        if a=='LC1':
            actual=net
            unsafe=n-g['safe']
        if a in CONTROLS or a in ('LC1','L0','O','V','early','ink','random','E4','E4_HASH'):
            tables['controls'].append(dict(h,edits=v['edits'],new_single=v['single'],normal=v['normal'],
                repeat=v['repeat_global'],paid=v['paid'],matched=int(a in CONTROLS or a=='LC1'),
                additional_requests=0,additional_tokens=0))
        if a.startswith('transfer/'):
            transitions={k:x for k,x in v.items() if '_to_' in k}
            assert sum(transitions.values())==v['targets']
            tables['transfer'].append(dict(h,**transitions,targets=v['targets'],changed=v['changed'],
                edits=v['edits'],lost_edges=g['long_edges_lost'],stop=int(g['long_edges_lost']>0)))
    if panel==FULL:
        assert totals['O']['paid']==20550 and totals['O']['single']==671 and totals['O']['visible_single']==977
        old=totals['L0']
        assert (old['gain_single'],old['lost_single'],old['single'])==(32,28,675)
    return st.location_gates(totals,actual,unsafe)

def locations(tables,b,panels,rows,checks):
    for panel,ix in panels.items():
        subset=[rows[i] for i in ix]
        groups=sources(b.prev.src[ix])
        decision=paid(tables,panel,subset,groups)
        if panel!=FULL:
            continue
        gates=decision
        capacity(tables,subset,[checks[i] for i in ix],groups)
        for name,expected in [('pair',1525),('point',305),('miss',None),('flags',None),('windows',None)]:
            counts=total(r['reasons'][name] for r in subset)
            if expected:
                assert sum(counts.values())==expected*len(ix)
            if name=='miss':
                assert sum(counts.values())==977-671
            if name=='windows':
                assert counts['total']==5*len(ix)
            for reason,count in sorted(counts.items()):
                tables['reasons'].append(dict(head(FULL,'LC1',name,len(ix)),reason=reason,count=count))
        for a in subset[0]['flow']:
            z=total(r['flow'][a] for r in subset)
            assert z['offered']>=z['feasible']>=z['paid']
            tables['flow'].append(dict(head(FULL,a,'nomination',len(ix)),**z))
        if 'W22' in b.opened['omissions']:
            tables['transfer'].append(dict(head(FULL,'W22','actual',len(ix)),missing=len(ix),
                    status=b.opened['omissions']['W22'],reason='missing_crops'))
    return gates
