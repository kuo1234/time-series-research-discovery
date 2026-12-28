"""H post-notice evaluation. No model access or changes to the blind policy."""
from collections import Counter,defaultdict
from datetime import datetime
from itertools import combinations
from bridge import *
from seal_h import REG,verify,receipt
from blind_next import options,ORDER
from score_next import one_swap
from flanks_next import evaluate
import json
import nulls
import csv


def check_order(answers,pin,post):
    date=datetime.fromisoformat(post['created_at']).timestamp()
    assert answers['utc']<date<time.time() and post['issue_url'].endswith('/issues/129')
    assert all(z in post['body'] for z in (pin,answers['raw'],h.digest(answers['decisions'])))
    return date


def notice():
    pin=sys.argv[2]
    answers=h.read(P/'answers.json',pin)
    post=json.load(sys.stdin)
    date=check_order(answers,pin,post)
    print(h.save(P/'opened.json',dict(utc=time.time(),published=date,post=post['id'],answers=pin)))


def chance(blocks):
    rows=defaultdict(Counter)
    w=[pair for block in blocks for pair in block]
    for ps,ms in w:
        k,m=len(ps),len(ms)
        actual=len(ms.intersection(ps))
        shifts=Counter(sum((p+i)%61 in ms for p in ps) for i in range(61))
        rows[f'uniform_{k}_{m}'].update(n=1,hits=actual)
        rows[f'shift_{shifts[0]}_{shifts[1]}_{shifts[2]}'].update(n=1,hits=actual)
    for mode in ('uniform','shift'):
        hit,mean,tail,pmf=nulls.distribution(w,mode)
        assert hit==sum(row['hits'] for name,row in rows.items() if name.startswith(mode))
        rows[mode].update(n=len(w),hits=hit,mean=mean,tail=tail)
    rng=np.random.default_rng(4218436)
    draws=np.zeros(10000,dtype=int)
    for block in blocks:
        matrix=np.array([[len(t.intersection(p)) for p,_ in block] for _,t in block])
        if matrix.any():
            perm=rng.permuted(np.tile(np.arange(5),(10000,1)),axis=1)
            draws+=matrix[np.arange(5),perm].sum(axis=1)
    a,m,p=nulls.within_file(blocks)
    assert a==hit and m==draws.mean() and p==(1+int((draws>=a).sum()))/10001
    rows['permute'].update(n=10000,hits=a,mean=m,tail=p,seed=4218436)
    for score,count in sorted(Counter(map(int,draws)).items()):
        rows['count_'+str(score)].update(n=count)
    return rows


def test_null():
    for k in (0,1,2):
        ms={0,30,60}
        ps=[30,60][:k]
        for mode in ('uniform','shift'):
            actual,mean,tail,_=nulls.distribution([(ps,ms)],mode)
            cases=combinations(range(61),k) if mode=='uniform' else [[(p+i)%61 for p in ps] for i in range(61)]
            v=[len(ms.intersection(t)) for t in cases]
            assert np.isclose(np.mean(v),mean) and np.isclose(sum(z>=actual for z in v)/len(v),tail)
    assert nulls.within_file([[([30],{30} if i==0 else set()) for i in range(5)]])[2]==1


def describe(c,ps):
    z=set(ps)
    assert len(ps)==len(z)<=2
    m=c.metrics(ps)
    r=Counter(points=len(ps),windows=1,active=int(bool(z)),double=int(len(z)==2),
          distinct_pair=int(len(c.hit(z))==2),repeat_pair=int(len(z)==2 and all(c.at[p] for p in z) and len(c.hit(z))==1),
          gap=sum(abs(p-q) for p,q in combinations(ps,2)),normal=m['normal'],single=m['single'],
          first_M=int(bool(ps) and ps[0] in c.M),second_M=int(len(ps)>1 and ps[1] in c.M),
          Z=len(z&c.outside),F=len(z&c.far),Fs=len(z&c.Fs),must=len(z&c.must),M=len(z&c.M))
    for i,tag in enumerate(('first','second')):
        q=set(ps[i:i+1])
        for name,pool in [('Z',c.outside),('F',c.far),('Fs',c.Fs),('must',c.must),('single',c.visible_single)]:
            r[tag+'_'+name]=len(q&pool)
        r[tag+'_normal']=sum(not c.at[p] for p in q)
    r.update(short2=m['short2'],long=m['long'],repeat=m['repeat'],outside=len(z-c.u))
    if len(z)==2:
        gap=r['gap']
        r['gap_'+(str(gap) if gap<3 else '3_5' if gap<=5 else '6_15' if gap<=15 else '16plus')]+=1
    return r


def measure_views(c,frozen,jobs):
    responses=defaultdict(Counter)
    cal=defaultdict(Counter)
    cons=Counter()
    supply=defaultdict(Counter)
    empty=defaultdict(Counter)
    block=[]
    for (tag,j,rev,dot),r in jobs.items():
        side='reverse' if rev else 'forward'
        out=responses[tag+'_'+side]
        a=c.starts[j]
        kind,ps=pilot.ctl.decode(a,rev,r['finish'],r['text'])
        rec=frozen['find' if tag=='find' else 'cal'][j]
        assert list(ps)==rec[side] and kind==rec[side[0]]
        http=r['record']
        usage=r['usage']
        out.update(sent=1,http_ok=int(http['status']==200),valid=int(kind in pilot.VALID),
                   http_error=int(http['status']!=200),unsent=0,retries=0,stopped=int(r['finish']=='stop'),
                   truncated=int(r['finish']=='length'),input_tokens=usage.get('prompt_tokens',0),
                   output_tokens=usage.get('completion_tokens',0),seconds=http['end']-http['start'])
        for label in (*pilot.VALID,'invalid','technical'):
            out[label]+=0
        out[kind]+=1
        if tag=='read':
            correct=ps==(a+dot,)
            category='edge' if dot in (0,60) else 'center' if dot==30 else 'inside'
            for name in (side,side+'_'+category):
                cal[name].update(tasks=1,exact=int(correct),off1=int(len(ps)==1 and abs(ps[0]-a-dot)==1),
                                 multiple=int(len(ps)==2),valid=int(kind in pilot.VALID))
            cal[side]['off2']+=int(len(ps)==1 and abs(ps[0]-a-dot)==2)
            cal[side]['uncertain']+=int(kind=='uncertain')
            if not rev:
                for name in ('both','both_'+category):
                    cal[name].update(tasks=1,exact=int(rec['correct']),valid=int(rec['valid']))
    for j,row in enumerate(frozen['find']):
        a=c.starts[j]
        w=set(range(a,a+61))
        targets=w&c.M
        event=c.hit(w)
        kind='empty' if not event else 'fresh' if event-c.ignored else 'covered'
        f,r,z=map(set,(row['forward'],row['reverse'],row['common']))
        assert z==f&r
        assert len(c.hit(targets))==len(targets)
        cons.update(windows=1,valid=int(row['valid']),invalid=int(not row['valid']),
             both_points=int(bool(f and r)),one_points=int(bool(f)!=bool(r)),no_points=int(not (f or r)),
             conflict=int(bool(f and r and not z)),same_order=int(row['same_order']),same_set=int(row['same_set']),
             opposite=int(row['same_set'] and not row['same_order']),active=int(bool(z)),
             both_none=int(row['f']==row['r']=='none'),both_uncertain=int(row['f']==row['r']=='uncertain'),
             only_forward_M=len((f-r)&targets),only_reverse_M=len((r-f)&targets),
             exact_M=len(z&targets),targets=len(targets),F=len(w&c.far),Fs=len(w&c.Fs),must=len(w&c.must),
             Z=len(w&c.outside),unique_Z=len(z&c.outside-c.P),unused=2-len(z),
             zero=int(not z),one=int(len(z)==1),two=int(len(z)==2),
             forward_only=int(bool(f) and not r),reverse_only=int(bool(r) and not f))
        block.append(([p-a for p in row['common']],{p-a for p in targets}))
        all_rows={arm:ls[j] for arm,ls in frozen['offers'].items()}
        all_rows.update(forward=row['forward'],reverse=row['reverse'])
        for name,ps in all_rows.items():
            v=describe(c,ps)
            selected=set(ps)
            for d in (1,2):
                v['near_M'+str(d)]=sum(min((abs(q-p) for p in ps),default=99)==d for q in targets)
                v['near_Z'+str(d)]=sum(min((abs(q-p) for p in ps),default=99)==d for q in w&c.outside)
            v.update(shared_Z=len(selected&z&c.outside),model_only_Z=len((z-selected)&c.outside),
                     peer_only_Z=len((selected-z)&c.outside),shared_points=len(z&selected))
            for pool,label in [(c.far,'F'),(c.Fs,'Fs'),(c.visible_single,'single')]:
                v['shared_'+label]=len(z&selected&pool)
                v['peer_only_'+label]=len((selected-z)&pool)
                v['model_only_'+label]=len((z-selected)&pool)
            supply[name].update(v)
            empty[name+'/'+kind].update(v)
    assert len(c.hit(c.M))==len(c.M)==cons['targets']
    return dict(responses_summary=responses,calibration=cal,consensus=dict(main=cons),supply=supply,empty=empty),block


def adoption(c,b,frozen):
    paid,guards=evaluate(c,frozen['paid'])
    dense={}
    out={}
    old=pilot.ctl.partition(c.starts,c.o)
    assert all(old), 'historical positive quotas required for parent expectation'
    for a,attempt in frozen['attempts'].items():
        mode,name=a.split('_',1)
        ranked=frozen['offers'][name]
        opts=options(b['windows'],old,ranked,c.p0,c.n,mode=='far')
        ps=frozen['paid'][a]
        new=set(ps)-set(c.o)
        offered={p for row in ranked for p in row}
        eligible={p for row in opts for _,p in row}
        selected={p for _,_,p in attempt['swaps']}
        fallback=attempt['state']=='seam_fallback'
        assert selected<=eligible<=offered and new==(set() if fallback else selected)
        z=Counter(fallback=int(fallback),unchanged=int(not new),no_donor=sum(bool(v) and not w for v,w in zip(ranked,opts)),
                  zero=sum(not v for v in ranked),safe_files=int(not guards[a]['unsafe']),
                  net=paid[a]['single']-paid['O']['single'],rejected=len(offered-new),
                  paid_first=sum(bool(v) and v[0] in new for v in ranked),
                  paid_second=sum(len(v)>1 and v[1] in new for v in ranked))
        for label,sites in [('proposed',offered),('eligible',eligible),('selected',selected),('paid',new)]:
            z.update({label:len(sites),label+'_M':len(sites&c.M),label+'_single':len(sites&c.visible_single),
                      label+'_F':len(sites&c.far),label+'_Z':len(sites&c.outside),
                      label+'_normal':sum(not c.at[p] for p in sites)})
        for i,start in enumerate(c.starts):
            w=set(range(start,start+61))
            events=c.hit(w)
            kind='empty' if not events else 'fresh' if events-c.ignored else 'covered'
            z[kind+'_swaps']+=len(new&w)
            z[kind+'_incoming_normal']+=sum(not c.at[p] for p in new&w)
            z[kind+'_normal']+=sum(not c.at[p] for p in set(ps)&w)
        random='expect_'+a
        paid[random],guards[random],joint,_=one_swap(c,old,opts,ps,paid['O'])
        assert paid[random]['edits']==len(new)
        assert all(paid[random][f'window{j}_edits']==paid[a][f'window{j}_edits'] for j in range(5))
        z.update(joint)
        out[a]=z
    for a,r in guards.items():
        dense[a]={k:r[k] for k in ('edge_loss','edge_gain','dense_loss','union_loss','union_gain')}
    return dict(paid=paid,guard=guards,dense=dense,adoption=out)


def opportunities(c,offers):
    v={p for r in offers['V'] for p in r}
    model={p for r in offers['model'] for p in r}
    A=set(c.o)
    solver=Solver(c)
    table={}
    for tag,pool,one,guard in [
        ('O',A,False,False),('U',c.u,False,False),('full',set(c.pos),False,False),
        ('O_V',A|v,False,False),('U_V',c.u|v,False,False),
        ('O_model',A|model,False,False),('U_model',c.u|model,False,False),
        ('U_both',c.u|model|v,False,False),('U_without_M',c.u|(model-c.M),False,False),
        ('U_fill',c.u|(model-c.visible_single),False,False),('U_only_single',c.u|(model&c.outside),False,False),
        ('one_model',A|{p for p in model if min(abs(q-p) for q in A)>=3},True,True),
        ('one_M',A|(model&c.M),True,True)]:
        rows,con=solver.suite(tag,pool,one,guard)
        table[tag]=dict(**rows[tag+'/S'],**con,min_M=rows[tag+'/min']['M'],max_M=rows[tag+'/max']['M'],
                        first_M=rows[tag+'/first']['M'],then_S=rows[tag+'/first']['S'])
    return table,solver.log,dict(solver.checks+solver.op.checks)


def exposure(reg,q):
    """Reconcile the pinned content ledger and previous use; no inferred parentage."""
    base=Path(os.environ['PARENT'])/'night16_all870'
    jobs=h.read(base/'jobs.json',h.PINS['registry'])
    entries=h.read(base/'registry.json',jobs['registry'])
    old=Path(os.environ['ORIGINAL_H'])
    assert h.sha(old/'cpu/roster.csv')=='e42e96ee9ce5334f6f0cbab85c3f311d0442d0ae69b846216a799115fc2e4190'
    roster={r['key']:r for r in csv.DictReader((old/'cpu/roster.csv').open())}
    earlier=h.read(old/'h.json','02551b5b29312ebbaf6002222fb73293042a710fec0eeef42f8c7c0751c64300')
    content=Counter(r['x'] for r in entries.values())
    copies=Counter(t['payload'] for t in q['tasks'].values())
    meta={}
    for k,r in reg['files'].items():
        row=entries[k]
        key=row['key']
        assert row['x']==r['x'] and content[row['x']]==1
        assert (key in roster)==(row['scope']=='old')
        assert not roster.get(key,{}).get('mother')
        if key in roster:
            assert roster[key]['source']==row['source'] and int(roster[key]['T'])==row['n']
        meta[k]=dict(nfiles=1,cal_files=int(k in reg['cal']),seen=1,unique_content=1,parent_unknown=1,
                     prior350=int(key in roster),prior_rel1=int(key in earlier),previous_position=1,
                     repeated_images=sum(copies[q['tasks'][i]['payload']]>1 for i,_,file,*_ in reg['schedule'] if file==k))
    assert sum(r['repeated_images'] for r in meta.values())==4 and len(copies)==958
    return meta


def run():
    opened=h.read(P/'opened.json',os.environ['H_OPEN'])
    answers=h.read(P/'answers.json',opened['answers'])
    assert answers['utc']<opened['published']<opened['utc']<time.time()
    cfg,q=verify(answers['freeze'])
    reg=h.read(P/'registry.json',REG)
    files=reg['files']
    sample=exposure(reg,q)
    byfile=defaultdict(dict)
    raw={}
    for key,tag,k,j,rev,dot in reg['schedule']:
        raw[key]=r=receipt(key,q['tasks'][key],answers['freeze'],cfg['model'])
        byfile[k][tag,j,rev,dot]=r
    assert h.digest(raw)==answers['raw']
    src,items=inputs()
    blocks=[]
    pins={}
    sums=defaultdict(Counter)
    for k,meta in sorted(files.items()):
        d=items[k]
        assert meta['source']==d['anon'] and 'Full822' in d['panels']
        c,t,b,x,_=restore(src,d)
        blind=h.read(P/'decisions'/(k+'.json'),answers['decisions'][k])
        rows,block=measure_views(c,blind,byfile[k])
        rows.update(adoption(c,b,blind))
        rows['opportunity'],log,checks=opportunities(c,blind['offers'])
        rows['solver']=dict(checks=checks)
        rows['fixed']=dict(receipts=fixed(src,k,d,c,t))
        rows['sample']=dict(files=sample[k])
        rows['views']=dict(processor=dict(images=len(byfile[k]),ticks=61*len(byfile[k]),
                 aligned=len(byfile[k]),width=1024*len(byfile[k]),height=736*len(byfile[k]),pitch=16*len(byfile[k])))
        label=meta['panel']
        if label=='H33':
            blocks.append(block)
        else:
            assert not c.M
        for a in ['O','U_V','full','U_model','one_model']:
            sums[label].update({a:rows['opportunity'][a]['S']})
        sums[label].update(rows['consensus']['main'])
        path=P/'eval'/(k+'.json')
        output=dict(rows=rows,proof=log,decision=answers['decisions'][k])
        if path.exists():
            assert h.sha(path)==h.digest(output)
        else:
            h.save(path,output)
        pins[k]=h.sha(path)
    assert [sums['H33'][k] for k in ('O','U_V','full','targets','must')]==[410,467,515,84,26]
    result=chance(blocks)
    for label,row in sums.items():
        print(label,dict(row))
    print([result[k] for k in ('uniform','shift','permute')])
    print(h.save(P/'eval.json',dict(files=pins,null=result,opened=os.environ['H_OPEN'],utc=time.time())))


if __name__=='__main__':
    test_null()
    notice() if len(sys.argv)>1 else run()
