"""POSTHOC / EXPOSED. Independent CPU scoring after the replay announcement."""
from collections import Counter, defaultdict
from pathlib import Path
from math import prod
import os,time
from lock_replay import OLD, P, BLIND, digest, replay, sign, verify_runs

ctl=replay.pilot.ctl


def combine_counts(z,joint):
    joint['rejected_products']=joint.pop('rejected')
    z.update(joint)
    assert z['proposed']>=z['eligible']>=z['selected']>=z['paid']
    assert z['paid']==z['proposed']-z['rejected']==z['paid_first']+z['paid_second']


def receipts(reg,records,queue,blind):
    byfile=defaultdict(dict)
    formats=defaultdict(lambda:defaultdict(Counter))
    images=defaultdict(dict)
    counts=Counter()
    for q,tag,k,j,rev,dot in reg['schedule']:
        rec=records[q]
        raw,finish=rec['text'],rec['finish']
        assert ctl.decode(0,rev,finish,raw)[0]=='invalid'
        text=replay.unwrap(finish,raw)
        kind,_=ctl.decode(0,rev,finish,text)
        changed=text!=raw
        outer=raw.startswith('```json\n') and raw.endswith('\n```') and raw.count('```')==2
        assert changed==(kind in replay.pilot.VALID)
        assert not changed or (outer and raw=='```json\n'+text+'\n```')
        name=tag+('_reverse' if rev else '_forward')
        stats=formats[k][name]
        stats.update(sent=1,stop=int(finish=='stop'),empty=int(not raw),truncated=int(finish=='length'),
                     json_fence=int(raw.startswith('```json\n') and raw.endswith('```') and raw.count('```')==2),
                     v1_invalid=1,outer_mismatch=int(not outer),inner_invalid=int(outer and not changed),
                     unwrapped=int(changed),valid=int(changed),invalid=int(kind=='invalid'))
        for label in replay.pilot.VALID:
            stats[label]+=int(kind==label)
        group='/'.join([reg['files'][k]['panel'],tag,'rev' if rev else 'fwd'])
        counts[group+'/'+kind]+=1
        if changed:
            counts[group+'/unwrapped']+=1
        byfile[k][tag,j,rev,dot]=dict(rec,text=text)
        if tag=='find':
            images[k,j][rev]=queue['tasks'][q]['png']
    assert dict(counts)==blind['replay'] and replay.sha(replay.encode(records))==blind['prior']['raw']
    pairs=defaultdict(list)
    for key,r in sorted(images.items()):
        pairs[r[False],r[True]].append(key)
    assert len(pairs)==359 and len(images)==360
    weights={key:(int(i==0),1/len(group)) for group in pairs.values() for i,key in enumerate(group)}
    return byfile,formats,weights


def summaries(c,decision,k,weights):
    buckets=defaultdict(Counter)
    sensitivity=defaultdict(Counter)
    for j,(a,row) in enumerate(zip(c.starts,decision['find'],strict=True)):
        w=set(range(a,a+61))
        target=w&c.M
        f,r=row['forward'],row['reverse']
        z=row['common']
        assert z==[p for p in f if p in r]
        m,n=len(target),len(z)
        first=int(n>0 and z[0] in target)
        second=int(n==2 and z[1] in target)
        bucket=buckets[f'{m}_{n}']
        bucket.update(windows=1,valid=int(row['valid']),targets=m,points=n,first_M=first,second_M=second,
                      rescue=int(second and not first),double_M=first*second,both_M=len(target.intersection(z)),
                      forward_only_M=len(target.intersection(f)-set(r)),reverse_only_M=len(target.intersection(r)-set(f)),
                      forward_M=len(target.intersection(f)),reverse_M=len(target.intersection(r)),
                      common_single=len(c.visible_single.intersection(z)),common_Z=len(c.outside.intersection(z)),
                      common_both_first=int(bool(f and r) and f[0]==r[0] and f[0] in target))
        events=c.hit(w)
        group='empty' if not events else 'fresh' if events-c.ignored else 'covered'
        keep,weight=weights[k,j]
        for name,x in [('all',1),('distinct',keep),('weighted',weight)]:
            sensitivity[name+'/'+group].update(windows=x,active=x*int(bool(n)),valid=x*int(row['valid']),
                                               points=x*n,normal=x*sum(not c.at[p] for p in z))
    return dict(mk=buckets,duplicate_sensitivity=sensitivity)


def adoption(v,c,b,decision):
    paid,guard=v.evaluate(c,decision['paid'])
    out={}
    old=ctl.partition(c.starts,c.o)
    assert all(old) and len(decision['attempts'])==30
    ink={p:t for w in b['windows'] for p,t in zip(w['positions'],w['values']['ri'])}
    for a,attempt in decision['attempts'].items():
        mode,name=a.split('_',1)
        ranked=decision['offers'][name]
        opts=v.options(b['windows'],old,ranked,c.p0,c.n,mode=='far')
        ps=decision['paid'][a]
        _,after=ctl.check_file(c.starts,c.o,ps)
        assert len(ps)==25 and all(len(set(t)-set(u))<=1 for u,t in zip(old,after))
        swaps=[]
        for start,o,ids,choices in zip(c.starts,old,ranked,opts,strict=True):
            if choices:
                d,p=min(choices,key=lambda pair:(ids.index(pair[1]),ink[pair[0]],pair[0]))
                assert ctl.covered61(d,(set(o)-{d})|{p},c.p0,c.n)
                assert mode=='any' or min(abs(p-y) for y in c.o)>=3
                swaps.append([start,d,p])
        assert swaps==attempt['swaps']
        selected={p for _,_,p in swaps}
        donors={d for _,d,_ in swaps}
        proposed=sorted((set(c.o)-donors)|selected)
        fallback=not ctl.spaced(proposed)
        assert attempt['state']==('seam_fallback' if fallback else 'ok')
        assert ps==(list(c.o) if fallback else proposed)
        new=set(ps)-set(c.o)
        offered={p for row in ranked for p in row}
        eligible={p for row in opts for _,p in row}
        assert new<=selected<=eligible<=offered
        z=Counter(fallback=int(fallback),unchanged=int(not new),no_donor=sum(bool(vv) and not ww for vv,ww in zip(ranked,opts)),
                  zero=sum(not row for row in ranked),safe_files=int(not guard[a]['unsafe']),
                  net=paid[a]['single']-paid['O']['single'],rejected=len(offered-new),
                  paid_first=sum(bool(row) and row[0] in new for row in ranked),
                  paid_second=sum(len(row)>1 and row[1] in new for row in ranked))
        for label,sites in [('proposed',offered),('eligible',eligible),('selected',selected),('paid',new)]:
            z.update({label:len(sites),label+'_M':len(sites&c.M),label+'_single':len(sites&c.visible_single),
                      label+'_F':len(sites&c.far),label+'_Z':len(sites&c.outside),
                      label+'_normal':sum(not c.at[p] for p in sites)})
        for start in c.starts:
            w=set(range(start,start+61))
            events=c.hit(w)
            kind='empty' if not events else 'fresh' if events-c.ignored else 'covered'
            z[kind+'_swaps']+=len(new&w)
            z[kind+'_incoming_normal']+=sum(not c.at[p] for p in new&w)
            z[kind+'_normal']+=sum(not c.at[p] for p in set(ps)&w)
        random='expect_'+a
        paid[random],guard[random],joint,_=v.one_swap(c,old,opts,ps,paid['O'])
        combine_counts(z,joint)
        assert z['legal']+z['rejected_products']==prod(len(opts[j]) for j in range(5) if set(after[j])-set(old[j]))
        assert paid[random]['edits']==len(new)==paid[a]['edits']
        assert all(paid[random][f'window{j}_edits']==paid[a][f'window{j}_edits'] for j in range(5))
        assert z['net']==paid[a]['gain_single']-paid[a]['loss_single']
        assert bool(guard[a]['unsafe'])==any(guard[a][key] for key in
                 ('lost_paid','edge_loss','dense_loss','union_loss','normal_up','repeat_up'))
        out[a]=z
    dense={a:{key:r[key] for key in ('edge_loss','edge_gain','dense_loss','union_loss','union_gain')}
           for a,r in guard.items()}
    return dict(paid=paid,guard=guard,dense=dense,adoption=out)


def score():
    opened=replay.read(P/'opened.json',os.environ['OPEN_REPLAY'])
    lock=replay.read(P/'locked.json',opened['locked'])
    assert lock.pop('utc')<opened['published']<opened['utc']<time.time() and lock==sign()
    blind=verify_runs()
    reg,answers,records=replay.ledgers(OLD)
    cfg=replay.read(OLD/'freeze.json',replay.PINS['freeze'])
    queue=replay.read(OLD/'queue.json',cfg['queue'])
    byfile,formats,weights=receipts(reg,records,queue,blind)
    assert answers['generated']==sum(r['usage']['completion_tokens'] for r in records.values())==33057
    import evaluate_h as v
    assert digest(Path(v.__file__))==lock['prior_evaluator'] and v.P==P
    assert digest(Path(v.nulls.__file__))==lock['nulls'] and digest(Path(v.pilot.__file__))==lock['pilot']
    sample=v.exposure(reg,queue)
    old=v.h.read(OLD/'eval.json','506c7d48fd2fb68a188dea25819b6666a122c47451af9341fbaa5ffe4e8d3faa')
    src,items=v.inputs()
    blocks=[]
    pins={}
    for k,meta in sorted(reg['files'].items()):
        d=items[k]
        assert d['anon']==meta['source'] and 'Full822' in d['panels']
        c,t,b,x,_=v.restore(src,d)
        frozen=replay.read(P/'first/decisions'/(k+'.json'),blind['decisions'][k])
        prior=v.h.read(OLD/'eval'/(k+'.json'),old['files'][k])['rows']
        assert frozen['paid']['O']==list(c.o) and all(frozen['offers'][a]==x['offers'][a] for a in replay.ARMS)
        rows,block=v.measure_views(c,frozen,byfile[k])
        rows.update(summaries(c,frozen,k,weights),format=formats[k])
        rows.update(adoption(v,c,b,frozen))
        rows['opportunity'],proof,checks=v.opportunities(c,frozen['offers'])
        rows.update(solver=dict(checks=checks),fixed=dict(receipts=v.fixed(src,k,d,c,t)),
                    views=prior['views'],sample=dict(files=sample[k]))
        assert rows['sample']==prior['sample'] and rows['fixed']==prior['fixed']
        for a in ('O','U','O_V','U_V','full'):
            assert rows['opportunity'][a]['S']==prior['opportunity'][a]['S']
        for a in ['O']+[mode+arm for mode in ('far_','any_') for arm in replay.ARMS]:
            assert rows['paid'][a]==prior['paid'][a] and rows['guard'][a]==prior['guard'][a]
        if meta['panel']=='H33':
            blocks.append(block)
        else:
            assert meta['panel']=='B39' and not c.M
        output=dict(rows=rows,proof=proof,decision=blind['decisions'][k])
        path=P/'eval'/(k+'.json')
        if path.exists():
            assert digest(path)==v.h.digest(output)
        else:
            v.h.save(path,output)
        pins[k]=digest(path)
    assert len(blocks)==33 and len(pins)==72
    null=v.chance(blocks)
    assert all(null[k]['hits']==null['uniform']['hits'] for k in ('shift','permute'))
    assert replay.sha(replay.encode(records))==blind['prior']['raw']
    if not (P/'registry.json').exists():
        v.h.save(P/'registry.json',reg)
    assert digest(P/'registry.json')==replay.PINS['registry']
    print(v.h.save(P/'eval.json',dict(files=pins,null=null,blind=BLIND,opened=os.environ['OPEN_REPLAY'],utc=time.time())))


if __name__=='__main__':
    score()
