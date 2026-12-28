"""A. Label joins, exact matched rollback expectation, original-hit counterfactuals."""
from collections import defaultdict
from itertools import product
from open_next import *
from open4 import KINDS
from score import paid


def average(rows):
    total=Counter()
    n=0
    for r,count in rows:
        n+=count
        total.update({k:v*count for k,v in r.items()})
    assert n
    return {k:v/n for k,v in total.items()}


def evaluate(c,points):
    totals,guards=paid(c,dict(paid=points))
    base=c.metrics(c.o)
    for a,ps in points.items():
        m=dict(totals[a])
        g=dict(guards[a])
        assert m['k']==25==m['normal']+m['repeat']+m['new']
        for k in ('normal','repeat'):
            g[k+'_up']=int(m[k]>base[k])
            g[k+'_down']=int(m[k]<base[k])
        g['unsafe']=int(bool(g['guard_loss'] or g['normal_up'] or g['repeat_up']))
        m['far']=len(c.far.intersection(ps))
        m['miss1']=m['miss2']=0
        for p in c.visible_single-set(ps):
            gap=min(abs(p-y) for y in ps)
            if gap<=2:
                m['miss'+str(gap)]+=1
        totals[a]=m
        guards[a]=g
    return totals,guards


def changes(c,ps):
    old,v,r=map(c.hit,(c.o,c.vit,ps))
    record=Counter()
    assert r<=old|v and old&v<=r
    for label,group in zip(KINDS,c.groups):
        for key,z in [('saved',(old-v)&r),('forgone',v-r),('still_lost',old-r),('retained',r-old)]:
            record[key+'_'+label]=len((z&group)-c.ignored)
            record[key+'_paid_'+label]=len(z&group)
    for key,ref in [('O',old),('V',v)]:
        record['dense_loss_'+key]=sum(g<=ref|c.d0 and not g<=r|c.d0 for g in c.dense)
        record['dense_gain_'+key]=sum(g<=r|c.d0 and not g<=ref|c.d0 for g in c.dense)
    return record


def force_windows(c,b,old,new):
    """Two distinct objectives: fewest O/V reverts; best unrestricted V score."""
    vals=np.zeros(b['n'],dtype=int)
    ws,options=[],[]
    required=[]
    for w,o,v in zip(b['windows'],old,new):
        vals[w['positions']]=w['values']['V']
        if c.hit(o)<=c.hit(v):
            continue
        required.append(w['start'])
    choices=[]
    for a,o,v in zip(c.starts,old,new):
        choices.append([o] if a in required or o==v else [v,o])
    revert=min((sum(z!=v for z,v in zip(group,new)),sum(group,())) for group in product(*choices)
               if ctl.spaced(sum(group,())))
    def score(ps):
        return int(vals[list(ps)].sum())
    if not required:
        return dict(files=1),dict()
    for w,o in zip(b['windows'],old):
        win=Window(dict(start=w['start'],choices=[o]),dict(V=vals))
        ok=(win.masks & win.mask(w['blocked']))==0
        for event in c.hit(o):
            mask=win.mask([p for p in win.points if c.at[p]==event])
            ok&=(win.masks&mask)!=0
        ws.append(win)
        options.append(np.flatnonzero(ok))
    _,best=choose(ws,options)
    c.valid(best,'P3')
    assert all(c.hit(o)<=c.hit([p for p in best if c.win[p]==a]) for a,o in zip(c.starts,old))
    assert score(c.vit)>=score(best)>=score(revert[1])
    return dict(files=1,affected=1,required_windows=len(required),min_rollback=revert[0],
                rollback_cost=score(c.vit)-score(revert[1]),best_cost=score(c.vit)-score(best),
                changed=len(set(best)-set(c.vit))),dict(rollback=revert[1],best=best)


def analyze(c,b,x,previous):
    old,new=ctl.check_file(c.starts,c.o,c.vit)
    stats=defaultdict(Counter)
    donor=defaultdict(Counter)
    dense={}
    proofs=[]
    for a in [*RULES,'sample']:
        z=changes(c,x['paid'][a])
        z.update(triggers=len(x['flags'][a]),affected=int(bool(x['flags'][a])),
                 fallback=int(x['states'][a] in (True,'seam_fallback')))
        dense[a]=z
    random={str(i):v for i,(_,v,_) in enumerate(x['random'])}
    m,g=evaluate(c,random)
    dense['matched']=average((changes(c,ps),1) for ps in random.values())
    dense['matched'].update(triggers=len(x['flags']['A3']),subsets=len(random),
        fallback=sum(row[2] for row in x['random'])/len(random),no_choice=int(len(random)==1),
        all_flagged=int(bool(x['flags']['A2']) and x['flags']['A2']==x['flags']['A3']))
    for j in x['flags']['A4']:
        o,v=old[j],new[j]
        (left,p,right),=ctl.flanks(o,v)
        q,=set(o)-set(v)-{p}
        a,b1=c.at[left],c.at[right]
        kind=('normal' if not (a or b1) else 'mixed' if not (a and b1) else 'same' if a==b1 else 'distinct')
        width=right-left
        assert (width==3)==(j in x['flags']['A3'])
        path='A3' if width==3 else 'width4'
        key=f'{path}/x{int(bool(c.at[p]))}_q{int(bool(c.at[q]))}'
        names=[path,key]
        if p in c.visible_single:
            names.extend([path+'/lost',key+'/lost'])
        true_pair=kind=='distinct'
        pair={a,b1}
        for name in names:
            row=stats[name]
            row.update(total=1,x_true=int(bool(c.at[p])),q_true=int(bool(c.at[q])),
                       x_single=int(p in c.visible_single),q_single=int(q in c.visible_single),
                       q_restored=int(c.at[q]!=0 and c.at[q] not in c.hit(c.vit)),
                       both_single=int(true_pair and pair<=c.groups[0]),
                       dense_pair=int(true_pair and any(pair<=z for z in c.dense)),
                       both_forgone=int(true_pair and not pair&c.hit(x['paid']['A4' if width==4 else 'A3'])))
            row[kind]+=1
        proofs.append(dict(x=p,other=q,left=left,right=right,kind=kind))
    for arm in [*RULES,'sample']:
        row=dense[arm]
        for i in x['flags'][arm]:
            ins=sorted(set(new[i])-set(old[i]))
            if len(ins)!=2:
                continue
            events=c.hit(ins)
            if len(events)==2:
                dist=ins[1]-ins[0]
                key=str(dist) if dist<5 else '5_15' if dist<=15 else '16plus'
                row['pair_'+key]+=1
                row['pair_dense']+=int(any(events<=z for z in c.dense))
                lost=events-c.hit(x['paid'][arm])
                row['pair_lost_both_'+key]+=int(len(lost)==2)
                row['pair_lost_any_'+key]+=int(bool(lost))
    for r in previous['forced']:
        p=r['origin']
        removed=set(c.vit)-set(r['forced'])
        removed={y for y in removed if c.win[y]==c.win[p]}
        assert removed
        e=c.hit(removed)
        alternatives=c.hit(set(c.vit)-removed)
        other=e-alternatives-c.ignored
        gap=min(abs(y-p) for y in removed)
        repeated=bool(e&(alternatives|c.ignored)) or len(e)<sum(bool(c.at[y]) for y in removed)
        row=donor['blocked' if r['blocked'] else 'unblocked']
        row.update(lost=1,more_than_2=int(gap>2),over15=int(gap>15),chain=int(len(removed)>1),
                   score_cost=r['loss'],other_event=int(bool(other)),other_single=len(other&c.groups[0]),
                   repeated=int(repeated),all_normal=int(not e),gap1=int(1 in r['neighbor_gap']))
        bucket='chain' if len(removed)>1 else 'other' if other else 'repeat' if repeated else 'normal'
        row['exclusive_'+bucket]+=1
    donor['whole_window'],force=force_windows(c,b,old,new)
    return (dict(flanks=stats,donor=donor,dense=dense),
            average((v,1) for v in m.values()),average((v,1) for v in g.values()),
            dict(flags=proofs,forced=force))
