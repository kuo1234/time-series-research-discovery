"""A and C: recompute each paid event and each nearest/matched displacement."""
from collections import Counter,defaultdict
from functools import lru_cache
from join import ready,case,P,s,os,read,W
from position import ARMS,q,nearest,digest
from open4 import KINDS


def assign(left,right,radius=None):
    # Absolute distance on ordered points admits a non-crossing minimizer.
    @lru_cache(None)
    def best(i,j):
        if i==len(left) or j==len(right):
            return 0,0,()
        ans=min(best(i+1,j),best(i,j+1))
        cost=abs(left[i]-right[j])
        if radius is None or cost<=radius:
            n,v,tail=best(i+1,j+1)
            ans=min(ans,(n-1,v+cost,((left[i],right[j]),)+tail))
        return ans
    return best(0,0)[2]


def bucket(x):
    d=abs(x)
    return str(d) if d<=2 else '3_5' if d<=5 else '6_15' if d<=15 else '16plus'


def displacement(stats,x,y,old,same):
    z=y-x
    key=bucket(z)
    side='right' if z>0 else 'left'
    kind='retained' if y in old else 'inserted'
    place='same' if same else 'cross'
    stats.update(['pairs',side,kind,place,'d'+key,side+key,kind+key,place+key])
    stats['distance']+=abs(z)
    stats['signed']+=z


def keep_test(c,t,r,p,events):
    a=r['start']
    old=tuple(x for x in c.o if c.win[x]==a)
    other=set(c.o)-set(old)
    actual=tuple(x for x in c.vit if c.win[x]==a)
    v=dict(zip(r['positions'],r['values']['V']))
    assert q.choose(v,a,old,other)==actual
    forced=q.choose({**v,p:v[p]+100000000},a,old,other)
    assert p in forced and p not in actual
    diff=sum(v[z] for z in actual)-sum(v[z] for z in forced)
    assert diff>=0
    removed=set(actual)-set(forced)
    incoming=set(forced)-set(actual)
    assert len(incoming)==len(removed) and p in incoming
    blocked=[x for x in actual if abs(p-x)<3]
    assert set(blocked)<=removed
    before=set(actual)-set(old)
    near=p+nearest(p,actual)
    i=c.at[p]-1
    gaps=[]
    if i:
        gaps.append(int(t.lo[i]-t.hi[i-1]))
    if i+1<len(t.lo):
        gaps.append(int(t.lo[i+1]-t.hi[i]))
    ties=r['ties']
    j=p-a
    same=int(v[p]==v[near])
    floats=r['values']['vf']
    raw=int(floats[j]==floats[near-a])
    events.append(dict(origin=p,forced=forced,loss=diff,blocked=blocked,neighbor_gap=gaps))
    result=Counter(tested=1,objective_loss=diff,tie=int(not diff),positive=int(diff>0),
                   near1=int(abs(near-p)==1),near1_tie=int(abs(near-p)==1 and not diff),
                   left_tie=int(not diff and near<p),right_tie=int(not diff and near>p),
                   fewer_edits=int(len(before)<len(set(forced)-set(old)) and not diff),
                   lex_tie=int(len(before)==len(set(forced)-set(old)) and not diff),
                   blocked1=sum(abs(x-p)==1 for x in blocked),blocked2=sum(abs(x-p)==2 for x in blocked),
                   saturated=int(len(before)==2),chain=int(len(removed)>1),changed=len(removed),
                   blocked_both=int(len(blocked)==2),no_block=int(not blocked),
                   raw_nearest=raw,round_nearest=same,only_round=same-raw,
                   tied_raw=int(ties['vf'][j]>1),tied_round=int(ties['V'][j]>1))
    result['gap_'+(bucket(min(gaps)) if gaps else 'none')]+=1
    result['loss_'+('zero' if diff==0 else '1_100' if diff<=100 else '101_1000' if diff<=1000 else 'over1000')]+=1
    return result


def distances(c,t,b):
    tally=defaultdict(Counter)
    ties=Counter()
    events=[]
    o=set(c.o)
    for arm in ('V','L'):
        points=set(b['original'][arm])
        lost=(o-points)&c.visible_single
        matches=set()
        for r in b['windows']:
            window=set(r['positions'])
            left=sorted(lost&window)
            right=sorted(points&window)
            for x in left:
                ds=r['dist'][arm][x-r['start']]
                for key,d in zip(('nearest','within','other'),ds):
                    y=x+d
                    assert y in points and y!=x
                    displacement(tally[arm+'_'+key],x,y,o,c.win[y]==c.win[x])
                    if key=='nearest':
                        matches.add(y)
                        assert d==nearest(x,points)
                if arm=='V':
                    ties.update(keep_test(c,t,r,x,events))
            for key,targets,limit in [('paired',right,None),('changed',sorted(set(right)-o),None),
                                      ('paired1',right,1),('paired2',right,2)]:
                ans=assign(left,targets,limit)
                dst=tally[arm+'_'+key]
                dst['unmatched']+=len(left)-len(ans)
                for x,y in ans:
                    displacement(dst,x,y,o,True)
        tally[arm+'_nearest']['distinct_marks']=len(matches)
        assert tally[arm+'_nearest']['pairs']==len(lost)
    for x in sorted(c.visible_single-c.u):
        w=b['windows'][c.starts.index(c.win[x])]
        for key,d in zip(('nearest','within'),w['dist']['O'][x-c.win[x]][:2]):
            stats=tally['missing_'+key]
            displacement(stats,x,x+d,o,c.win[x+d]==c.win[x])
            stats['over2']+=int(abs(d)>2)
            stats['over1']+=int(abs(d)>1)
    return dict(tally),ties,events


def proposals(c,b):
    info=Counter(files=1,positions=305,windows=5,visible=len(c.visible_single),represented=len(c.visible_single&c.u))
    ties=Counter()
    supply=defaultdict(Counter)
    empty=defaultdict(Counter)
    for r in b['windows']:
        a=r['start']
        ps=r['positions']
        assert r['reverse'][::-1]==ps==list(range(a,a+61))
        assert r['quota']==c.quota[a]
        valid={p for i,p in enumerate(ps) if r['sites']>>i&1}
        assert c.u.intersection(ps)<=valid
        info.update(dict(roundtrips=2*len(ps),endpoints=2,seams=len(r['seams']),blocked=len(r['blocked']),
                         joint_sets=r['sets'],extendible=r['legal'],selectable=len(valid),
                         selectable_single=len(valid&c.visible_single),last=int(ps[-1]==b['n']-1)))
        for name,counts in r['ties'].items():
            ties[name+'_tied']+=sum(x>1 for x in counts)
        for name,k in (('V','vf'),('L','lf')):
            ties[name+'_round_only']+=sum(x>y for x,y in zip(r['ties'][name],r['ties'][k]))
        hit=c.hit(ps)
        kind='empty' if not hit else 'fresh' if hit-c.ignored else 'covered'
        for arm in ARMS:
            for n in (1,2):
                tag=f'{arm}{n}'
                proposed=set(r['proposals'][arm][:n])
                assert len(proposed)==n and proposed<=set(ps)
                selected=proposed&c.visible_single
                outside=proposed-c.u
                row=supply[tag]
                row.update(windows=1,points=n,valid=len(proposed&valid),
                           together=int(r['joint'][arm] if n==2 else proposed<=valid),
                           original=len(proposed&set(c.o)),known=n-len(outside),outside=len(outside),
                           normal=sum(not c.at[x] for x in proposed),single=len(selected),
                           outside_single=len(selected&outside),eligible_new=len(selected&outside&valid),
                           short2=len(c.hit(proposed)&c.target&c.groups[1]),
                           long=len(c.hit(proposed)&c.target&c.groups[2]))
                empty[tag][kind+'_windows']+=1
                empty[tag][kind+'_proposals']+=n
                empty[tag][kind+'_normal']+=sum(not c.at[x] for x in proposed)
                empty[tag][kind+'_new']+=len(c.hit(proposed)&c.target)
                empty[tag][kind+'_new_single']+=len(selected&outside)
    for row in supply.values():
        row['opportunity']=int(row['outside_single']>0)
    return dict(index=dict(grid=info),supply=dict(supply),empty=dict(empty)),ties


def paid(c,b):
    old=set(c.o)
    before=c.hit(old)
    base_edges=c.edges(old)
    complete=[g for g in c.dense if g<=before|c.d0]
    totals={}
    safety={}
    cache={}
    for arm,ps in b['paid'].items():
        key=tuple(ps)
        if key not in cache:
            assert q.valid(ps) and Counter(c.win[p] for p in ps)==c.quota
            incoming=set(ps)-old
            swaps=Counter(c.win[p] for p in incoming)
            assert max(swaps.values(),default=0)<=2
            m=c.metrics(ps)
            hit=c.hit(ps)
            missing=before-hit
            extra=hit-before
            m.update(changed=int(bool(incoming)),edits=len(incoming),same_windows=5-len(swaps),
                     one_window=sum(n==1 for n in swaps.values()),two_window=sum(n==2 for n in swaps.values()),
                     outside=len(incoming-c.u),outside_single=len((incoming-c.u)&c.visible_single),
                     opportunity=int(m['single']>len(old&c.visible_single)))
            for j,a in enumerate(c.starts):
                m[f'window{j}_edits']=swaps[a]
            g=dict(lost_paid=len(missing),gain_paid=len(extra),edge_loss=len(base_edges-c.edges(ps)),
                   edge_gain=len(c.edges(ps)-base_edges),dense_loss=sum(not x<=hit|c.d0 for x in complete),
                   union_loss=len(missing-c.d0),union_gain=len(extra-c.d0))
            for label,group in zip(KINDS,c.groups):
                g['lost_'+label]=len(missing&group)
                g['added_'+label]=len(extra&group)
                m['loss_'+label]=len((missing&group)-c.ignored)
                m['gain_'+label]=len((extra&group)-c.ignored)
            g['guard_loss']=int(bool(missing or g['edge_loss'] or g['dense_loss']))
            cache[key]=m,g
        totals[arm],safety[arm]=cache[key]
    for arm,m in totals.items():
        if arm.startswith('random_'):
            assert all(m[f'window{j}_edits']==totals[arm[7:]][f'window{j}_edits'] for j in range(5))
    return totals,safety


def one(c,t,b,d):
    summary,raw=proposals(c,b)
    near,keep,events=distances(c,t,b)
    cost,guard=paid(c,b)
    parent=read(W/'options'/(d['key']+'.json'),d['old_options'])['data']['paid']
    for arm in 'OVL':
        ref=parent[arm+'-O']
        for key in ('single','short2','long','normal','repeat','gain_single','loss_single','edits'):
            assert cost[arm][key]==ref[key]
        for key in ('guard_loss','edge_loss','dense_loss','lost_paid'):
            assert guard[arm][key]==ref[key]
    fixed=read(W/'bounds'/(d['key']+'.json'),d['old_bounds'])['checks']
    summary.update(near=near,ties=dict(forced=keep,positions=raw),paid=cost,guards=guard,fixed=dict(receipts=fixed))
    return summary,events


def main():
    src,items=ready()
    stats=Counter()
    for k,d in sorted(items.items()):
        path=P/'score'/(k+'.json')
        if path.exists():
            continue
        c,t,b=case(src,k,d)
        summary,events=one(c,t,b,dict(d,key=k))
        s.save(path,dict(blind=d['blind'],truth=d['truth'],reg=os.environ['REG'],summary=summary,
                         forced=events,proof_digest=digest(events)))
        if 'Full822' in d['panels']:
            stats.update(summary['ties']['forced'])
    print(dict(stats))


if __name__=='__main__':
    main()
