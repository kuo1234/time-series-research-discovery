"""LC1, controlled nominations and one-window challenges. No label imports."""
import sys,itertools
from collections import Counter,defaultdict
from dataclasses import astuple
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import *
from receive22 import S0
import legal as l

READY="89b56ee24e9094b8f948b98e447b15308516731294d443a9a7c9dfece9719189"
VISUAL="936e6889585eac39b2f8e3b38ec064cc71f5aa5a66e5aab54967961f4922bcef"
JOINT=H/'joint_cache'
LEVELS=('geometry','score','r','slots','fixed','move','active','accepted','two','offers')

def proposals(f,a,v,u,visual,ink,k):
    groups=defaultdict(list)
    raw={tag:[] for tag in LEVELS}
    first,flags=Counter(),Counter()
    historical=loc.offers(np.asarray(v,dtype=float),a)
    for e,bad,better in l.trace(f,a,v):
        fail=set(bad)
        if 'near' in fail:
            fail.add('gap')
        if not better:
            fail.add('score')
        if e.r is None:
            fail.add('r')
        flags.update(fail)
        first[next(x for x in ('old','gap','fixed','cover','score','r','eligible') if x in fail or x=='eligible')]+=1
        if bad:
            continue
        raw['geometry'].append(e)
        if better:
            raw['score'].append(e)
            if e.p in historical:
                raw['offers'].append(e)
            if e.r is not None:
                groups[e.p].append(e)
                raw['r'].append(e)
    for g in groups.values():
        g.sort(key=lambda e:(v[e.d-a],e.d))
    offer={}
    def pick(name,score,accept=lambda p:True,n=2,second=None):
        chosen=[]
        for i in range(n):
            key=second if i%2 and second else score
            eligible=(p for p in groups if accept(p) and all(abs(p-e.p)>=3 for e in chosen))
            p=min(eligible,key=lambda p:(key(p),p),default=None)
            if p is None:
                break
            chosen.append(groups[p][0])
        offer[name]=chosen
    high=lambda p:-v[p-a]
    fine=lambda p:-u[p-a]
    pick('LC1',high,second=fine)
    pick('L1',high,lambda p:l.peak95(v,p-a))
    pick('L2',high)
    pick('E4',high,n=4,second=fine)
    pick('V',lambda p:-visual[p-a])
    pick('ink',lambda p:-ink[p-a])
    pick('early',lambda p:p)
    pick('random',lambda p:l.digest([22061,k,a,p]))
    pick('no_peak',high,lambda p:v[p-a]>sorted(v)[57])
    pick('no_q95',high,lambda p:(p==a or v[p-a]>v[p-a-1]) and (p==a+60 or v[p-a]>=v[p-a+1]))
    offer['E4_HASH']=sorted(offer['E4'],key=lambda e:l.digest(['LC1',k,a,e.p]))[:2]
    offer['L3a']=offer['LC1'][:1]
    offer['two']=offer['LC1']
    for name in ('L1','L2'):
        g=l.nominate(f,a,v,mode=name,require_r=False)
        offer[name+'_old']=[z[0] for z in g]
    near=defaultdict(list)
    for e,bad,better in l.trace(f,a,v,far=False):
        if not bad and better and e.r is not None:
            near[e.p].append(e)
    chosen=offer['near']=[]
    for score in (high,fine):
        eligible=(p for p in near if all(abs(p-e.p)>=3 for e in chosen))
        p=min(eligible,key=lambda p:(score(p),p),default=None)
        if p is not None:
            chosen.append(min(near[p],key=lambda e:(v[e.d-a],e.d)))
    approved={name:[e for e in edits if name.endswith('_old') or l.accept_visual(e,v,u)]
              for name,edits in offer.items()}
    slots=l.shortlist(f,a,v,u)
    assert offer['LC1']==[g[0] for g in slots]
    raw['slots']=[e for g in slots for e in g]
    raw['fixed']=offer['LC1']
    raw['accepted']=approved['LC1']
    raw['two']=raw['fixed']
    for e in raw['fixed']:
        for p in range(max(a,e.p-2),min(a+61,e.p+3)):
            moved=l.Edit(a,p,e.d,e.r)
            if moved in groups.get(p,()) and (p-e.r)*(e.p-e.r)>0:
                raw['move'].append(moved)
    raw['move']=sorted(set(raw['move']))
    return dict(offer=offer,approve=approved,all=raw,first=first,flags=flags)

def choose(f,windows,name):
    rows={a:w['approve'][name] for a,w in windows.items()}
    if name.endswith('_old'):
        edits=[v[0] for v in rows.values() if v]
        return l.slate(f,edits) or f.original
    if name!='E4':
        return l.choose(f,rows,limit=2 if name=='two' else 1,far=name!='near')
    # Visit the current window's slots in order, then abstain.
    def slates(i,remaining):
        if remaining==0:
            yield ()
        elif len(f.starts)-i>=remaining:
            for e in rows[f.starts[i]]:
                for rest in slates(i+1,remaining-1):
                    yield (e,*rest)
            yield from slates(i+1,remaining)
    for n in range(sum(bool(g) for g in rows.values()),-1,-1):
        for edits in slates(0,n):
            trial=l.slate(f,edits)
            if trial is not None:
                return trial
    raise AssertionError('no empty slate')

def matched(f,windows,actual,scores):
    """Uniform over legal complete slates, using prefix counts at window seams."""
    rng=np.random.Generator(np.random.PCG64(22061))
    parts={}
    for a in f.starts:
        origin=set(f.part(a))
        if origin<=set(actual):
            parts[a]=[tuple(sorted(origin))]
        else:
            parts[a]=[tuple(sorted(origin-{e.d}|{e.p})) for e in windows[a]['all']['r']]
        assert parts[a]
    opts=[parts[a] for a in f.starts]
    result={}
    for method in ('uniform','V','ink','early','random'):
        states={-3:(1,0,())}
        for a,possibilities in zip(f.starts,opts):
            old=set(f.part(a))
            new={}
            for pts in possibilities:
                add=set(pts)-old
                p=next(iter(add),None)
                value=0 if p is None or method=='uniform' else (
                    scores[a][method][p-a] if method in ('V','ink') else -p if method=='early' else rng.random())
                for prev,(count,score,witness) in states.items():
                    if pts and pts[0]-prev<3:
                        continue
                    last=pts[-1] if pts else prev
                    prior,top,best=new.get(last,(0,-float('inf'),()))
                    take=(rng.integers(prior+count)<count if method=='uniform' else score+value>top)
                    new[last]=(prior+count,max(top,score+value),witness+pts if take else best)
            states=new
        total=sum(v[0] for v in states.values())
        assert total>0
        if method=='uniform':
            i=rng.integers(total)
            for count,_,marks in states.values():
                if i<count:
                    break
                i-=count
        else:
            marks=max(states.values(),key=lambda v:v[1])[2]
        assert len(marks)==25 and l.spaced(marks)
        assert all(len(set(f.part(a))-set(marks))==len(set(f.part(a))-set(actual)) for a in f.starts)
        result['equal_'+method]=marks
    return result,total

def one(k):
    p=JOINT/k
    receipt=book[k]
    meta=load(p/'manifest.json',receipt['manifest'])
    z=arrays(p/'maps.npz',receipt['maps'])
    slots=load(p/'slots.json',receipt['slots'])
    f=l.File(meta['n'],tuple(sorted(meta['starts'])),tuple(meta['O']),tuple(meta['P0']))
    old=load(visual_dir/(k+'.json'),vis[k])
    assert old['n']==f.length and sorted(old['original']['O'])==list(f.original)
    source={w['start']:w for w in old['windows']}
    assert len(source)==len(old['windows'])==5
    scores,tracks,windows={},{},{}
    for j,a in enumerate(f.starts):
        w=source[a]
        assert w['positions']==list(range(a,a+61)) and w['quota']==len(f.part(a))
        v,u=z['z21'][j].tolist(),z['z15'][j].tolist()
        tracks[a]=z['z21'][j]
        scores[a]=dict(V=w['values']['V'],ink=w['values']['ri'])
        r=windows[a]=proposals(f,a,v,u,scores[a]['V'],scores[a]['ink'],k)
        assert r['all']['fixed']==[l.Edit(**g[0]) for g in slots['windows'][j]['slots']]
    original=loc.replace(f.length,f.starts,f.original,f.fixed,tracks)
    legacy=load(OLD/'fixed'/(k+'.json'),fixed[k])['z0']['Z21']
    assert original['marks']==legacy['marks']
    decisions={name:choose(f,windows,name) for name in windows[f.starts[0]]['offer']}
    assert list(decisions['LC1'])==slots['visual']
    decisions.update(O=f.original,L0=original['marks'])
    extra,total=matched(f,windows,decisions['LC1'],scores)
    decisions.update(extra)
    for a,row in windows.items():
        if set(f.part(a))-set(decisions['LC1']):
            row['all']['active']=row['all']['fixed']
        for field in ('offer','approve','all'):
            row[field]={name:[astuple(e) for e in edits] for name,edits in row[field].items()}
    return check(H/'payments'/(k+'.json'),dict(arms=decisions,windows=windows,possible=total,
                 prior=receipt['slots'],visual=vis[k],legacy=fixed[k]))

def challenge(f,starts,maps):
    assert set(starts)==set(f.starts) and l.spaced(maps,61)
    scores={a:np.stack([bg.ranks(z) for z in x]) for a,x in maps.items()}
    trials=[]
    for i,a in enumerate(starts):
        part=f.part(a)
        if not part or set(part)&set(f.fixed):
            continue
        keep=set(f.original)-set(part)
        old=scores[a][:,np.array(part)-a].min(1)
        for other in sorted(set(scores)-set(starts)):
            new=[]
            for j in np.argsort(-scores[other].min(0),kind='stable'):
                p=other+int(j)
                if all(abs(x-p)>=3 for x in (*keep,*new)):
                    new.append(p)
                if len(new)==len(part):
                    break
            if len(new)!=len(part):
                continue
            after=sorted(keep|set(new))
            improvement=scores[other][:,np.array(new)-other].min(1)-old
            supported=all(l.supported(f,d,after) for d in part)
            assert supported==all(loc.covered(d,after,f.fixed,f.length) for d in part)
            order=list(starts)
            order[i]=other
            loc.ctx_windows(f.length,after,order)
            trials.append(dict(slot=i,a=other,starts=order,marks=after,supported=supported,
                               gain=improvement.tolist(),floor=float(improvement.min()),k=len(part)))
    retain=dict(starts=list(starts),marks=list(f.original),slot=None,k=0)
    viable=sorted([r for r in trials if r['supported']],key=lambda r:(-r['floor'],r['slot'],r['a']))
    def best(fifth):
        return next((r for r in viable if r['floor']>0 and (not fifth or r['slot']==4)),retain)
    main=best(False)
    equal=[r for r in viable if r['k']==main['k']]
    rng=np.random.Generator(np.random.PCG64(22062))
    return dict(O=retain,W22=main,fifth=best(True),random=equal[rng.integers(len(equal))] if equal else retain,
                trials=trials)

def run(workers):
    global book,visual_dir,vis,fixed
    env()
    cfg=frozen(S0)
    ready=load(JOINT/'READY.json',READY)
    assert ready['pin']==S0
    book=load(JOINT/'done.json',ready['book'])['files']
    fixed=load(OLD/'fixed/done.json',cfg['books']['fixed'])['files']
    directory,=P.glob('rel4-pos.*/private')
    visual_dir=directory/'blind'
    v=load(directory/'blind.json',VISUAL)
    assert load(directory/'freeze.json',v['freeze'])['config']['code']['position.py']==sha(directory.parent/'position.py')
    vis=v['files']
    assert len(vis)==870 and book.keys()==vis.keys()==fixed.keys()==roster(cfg).keys()
    root=H/'payments'
    root.mkdir(exist_ok=True)
    pin=check(root/'recipe.json',dict(s0=S0,ready=READY,visual=VISUAL,code=sha(__file__),test=sha(H/'test_payment22.py')))
    restrict([Path(__file__).resolve(),root,visual_dir,JOINT,OLD/'fixed'],
             [OLD/'render',OLD/'alarm',OLD/'rank',directory/'score',directory/'bounds'])
    batch('payments',pin,sorted(book),workers,one)

if __name__=='__main__':run(*sys.argv[1:])
