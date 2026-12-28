"""Audit archived decisions and enumerate single-stage and joint opportunity bounds."""
from collections import defaultdict,Counter
from pathlib import Path as P
import csv
import gzip
import json
import os
import sys
from hashlib import sha256
import numpy as np
import opening as op

old=P(os.environ['PREV'])
cross=P(os.environ['CROSS'])
local=P(os.environ['LOCAL'])
dev=P(os.environ['DEV'])
root=op.W/'replay'
sys.path.insert(0,str(old/'public/code'))
from metrics import matching
from protocol import pick
sys.path.pop(0)


def optimum(ids,lens,parents,reference,choices):
    """One mark per selected parent. Mandatory long edges reserve their own slot."""
    primary={ids[p] for l,r,p in parents}|{0}
    must={i:ids[x] for i,x in reference.items() if lens[ids[x]]>60 and ids[x]!=ids[parents[i][2]]}
    if len(choices)<len(reference) or any(i not in choices or e not in set(ids[list(choices[i])]) for i,e in must.items()):
        return None
    edges={i:{e for e in ids[list(xs)] if e not in primary and lens[e]<=60}
           for i,xs in choices.items() if i not in must}
    cap=len(reference)-len(must)
    if not cap:
        return 0
    return len(matching(edges,cap))


def count(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def run():
    src,items,c=op.setup()
    history=op.read(op.W/'freeze.json',op.read(op.W/'opening.json',os.environ['OPEN'])['freeze'])['history']
    tables=defaultdict(Counter)
    supplied=op.read(local/'public/pred_seal.json','688201e1e080cc9f9b2168a89241ce982dee95428bf09298b85a9cf670e2bfda')['files']
    originals=op.read(cross/'private/sealed.json','12883d426455d0a8c7055a975c250d53e0eb89a1a0ccb8865486dcc1a83790b3')
    originals={r['key']:r for r in originals if r['panel']=='Bi'}
    transfer=op.read(cross/'private/transfer.json','de7beee3c4b74accaffc08d137730ae617bfcbcf69ba168622ed1ace0f7c0576')
    for f in (root/'public').glob('*.csv'):
        op.s.check(f,op.s.digest(old/'public'/f.name))
    assert len(list((root/'public').glob('*.csv')))==12
    for row in count(root/'public/counts.csv'):
        prefix=row['stage'],row['panel'].split('_')[0],row['arm']
        t=tables[prefix]
        t.update({a:int(row[a]) for a in 'extra single two60 long new normal repeat repair second'.split()})
        t['files']+=1
    for row in count(root/'public/losses.csv'):
        t=tables[row['stage'],row['panel'].split('_')[0],row['arm']]
        t[row['change']+'_'+row['kind']]+=1
        if row['kind']=='single' and row['change']=='gain':
            t['single_'+row['role']]+=1
    for row in count(root/'public/gap.csv'):
        t=tables['H',row['panel'].split('_')[0],'ADD1']
        t['micro_only' if int(row['original20']) else 'high_p0' if 'high_P0' in row['reason'] else 'high_hit']+=1
    for row in count(root/'public/bounds.csv'):
        if row['arm'].startswith('all35'):
            tables['H',row['panel'].split('_')[0],'ADD1'][row['arm']]+=int(row['upper'])
    observed=Counter()
    for k,d in items.items():
        if d['scope']!='old':
            continue
        r,y,_=op.load(src,k,d)
        with np.load(op.s.check(op.B/d['lane']/(k+'.npz'),d['pred'])) as z:
            v=z['M2']
        fingerprint=sha256(f'{v.shape}|{v.dtype.str}|'.encode()+v.tobytes()).hexdigest()
        observed[fingerprint,sha256(y.astype(np.int8).tobytes()).hexdigest(),tuple(map(tuple,r['strict']['case']['boxes'])),tuple(r['raw'])]+=1
    prior=Counter()
    responses={sm:json.loads((dev/(sm+'.pred')).read_bytes())['files'] for sm in ['Bi','CAP240']}
    for stage,pin in history.items():
        for case in op.read(root/'private'/stage,pin)['cases']:
            sm=case['mode']
            k=case['key']
            h=stage=='h.pred'
            y=np.load((P(os.environ['TRUTH']) if h else dev)/(k+'.npy')).astype(int)
            ids=y*np.cumsum(np.diff(np.r_[0,y])==1)
            lens=np.bincount(ids)
            lens[0]=0
            parents=case['parents']
            arms={a:{int(i):x for i,x in q.items()} for a,q in case['arms'].items()}
            ref=arms['HEIGHT' if h else 'true_000']
            primary={ids[p] for l,r,p in parents}|{0}
            short={e for e in range(1,len(lens)) if lens[e]<=60}
            seen_all=set().union(*(set(ids[l:r]) for l,r,p in parents))
            if h:
                ev=json.loads(gzip.decompress(op.s.check(local/'private'/(k+'.json.gz'),supplied[k]).read_bytes()))['evidence']
                cells=[t for t in ev if t['W']==60 and t['asked']]
                visible={x for t in cells for x in range(t['j']*60,(t['j']+1)*60)}
                by_micro={t['micro']:t['start'] for t in cells if t['valid']}
                if sm=='Bi':
                    prior[case['hashes']['d_hash'],sha256(y.astype(np.int8).tobytes()).hexdigest(),
                          tuple((l,r) for l,r,p in parents),tuple(p for l,r,p in parents)]+=1
                    oldr=originals[k]
                    removed=set(oldr['old_drop']['NEG']['selected'])
                    after=set().union(*(set(ids[l:r]) for i,(l,r,p) in enumerate(parents) if i not in removed))
                    b=transfer[k]['pools']['B20']
                    negatives=[v for v in b if v['negative']]
                    low=sorted((v for v in b if v['seen']),key=lambda t:(t['raw'],t['l']))[:len(negatives)]
                    assert all(t in low for t in negatives)
                    tables['H',sm,'veto'].update(files=1,removed=len(removed),events_lost=len(seen_all-after-{0}),
                        new_negative=len(low),new_overlap=len(negatives),new_wrong=sum(bool(y[t['l']:t['r']].any()) for t in low))
            for mark in (['ADD1'] if h else ['true','plain','sham']):
                selected=arms[mark if h else mark+'_111']
                t=tables['H' if h else 'DEV1',sm,mark+'_supply']
                t.update(files=1,extra=len(ref),primary_short=len(primary&short),covered_unhit=len((seen_all-primary)&short))
                frames,grids,points,joint,optimistic={},{},{},{},{}
                if h:
                    for i,(l,r,p) in enumerate(parents):
                        legal={x for x in visible if l<=x<r and x!=p}
                        known={x for x in by_micro if l<=x<r and x!=p}
                        if known:
                            frames[i]={next(x for x in by_micro if x in known)}
                            joint[i]={x for m in known for x in range(by_micro[m],by_micro[m]+5) if l<=x<r and x!=p}
                        if legal:
                            optimistic[i]=legal
                        if i in selected:
                            x=selected[i]
                            assert x in known
                            frames[i]={x}
                            grids[i]=known
                            points[i]={u for u in range(by_micro[x],by_micro[x]+5) if l<=u<r and u!=p}
                    t['no_micro']+=sum(v['start'] is not None and not v['valid'] for v in cells)
                else:
                    plan=case['plan']
                    visible=set()
                    for v in plan['pool']:
                        i=v['i']
                        votes=responses[sm][k]['votes'][str(i)]
                        j,accepted=pick(v,votes[mark])
                        slots=[a+u if u is not None else hi for a,u,hi in zip(v['starts'],votes['offset'],v['hi'])]
                        frames[i]={slots[j]}
                        joint[i]={x for a in v['starts'] for x in range(a,a+5)}
                        visible.update(joint[i])
                        t['refuse']+=int(not accepted)
                        t['no_micro']+=sum(x is None for x in votes['offset'])
                        if i in selected:
                            assert selected[i]==slots[j]
                            grids[i]=set(slots)
                            points[i]=set(range(v['starts'][j],v['starts'][j]+5))
                    optimistic=joint
                shown=set(ids[list(visible)])&short-primary
                legal=set(ids[list(set().union(*joint.values()))])&short-primary
                chosen=set(ids[list(selected.values())])&short-primary
                assert chosen<=legal<=shown
                t.update(unseen=len((seen_all&short)-primary-shown),visible_short=len(shown&seen_all),
                         legal_short=len(legal),legal_unselected=len(legal-chosen),selected_short=len(chosen),
                         shown_no_legal=len((shown&seen_all)-legal),
                         same_anchor=sum(ids[parents[i][2]]==ids[x]!=0 for i,x in selected.items()),
                         second_frames=sum(bool(ids[p]) and bool((set(ids[l:r])&short)-primary) for l,r,p in parents))
                for name,opts in [('frame',frames),('grid',grids),('point',points),('joint',joint),('display_limit',optimistic)]:
                    best=optimum(ids,lens,parents,ref,opts)
                    t[name+'_infeasible']+=int(best is None)
                    if best is not None:
                        t[name+'_upper']+=best
                    # Separate envelope allowing HEIGHT / true_000 as a fallback
                    # on each original parent. No unobserved vote is imputed.
                    spare={i:set(v) for i,v in opts.items()}
                    for i,x in ref.items():
                        spare.setdefault(i,set()).add(x)
                    relaxed=optimum(ids,lens,parents,ref,spare)
                    assert relaxed is not None
                    t[name+'_fallback']+=relaxed
                assert t['joint_fallback']<=t['display_limit_fallback']
    assert observed==prior and sum(prior.values())==350
    print('multiset match',len(prior),sum(prior.values()))
    for sm in ('Bi','CAP240'):
        v=tables['H',sm,'ADD1']
        assert [v[a] for a in 'single_repair single_second micro_only high_hit high_p0 all35_long_cert'.split()]==[32,3,20,4,11,4]
        assert tables['H',sm,'ADD1_L61']['gain_single']==4
        print(sm,tables['H',sm,'ADD1_supply'],tables['DEV1',sm,'true_supply'])
    v=tables['H','Bi','veto']
    assert (v['events_lost'],v['new_negative'],v['new_overlap'],v['new_wrong'])==(7,28,28,0)
    rows=[dict(stage=g,panel=p,arm=a,**v) for (g,p,a),v in sorted(tables.items())]
    with (op.PUB/'history.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for t in rows for k in t)),restval='NA')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    run()
