"""All fixed-cardinality options, reduced-payment controls and event accounting."""
from collections import Counter
from itertools import product
from math import prod
from open4 import W,s,read,setup,load,q,KINDS
from capacity4 import GOALS


def mean(rows):
    n=len(rows)
    assert n
    return {key:sum(r[key] for r in rows)/n for key in rows[0]}


def analysis(c):
    by_id={}
    for i,group in enumerate(c.dense):
        for e in group:
            by_id[e]=i
    pairs=[{e:[] for e in c.available|c.d0} for _ in c.pairs]
    for index,groups in zip(pairs,c.pairs):
        for a,b in groups:
            if a in index and b in index:
                index[a].append(b)
                index[b].append(a)
    cache={}
    def groups(hit):
        key=frozenset(hit)
        if key not in cache:
            dense={by_id[e] for e in hit if e in by_id}
            complete={i for i in dense if c.dense[i]<=hit}
            both=[{(a,b) for a in hit for b in index[a] if a<b and b in hit} for index in pairs]
            cache[key]=(dense,complete,both)
        return cache[key]
    def record(ps):
        out=c.metrics(ps)
        hit={c.at[p] for p in ps}-{0}
        full=hit|c.d0
        edges=c.edges(ps)
        dense,complete,both=groups(full)
        missing=c.visible_single-set(ps)
        near1=sum(p-1 in ps or p+1 in ps for p in missing)
        near2=sum(all(p+i not in ps for i in (-1,1)) and (p-2 in ps or p+2 in ps) for p in missing)
        out.update(all_paid=len(hit),with_d0=len(full),edges=len(edges),any_exact=int(bool(out['new'])),
                   any_single=int(bool(out['single'])),visible=len(c.visible_single),miss1=near1,miss2=near2,
                   all_singles=int(bool(c.visible_single) and not missing),
                   all_exact=int(bool(c.target) and c.target<=hit),
                   dense_total=len(c.dense),dense_any=len(dense),dense_full=len(complete),
                   long_repeat=sum(c.at[p] in c.groups[2] for p in ps)-len(hit&c.groups[2]))
        for i,ids in enumerate(both):
            out[f'pair{i}']=len(c.pairs[i])
            out[f'both{i}']=len(ids)
        for key,g in zip(KINDS,c.groups):
            out['all_'+key]=len(hit&g)
            out['union_'+key]=len(full&g)
        return dict(ps=ps,hit=hit,edges=edges,complete=complete,both=both,t=out)

    o,v=map(record,(c.o,c.vit))
    def delta(r,ref):
        t=dict(r['t'])
        t.update(changed=int(r['ps']!=ref['ps']),edits=len(set(r['ps'])-set(ref['ps'])),
                 edge_loss=len(ref['edges']-r['edges']),edge_gain=len(r['edges']-ref['edges']),
                 dense_loss=len(ref['complete']-r['complete']),dense_gain=len(r['complete']-ref['complete']))
        for i,(a,b) in enumerate(zip(r['both'],ref['both'])):
            t[f'lost_pair{i}']=len(b-a)
            t[f'gain_pair{i}']=len(a-b)
        for name,diff in [('gain',r['hit']-ref['hit']),('loss',ref['hit']-r['hit'])]:
            for key,g in zip(KINDS,c.groups):
                t[name+'_'+key]=len(diff&g-c.ignored)
                t[name+'_all_'+key]=len(diff&g)
                t[name+'_union_'+key]=len(diff&g-c.d0)
        before=ref['t']
        for key in KINDS:
            assert t[key]-before[key]==t['gain_'+key]-t['loss_'+key]
        t['saved']=before['k']-t['k']
        t['reduced_normal']=before['normal']-t['normal']
        t['lost_paid']=len(ref['hit']-r['hit'])
        t['guard_loss']=int(bool(t['edge_loss'] or t['dense_loss'] or t['lost_paid']))
        t['single_win']=int(t['single']>before['single'])
        t['single_loss']=int(t['single']<before['single'])
        return t
    def protects(r,ref):
        return ref['hit']<=r['hit'] and ref['edges']<=r['edges']
    def summary(choices):
        data={}
        for who,ref in [('O',o),('V',v)]:
            for arm,rows in choices.items():
                data[arm+'-'+who]=mean([delta(r,ref) for r in rows])
        return data
    arms={}
    spans={}
    for prefix,table in [('',c.v['rows']),('lock_',c.v['locked'])]:
        valid=dict(q.feasible(table))
        combos=prod(len(row['choices']) for row in table)
        for ids,ps in valid.items():
            assert q.combine(table,ids)==ps
        spans[prefix+'slate']=dict(windows=5,zero=sum(not row['choices'][0] for row in table),
              two=sum(len(row['choices'])==2 for row in table),three=sum(len(row['choices'])==3 for row in table),
              none=sum(len(row['choices'])==1 for row in table),combinations=combos,valid=len(valid),
              collisions=combos-len(valid),no_option=int(len(valid)==1))
        # A feasible vote tuple has distance zero to itself, the unique projection.
        arms[prefix+'uniform']=[record(ps) for ps in valid.values()]
        for name,d in c.actions.items():
            if name in ('W0_M1','skip') or name.startswith('lock_')!=bool(prefix):
                continue
            ids,points=q.project(table,d['votes'])
            assert list(ids)==d['ids'] and list(points)==d['points'] and valid[ids]==points
            spans[prefix+'slate'][name+'_fallback']=int(list(ids)!=d['votes'])
            arms[name]=[record(points)]
    hist=record(tuple(c.actions['W0_M1']))
    assert q.valid(hist['ps'])
    paid=summary(arms)
    legacy=summary({'W0_M1':[hist]})
    costs=Counter()
    skipped=[]
    for a in c.v['ctx']['starts']:
        hit=c.hit(range(a,a+61))
        key='empty' if not hit else 'fresh' if hit-c.ignored else 'covered'
        costs[key]+=1
        costs[key+'_marks']+=c.quota[a]
        costs[key+'_normal']+=sum(c.at[p]==0 and c.win[p]==a for p in c.o)
        skipped.append(record(tuple(p for p in c.o if c.win[p]!=a)))
    assert sum(costs[key+'_marks'] for key in ('empty','fresh','covered'))==25
    for key in ('empty','fresh','covered'):
        costs[key]+=0
    reduce={a:[skipped[i]] for a,i in c.actions['skip'].items()}
    assert len({r[0]['t']['k'] for r in reduce.values()})==1
    reduce['oracle']=[min([o]+[r for r in skipped if protects(r,o)],key=lambda r:r['t']['k'])]
    reduced=summary(reduce)
    # The only pre-authorized action in an unqueued window is O.
    bounds={}
    witnesses={}
    for level,options in [('P4',arms['uniform']),('P5',[o])]:
        for guard in ('O','V','OV'):
            tag=level+'_'+guard
            valid=[r for r in options if ('O' not in guard or protects(r,o)) and ('V' not in guard or protects(r,v))]
            rec=dict(feasible=int(bool(valid)),infeasible=int(not valid),timeout=0,valid=len(valid))
            rec.update({k:0 for k in (*GOALS,'joint','joint_V','base_O','base_V','gain_O','gain_V',
                        'normal_solution_repeat','normal_solution_long_repeat','normal_solution_long_excess',
                        'opp_V','remove_normal','remove_duplicate','recover_short','lose_O_single',
                        'new_dense','long_multipeak','max_all_exact','max_any','near1','near2')})
            bounds[tag]=rec
            if not valid:
                witnesses[tag]={}
                continue
            def best(name):
                sign=-1 if name in KINDS else 1
                return min(valid,key=lambda r:(sign*r['t'][name],-r['t']['new'],r['t']['normal'],r['ps']))
            opt={key:best(key) for key in GOALS}
            for key,r in opt.items():
                rec[key]=r['t'][key]
            normal=opt['normal']['t']
            rec.update(normal_solution_repeat=normal['repeat'],normal_solution_long_repeat=normal['long_repeat'],
                       normal_solution_long_excess=max(0,normal['long_repeat']-o['t']['long_repeat']))
            for name,ref in [('O',o),('V',v)]:
                rec['base_'+name]=ref['t']['single']
                rec['gain_'+name]=rec['single']-ref['t']['single']
                joint=[r for r in valid if protects(r,ref) and r['t']['single']>ref['t']['single']
                       and r['t']['normal']<ref['t']['normal'] and r['t']['repeat']<=ref['t']['repeat']]
                key='joint' if name=='O' else 'joint_V'
                rec[key]=int(bool(joint))
                if joint:
                    opt[key]=joint[0]
            witnesses[tag]={a:r['ps'] for a,r in opt.items()}
            wins=[r for r in valid if protects(r,v) and r['t']['single']>v['t']['single']]
            rec.update(opp_V=int(bool(wins)),max_any=max(r['t']['any_single'] for r in valid),
                       max_all_exact=max(r['t']['all_singles'] for r in valid),
                       near1=max(r['t']['miss1'] for r in valid),near2=max(r['t']['miss2'] for r in valid))
            for r in wins:
                removed=set(c.vit)-set(r['ps'])
                tests=dict(remove_normal=any(not c.at[p] for p in removed),
                      remove_duplicate=any(c.at[p] and c.at[p] in c.hit(set(c.vit)-{p})|c.ignored for p in removed),
                      recover_short=bool((r['hit']-v['hit'])&o['hit']&(c.groups[0]|c.groups[1])),
                      lose_O_single=bool((o['hit']-r['hit'])&c.groups[0]),new_dense=bool(r['complete']-v['complete']),
                      long_multipeak=any(c.at[p] in c.groups[2] and c.at[p] in c.hit(set(c.vit)-{p}) for p in removed))
                for key,val in tests.items():
                    rec[key]|=int(val)
    return dict(paid=paid,legacy=legacy,reduced=reduced,slate=spans,window=dict(costs),bounds=bounds),witnesses


def main():
    src,items=setup()
    dest=W/'options'
    dest.mkdir(exist_ok=True)
    files={}
    for k,d in sorted(items.items()):
        path=dest/(k+'.json')
        if not path.exists():
            c,t=load(src,k,d)
            data,witnesses=analysis(c)
            s.save(path,dict(truth=d['truth'],slate=d['slate'],data=data,witnesses=witnesses))
        files[k]=s.digest(path)
    print('choices',s.save(W/'options.json',files))


if __name__=='__main__':
    main()
