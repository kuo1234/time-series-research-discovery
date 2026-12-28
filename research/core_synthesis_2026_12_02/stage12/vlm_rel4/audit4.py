"""Independent interval DP for protected singletons and replay of every witness."""
from collections import Counter,defaultdict
from itertools import product
from open4 import W,s,read,setup,load,q,KINDS,order,np
from capacity4 import LEVELS,GOALS

BOUNDS='8c81941f12f4e72c72b76542fb7dc35718015057050369a59db4f5fe9a8be129'
OPTIONS='9d18f60995f981ad55b19439c01d56eb64b9969ea6a464e178e250f5a155908b'


def dp(c,level):
    # At a boundary we only need to remember whether the current event and
    # its current window fragment were marked. Once closed, neither can recur.
    required=c.hit(c.o)
    edges=c.edges(c.o) if level!='P0' else set()
    fixed=level not in ('P0','P1')
    cap={'P3a':1,'P3':2}.get(level)
    if c.visible_single<=set(c.o):
        return len(c.visible_single)
    states={(0,0,0,False,False):0}
    for i,p in enumerate(c.pos):
        a,e=c.win[p],c.at[p]
        after=c.pos[i+1] if i+1<len(c.pos) else p+99
        end_window=c.win.get(after)!=a
        end_event=c.at.get(after)!=e
        last=i==len(c.pos)-1
        lim=c.quota[a] if fixed else 25
        nxt={}
        for (gap,n,ed,hit,link),score in states.items():
            for on in (0,1):
                if on and (gap or n==lim):
                    continue
                edits=ed+int(on and p not in c.o) if cap else 0
                if cap and edits>cap:
                    continue
                if (last or fixed and end_window) and n+on!=lim:
                    continue
                if end_event and e in required and not (hit or on):
                    continue
                if (end_event or end_window) and (a,e) in edges and not (link or on):
                    continue
                key=(max(0,(3 if on else gap)-(after-p)),0 if fixed and end_window else n+on,
                     0 if end_window else edits,not end_event and bool(hit or on),
                     not (end_window or end_event) and bool(link or on))
                nxt[key]=max(nxt.get(key,-1),score+int(on and p in c.visible_single))
        states=nxt
    return max(states.values())


def check(c,truth,bounds,options):
    # Derive event numbers by searching run ends, independent of the ID vector.
    pos=np.array(c.pos)
    ix=truth.hi.searchsorted(pos,side='right')+1
    idx=dict(zip(c.pos,map(int,ix*truth.y[pos])))
    assert idx==c.at
    bins={int(t+1):('single' if n==1 else 'long' if n>60 else 'short2')
          for t,n in enumerate(truth.length)}
    def replay(ps):
        assert len(ps)==25 and min(np.diff(ps))>=3
        hit={idx[i] for i in ps}-{0}
        edges={(a,idx[i]) for a in c.starts for i in ps if a<=i<a+61 and bins.get(idx[i])=='long'}
        counts=Counter(bins[e] for e in hit-c.ignored)
        counts['normal']=sum(idx[i]==0 for i in ps)
        counts['waste']=25-len(hit-c.ignored)
        counts['repeat']=counts['waste']-counts['normal']
        return hit,edges,counts
    o,eo,base=replay(c.o)
    v,ev,vit=replay(c.vit)
    data=options['data']
    result={}
    for level in LEVELS:
        entry=bounds['values'][level]
        row=dict(feasible=1,infeasible=0,timeout=0,joint=0,base_O=base['single'])
        for name,ps in entry['witness'].items():
            proof=entry['proof'][name]
            if ps is None:
                assert name=='joint' and proof in ('excluded by marginal bound','infeasible')
                continue
            c.valid(ps,level)
            hit,edges,counts=replay(ps)
            assert o<=hit and (level=='P0' or eo<=edges)
            if isinstance(proof,dict):
                expected={'normal':25-counts['waste']-26*counts['normal'],
                          'repeat':25-counts['repeat'],'waste':25-counts['waste'],
                          'joint':counts['single']}.get(name,counts[name])
                assert expected==proof['bound']==proof['objective']
            if name=='joint':
                assert counts['normal']<base['normal'] and counts['single']>base['single']
                assert counts['repeat']<=base['repeat']
                row['joint']=1
            else:
                row[name]=counts[name]
            if name=='normal':
                row['normal_solution_repeat']=counts['repeat']
                long=lambda ps:sum(bins.get(idx[i])=='long' for i in ps)-len({idx[i] for i in ps if bins.get(idx[i])=='long'})
                row['normal_solution_long_repeat']=long(ps)
                row['normal_solution_long_excess']=max(0,long(ps)-long(c.o))
            if name=='single':
                row['edge_loss']=len(eo-edges)
        assert row['single']==dp(c,level)
        row['gain_O']=row['single']-row['base_O']
        row['opp_O']=int(row['gain_O']>0)
        result[level]=row
    assert result['P0']['single']==bounds['regression']['flexible']
    legal={}
    for combo in product(*(r['choices'] for r in c.v['rows'])):
        ps=sum(map(tuple,combo),())
        if min(b-a for a,b in zip(ps,ps[1:]))>=3:
            legal[ps]=replay(ps)
    assert len(legal)==data['slate']['slate']['valid']
    for tag,row in data['bounds'].items():
        stage,guard=tag.split('_')
        keep=(o if 'O' in guard else set())|(v if 'V' in guard else set())
        links=(eo if 'O' in guard else set())|(ev if 'V' in guard else set())
        pool={ps:t for ps,t in legal.items() if (stage=='P4' or ps==c.o) and keep<=t[0] and links<=t[1]}
        assert len(pool)==row['valid'] and bool(pool)==row['feasible']
        row.update(opp_O=0,edge_loss=0,restore_O=0,extra_union=0,extra_union_files=0,union_base=0)
        if pool:
            for goal in GOALS:
                fn=max if goal in KINDS else min
                ps=tuple(options['witnesses'][tag][goal])
                assert fn(t[2][goal] for t in pool.values())==row[goal]==pool[ps][2][goal]
                if goal=='single':
                    row['edge_loss']=len(eo-pool[ps][1])
            for key,hit,edges,ref in [('joint',o,eo,base),('joint_V',v,ev,vit)]:
                assert row[key]==any(hit<=h and edges<=ed and t['single']>ref['single']
                       and t['normal']<ref['normal'] and t['repeat']<=ref['repeat'] for h,ed,t in pool.values())
            row['opp_O']=int(row['gain_O']>0)
            if guard=='OV':
                row['restore_O']=len((o-v)&c.groups[0]-c.ignored)
                row['union_base']=vit['single']+row['restore_O']
                row['extra_union']=row['single']-row['union_base']
                row['extra_union_files']=int(row['extra_union']>0)
                assert row['extra_union']>=0
        result[tag]=row
    for key in ('single','short2','long','normal','repeat','waste'):
        z=[result[l][key] for l in ('P0','P1','P2','P3','P4_O','P5_O')]
        assert z==sorted(z,reverse=key in KINDS)
    for arm in ('O','V','L','joint','first','last'):
        ps=tuple(c.actions[arm]['points'])
        hit,edges,counts=legal[ps]
        for name,ref,links in [('O',o,eo),('V',v,ev)]:
            t=data['paid'][arm+'-'+name]
            assert all(counts[g]==t[g] for g in GOALS)
            assert len(links-edges)==t['edge_loss'] and len(ref-hit)==t['lost_paid']
    return result


def main():
    src,items=setup()
    bound=read(W/'bounds.json',BOUNDS)
    options=read(W/'options.json',OPTIONS)
    assert bound.keys()==items.keys()==options.keys()
    summary={}
    totals=Counter()
    for k,d in sorted(items.items()):
        c,truth=load(src,k,d)
        a=read(W/'bounds'/(k+'.json'),bound[k])
        b=read(W/'options'/(k+'.json'),options[k])
        assert a['truth']==b['truth']==d['truth'] and a['slate']==b['slate']==d['slate']
        summary[k]=check(c,truth,a,b)
        if d['scope']!='tune':
            totals.update(a['regression'])
    assert totals==dict(original=671,flexible=810,one=39,same=39,inside=24)
    print('audit',s.save(W/'audit.json',summary),dict(totals))


if __name__=='__main__':
    main()
