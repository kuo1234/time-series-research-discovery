"""Unlock sealed decisions, compare identities, and inventory donor and recipient costs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import commitments as cm
import events as ev
from decide import pol
from vision import np, B, POS, OUT, prev, pack, digest, rules, ten
from generate import world


def intervals(panel,h,old,t,b,batch):
    m={}
    for name in ("long","short","single","normal","normal5","silent","sent","repeat","clean_active"):
        m[name]=t[name]-b[name]
    n=len(h)//64
    by_root=np.column_stack(list(m.values())).reshape(n,64,-1).sum(1)
    rng=np.random.default_rng(110015)
    totals=rng.multinomial(n,np.full(n,1/n),size=10000).astype(float) @ by_root
    blocks=batch.reshape(-1,64,128)[:,0,:]//64
    assert len(np.unique(blocks))==n
    out=[]
    for j,k in enumerate(m):
        unit=by_root[:,j]
        family=unit.reshape(-1,8).sum(0)
        block=unit[blocks].sum(1)
        lo,hi=np.quantile(totals[:,j],[.025,.975])
        out.append(dict(panel=panel,metric=k,delta=int(unit.sum()),low=lo,high=hi,
                        min_drop_family=int(unit.sum()-family.max()),max_drop_family=int(unit.sum()-family.min()),
                        block_deltas=" ".join(map(str,block)),
                        root_up=int((unit>0).sum()),root_down=int((unit<0).sum())))
    return out


def inventory(panel,h,z,a,raw,stats,b):
    t=ev.read(stats,a)
    active=a>=0
    funded=raw>=0
    same=active&funded&(t["position"]==b["position"])
    rows=[]
    for flow,group in (("kept",same),("local",funded&active&~same),
                       ("released",funded&~active),("received",~funded&active),("silent",~funded&~active)):
        q=ev.compare({k:v[group] for k,v in t.items()},{k:v[group] for k,v in b.items()})
        r=ev.counts({k:v[group] for k,v in b.items()})
        rows.append(dict(panel=panel,flow=flow,files=int(group.sum()),**q,
                         **{"before_"+k:v for k,v in r.items()}))
    return rows


def cases(panel,h,z,a,raw,t,b):
    for tag,where in (("old_duplicate_skipped",(b["repeat"]>0)&(a<0)),
                      ("new_file",(raw<0)&(t["long"]>0)),
                      ("local",(raw>=0)&(b["repeat"]>0)&(t["long"]>0)),
                      ("false_alarm",(t["normal"]>0)&(b["normal"]==0)),
                      ("lost_extra",(b["long"]>0)&((a<0)|(t["event"]!=b["event"])))):
        ix=np.flatnonzero(where)
        if ix.size:
            i=ix[0]
            root,v,n,_,_,count,*pts=h[i].tolist()
            yield dict(panel=panel,example=tag,root=root,version=v,length=n,old=str(pts[:count]),
                       truth=str(ev.truth(panel,root,v)[1]),bank=b["position"][i],
                       chosen=t["position"][i],region=int(z[i,0,9]),strength=z[i,0,B])


def verify_retention(h,z,ix,info):
    # Direct identity and window reconstruction independent of the summary columns.
    l,u,_,_=info
    old,kept=[],[]
    totals=np.zeros((2,3),int)
    for i,(r,v,n,noise,k,num,*pts) in enumerate(h.tolist()):
        fixed=pts[:num]
        prefix=[[p,rules.seed(p)-2,rules.seed(p)+3] for p in fixed]
        baseline=[*world.D,*fixed]
        sent=prefix.copy()
        possible=z[i,:,POS].astype(int)
        for p in possible[possible>=0]:
            assert rules.legal(baseline,p) and p%60 in range(2,58)
            assert p>=30 and p+30<n and all(p+30<a or p-30>=b for a,b in world.BOX)
            assert all(abs(p-old_pos)>=61 for old_pos in fixed[:k])
        if ix[i]>=0:
            c=int(possible[ix[i]])
            sent.append([c,c-2,c+3])
        old.append([r,v,world.D,prefix])
        kept.append([r,v,world.D,sent[:len(prefix)]])
        after=[*world.D,*[x[0] for x in sent]]
        assert after[:len(baseline)]==baseline
        for a,b in zip(l[i],u[i]):
            if a==b:
                continue
            prev_hit=any(a<=p<b for p in baseline)
            now=any(a<=p<b for p in after)
            assert not prev_hit or now
            for j,hit in enumerate((prev_hit,now)):
                if hit:
                    totals[j,int(b-a<=60)]+=1
                    totals[j,2]+=int(b-a==1)
    assert old==kept
    return dict(before=digest(pack(old)),after=digest(pack(kept)),old_l=totals[0,0],old_s=totals[0,1],
                old_i=totals[0,2],after_l=totals[1,0],after_s=totals[1,1],after_i=totals[1,2],
                old_points_lost=0,legacy_hits_lost=0)


def segment(panel,h,info,t,b):
    l,u,seen,remain=info
    masks={"family":np.array(world.FAMILIES)[h[:,0]%8],"length":h[:,2]}
    if panel.startswith("twins"):
        masks["gap"]=np.array([gen_gap(int(r),int(v)) for r,v in h[:,:2]])
    else:
        masks["duration"]=np.array(["absent" if v%4<2 else str(world.LENGTHS[v//4])+("pt" if v<12 else "pct")
                                   for v in h[:,1]])
    for field,labels in masks.items():
        for value in np.unique(labels):
            mask=labels==value
            a={k:v[mask] for k,v in t.items()}
            o={k:v[mask] for k,v in b.items()}
            yield dict(panel=panel,axis=field,label=value,files=int(mask.sum()),
                       miss_l=int((remain[mask]&((u-l)[mask]>60)).sum()),
                       **ev.compare(a,o),**{"bank_"+k:v for k,v in ev.counts(o).items()})


def gen_gap(r,v):
    _,a,b,_=ev.gen.pair_layout(r,v//4)
    return b[0]-a[1]


def score(work,panel):
    h,z,schedule,cap,actions,other=cm.load(work,panel)
    old,stats,info=ev.open_panel(panel,h,z)
    key=prev.load((OUT/"choice.json").read_bytes())["chosen"]
    ix=actions["chosen"]
    assert np.array_equal(ix,actions[key])
    raw=actions["BANK"]
    t=ev.read(stats,ix)
    b=ev.read(stats,raw)
    assert (pol.quota(ix>=0,schedule)<=cap).all()
    assert int(cap.sum())==b["sent"].sum()
    checked=verify_retention(h,z,ix,info)
    for k in ("old_l","old_s","old_i"):
        assert checked[k]==old[k]
    assert checked["after_l"]==old["old_l"]+t["long"].sum()
    assert checked["after_s"]==old["old_s"]+t["short"].sum()+t["spill"].sum()
    pools={}
    for k in ("long","short","single"):
        for name,w in (("head",1),("longpool",5),("fullpool",6)):
            pools[name+"_"+k]=int(stats[k][:,:w].any(1).sum())
    pools["other_long_if_repeat"]=int(((b["repeat"]>0)&stats["long"][:,:5].any(1)).sum())
    pools["other_short_if_repeat"]=int(((b["repeat"]>0)&stats["short"].any(1)).sum())
    prefix=panel+"_"
    ev.save(prefix+"locks",[dict(panel=panel,**old,**pools,**checked)])
    ev.save(prefix+"flow",inventory(panel,h,z,ix,raw,stats,b))
    ev.save(prefix+"intervals",intervals(panel,h,old,t,b,schedule))
    ev.save(prefix+"cases",list(cases(panel,h,z,ix,raw,t,b)))
    ev.save(prefix+"strata",list(segment(panel,h,info,t,b)))
    for name,group in (("results",actions),("exchange",other)):
        rows=[]
        for tag,ind in group.items():
            x=ev.read(stats,ind)
            result=ev.compare(x,b)
            if name=="exchange" and tag.startswith("budget."):
                comp=other[tag.rsplit(".",1)[0]+".BANK"]
                result=ev.compare(x,ev.read(stats,comp))
            rows.append(dict(panel=panel,method=tag,**result))
        ev.save(prefix+name,rows)
    print(panel,"legacy",old,"BANK",ev.counts(b),"chosen",ev.compare(t,b),flush=True)


if __name__=="__main__":
    for panel in sys.argv[2:]:
        score(Path(sys.argv[1]),panel)
