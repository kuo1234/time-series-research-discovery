"""Label-aided bounds only after opening. Construct witnesses, one window per file."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import generate as gen
import events as ev
import policy as pol
from vision import np,OUT


def ceiling(h,z,base,stats,batch,width):
    # Hold every precise BANK addition, along with the immutable legacy set.
    use=stats["long"][:,:width]|stats["short"][:,:width]
    normal=stats["normal"][:,:width]
    assert not stats["spill"][:,:width].any()
    hit=use.any(1)
    required=base&use[:,0]
    ok_fp=normal.any(1)&~hit
    dup=stats["repeat"][:,:width].any(1)&~hit
    n_use=0
    n_repeat=0
    max_long=0
    same=0
    unavoidable=0
    for ids in batch:
        k=int(base[ids].sum())
        limit=int((base[ids]&normal[ids,0]).sum())
        good=ids[hit[ids]]
        possible=min(k,len(good))
        # Mandatory precise short identities must not be traded for long ones.
        eligible_l=stats["long"][:,:width][ids].any(1) & ~(required[ids]&stats["short"][ids,0])
        s=int((required[ids]&stats["short"][ids,0]).sum())
        max_long+=min(k-s,int(eligible_l.sum()))
        free=k-possible
        pay_fp=min(free,limit,int(ok_fp[ids].sum()))
        # Witness. Use pure normal before dual-capable rows, then cover the remainder
        # with distinct duplicate-capable files. In a saturated batch use all hit files.
        forced=ids[required[ids]]
        optional=ids[hit[ids]&~required[ids]]
        picked=np.r_[forced,optional[:possible-len(forced)]]
        fp=ids[ok_fp[ids]]
        fp=fp[np.argsort(dup[fp],kind="stable")[:pay_fp]]
        rep=np.setdiff1d(ids[dup[ids]],fp)[:free-pay_fp]
        assert len(np.unique(np.r_[picked,fp,rep]))==k
        assert len(rep)==free-pay_fp and pay_fp<=limit
        n_use+=possible
        n_repeat+=len(rep)
        same+=int((base[ids]&hit[ids]).sum())
        unavoidable+=free
    return dict(width=width,budget=int(base.sum()),required=int(required.sum()),local_ceiling=same,
                cross_ceiling=n_use,protected_long_ceiling=max_long,min_nonhit=unavoidable,
                min_repeat_at_bank_fp=n_repeat)


def main(work):
    rows=[]
    for p in ("prior","fresh","gain","wide","echo","reverse","twins","twinsgain"):
        h,z=gen.panel_data(work,p)
        old,stats,_=ev.open_panel(p,h,z)
        a,_=pol.probe(h[:,3],z)
        batch=pol.batches(len(z))
        for w in (1,5,6):
            rows.append(dict(panel=p,**ceiling(h,z,a,stats,batch,w)))
    ev.save("bounds",rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
