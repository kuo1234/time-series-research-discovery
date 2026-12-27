"""Normal-root resampling and leave-one-nuisance-out, locked primary rule only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seal import fixture, PANELS, data, workload, read, MAIN
from allocate import propose
from evaluate import ev, labels, np, save, csv, OUT


def cuts(z):
    v = propose(z,"split")[0].reshape(4,2048)
    rng = np.random.default_rng(120056)
    hi,lo = [],[]
    # Strict maximum and 2039th order statistic out of 2048.
    for x in v:
        sim = rng.choice(x,(2000,2048))
        hi.append(sim.max(1))
        lo.append(np.partition(sim,-10,axis=1)[:,-10])
    a,b = v.max(1),np.partition(v,-10,axis=1)[:,-10]
    orig = np.column_stack((a,b))
    rest = np.array([np.delete(orig,i,axis=0).max(0) for i in range(4)])
    return np.vstack((orig.max(0)[None,:],rest,np.column_stack((np.max(hi,axis=0),np.max(lo,axis=0)))))


def main(work):
    ev.truth = labels
    pin,fit = fixture(work)
    ref = cuts(read(work,"null",pin)[1])
    assert ref[0].tolist()==[fit["split"]["worst"][k] for k in ("high","low")]
    with (OUT/"totals.csv").open() as f:
        totals = {(x["scene"],int(x["rate"])):x for x in csv.DictReader(f) if x["policy"]==MAIN}
    rows = []
    for name in PANELS:
        h,z = data(work,name,pin)
        score,loc,_,_ = propose(z,"split")
        _,stats,_ = ev.open_panel(name,h,z)
        values = ev.read(stats,loc)
        for rate in (0,1,16,64,128):
            ids = workload(h,rate)[0].reshape(-1,128)
            cap = h[ids,5].sum(1)//20
            order = np.take_along_axis(ids,np.argsort(-score[ids],kind="stable",axis=1),axis=1)
            vote4 = score[order[:,3]]
            threshold = np.where(vote4[None,:]>ref[:,0,None],ref[:,1,None],ref[:,0,None])
            mask = np.arange(128)[None,:]<cap[:,None]
            paid = order[mask]
            selected = score[paid][None,:]>threshold[:,np.nonzero(mask)[0]]
            for k in ("long","normal","repeat"):
                counts = (selected*values[k][paid]).sum(1)
                assert counts[0]==int(totals[name,rate][k])
                low,med,high = np.quantile(counts[5:],[.025,.5,.975])
                rows.append(dict(scene=name,rate=rate,metric=k,observed=counts[0],
                                 omit_base=counts[1],omit_gain=counts[2],omit_wide=counts[3],
                                 omit_random=counts[4],q025=round(low,2),q50=med,q975=round(high,2)))
    save("normal_sensitivity",rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
