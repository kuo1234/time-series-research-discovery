"""Exploration after reserve scoring. Recombine only sealed arrays, no new hyperparameters."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reserve12 import (readback, calibrations, build, identity, workload, np, OUT, prev, digest,
                       pack, atomic, PICK, AUX)
from evaluate import ev, labels, save

NEGATIVES = ("base","random","double","long_noise","dent")
RATES = (1,8,16,32,64,96)


def run(work,score):
    ev.truth = labels
    ref = prev.load((OUT/"final_blind.json").read_bytes())
    cal = calibrations()
    summary,results = {},[]
    for name in ("twins",*NEGATIVES):
        h,z,g,c,manifest = readback(work/"third",name)
        assert manifest["parts"]==ref["panels"][name]["parts"]
        ids = workload(h,128 if name in ("twins","dent") else 0)[0]
        x = [v[ids] for v in (h,z,g,c)]
        if name=="twins":
            twin = x
            continue
        rng = np.random.default_rng(120069)
        flip = rng.permuted(np.tile(np.arange(128),(16,1)),axis=1).ravel()
        for rate in RATES:
            sel = flip<rate
            h0,z0,g0,c0 = [np.where(sel.reshape((-1,)+(1,)*(a.ndim-1)),a,b) for a,b in zip(twin,x)]
            assert all(len(set(r))==128 for r in h0[:,0].reshape(-1,128))
            cap,out = build(z0,h0[:,5],g0,c0,cal)
            key = f"{name}.{rate}"
            summary[key] = digest(pack([sel.tolist(),identity(h0,z0,out,cap)]))
            if not score:
                continue
            assert summary[key]==prev.load((OUT/"mix.json").read_bytes())[key]
            pos = ev.open_panel("twins",*twin[:2])[1]
            neg = ev.open_panel("joined" if name=="dent" else name,*x[:2])[1]
            combined = {k:np.where(sel[:,None],pos[k],neg[k]) for k in pos}
            baseline = ev.read(combined,out["old.off"])
            for k in out:
                current = ev.read(combined,out[k])
                records = ev.compare(current,baseline)
                results.append(dict(background=name,twins=rate,policy=k,cap=int(cap.sum()),**records,
                        twins_l=int(current["long"][sel].sum()),other_repeat=int(current["repeat"][~sel].sum()),
                        other_fp=int(current["normal"][~sel].sum())))
    if not score:
        atomic(OUT/"mix.json",pack(summary))
    else:
        save("mix",results)


if __name__=="__main__":
    run(Path(sys.argv[1]),False)
    run(Path(sys.argv[1]),True)
