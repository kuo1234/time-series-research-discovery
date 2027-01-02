"""Read-only checks on sealed host and helper samples, no CUDA or labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cache19 as c
from tests19 import rejects


def run():
    cfg=c.config(c.S0)
    plan=c.read(c.H/"peer_plan.json",c.PLAN)
    keys=cfg["smoke"]+plan["keys"][-6:]
    pins={k:c.sha(c.H/"receipts"/(k+".json")) for k in keys}
    idx=c.make_index(cfg,pins)
    recipe=c.recipe(cfg)
    assert len(idx["signals"])<len(keys)
    rejects(c.validate_index,idx)
    for k in keys:
        d=cfg["inputs"][k]
        with c.np.load(c.H/"input"/(k+".npz"),allow_pickle=False) as f:
            x=f["x"]
        layers=c.lookup(idx,recipe,x)
        assert all(set(layers[l])=={w for w,_ in c.axes(len(x))} for l in c.LAYERS)
        rejects(c.lookup,idx,dict(recipe,batch=7),x)
        rejects(c.lookup,idx,dict(recipe,weights="0"*64),x)
        rejects(c.lookup,idx,recipe,x.astype("f"))
        assert c.lookup(idx,recipe,x[:-1]) is None
        row=idx["signals"][d["x"]][0]
        saved=row["receipt"]
        row["receipt"]="0"*64
        rejects(c.lookup,idx,recipe,x)
        row["receipt"]=saved
    for device in ("host","peer"):
        costs=c.by_scale([c.read(c.H/"receipts"/(k+".json"),h) for k,h in pins.items()],device)
        assert sum(v["reused"] for v in costs.values())==(0 if device=="host" else 1)
        assert all(v["fresh"]+v["reused"]==v["files"] for v in costs.values())
        assert all(v["computed"]+v["saved"]==v["images"] for v in costs.values())
    print("PASS both devices, hard-linked reuse, changed input, batch, weights, dtype, receipt")


if __name__=="__main__":
    assert __debug__
    run()
