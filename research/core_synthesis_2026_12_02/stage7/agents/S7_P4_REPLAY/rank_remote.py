"""Append to remote.py on SSH stdin with argv[1]='rank'."""
import hashlib
from scipy.stats import rankdata

gpu = core/"S7_P4_MSAD_20261214/gpu"
experts = ("B0","R1a","R1b-x30","R1b-k3","R2","B0__T7_k3")
receipt = json.loads((gpu/"results.json").read_bytes())["selections"]["MSAD"]
rows = json.loads((gpu/"rows.json").read_bytes())
paths = dict(inputs())
fixed = {r["id"]:dict(group=r["group_id"],fold=r["fold"],T=r["T"],
                      expert=experts[receipt[r["id"]]["vote"]]) for r in rows}
assert len(rows)==len(fixed)==586 and fixed.keys()==receipt.keys()
assert sum(v["expert"]=="B0" for v in fixed.values())==91
with np.load(gpu/"MSAD-Vote.npz") as vote:
    assert sorted(vote.files)==sorted(fixed)
print(json.dumps(fixed,sort_keys=True),flush=True)


def ranks(x):
    return (rankdata(x,method="average")-.5)/len(x)


def run(sid):
    row = fixed[sid]
    folder = paths[sid].parent
    meta = json.loads((folder/"meta.json").read_bytes())
    assert meta["id"]==sid and meta["status"]=="complete"
    def load(name):
        info = meta["point_scores"][name]
        x = np.load(folder/info["file"],allow_pickle=False)
        assert x.dtype==np.float32 and x.shape==(row["T"],)
        assert hashlib.sha256(x.tobytes()).hexdigest()==info["point_score_sha256"]
        return x.astype(float)
    A,C = load("B0"),load(row["expert"])
    with np.load(gpu/"MSAD-Vote.npz") as f:
        D = f[sid]
    assert np.array_equal(ranks(C),D),sid
    out = {}
    for cell,x in zip("ABCD",(A,ranks(A),C,D)):
        tail = select(cell,sid,x)
        grid = select(cell,sid,x,regular=True,previous=tail)
        out[cell] = dict(tail=tail,grid=grid)
    return out


with Pool(4) as workers:
    for row in workers.imap(run,sorted(fixed)):
        print(json.dumps(row,separators=(",",":")),flush=True)
