"""Per-file contrasts of a complete 2x2x2. Each file is a block, not eight samples."""
from itertools import product
from legacy import require


def decompose(y):
    masks = ["".join(v) for v in product("01",repeat=3)]
    require(set(masks)==set(y),"missing cell")
    # Subset expansion with B,G,P as bits 4,2,1.
    beta = {}
    for mask in range(8):
        beta[mask] = y[f"{mask:03b}"]-sum(v for sub,v in beta.items() if sub & mask == sub)
    names = ["base","P","G","GP","B","BP","BG","BGP"]
    row = {name:beta[i] for i,name in enumerate(names)}
    for i in (1,2,4):
        steps = [y[f"{m+i:03b}"]-y[f"{m:03b}"] for m in range(8) if not m&i]
        row["mean_"+names[i]] = sum(steps)/4
        row["simple_"+names[i]] = steps
    row["total"] = y["111"]-y["000"]
    require(row["total"]==sum(beta.values())-beta[0],"contrast")
    return row


def per_file(scores):
    fields = ("single","two60","short","long","normal","repeat","repair","second","lost_edges")
    table = {}
    for arm in ("true","plain","sham"):
        values = {k[len(arm)+1:]:dict(v["counts"],lost_edges=len(v["lost_edges"]),
                  short=v["counts"]["single"]+v["counts"]["two60"])
                  for k,v in scores.items() if k.startswith(arm+"_") and
                  len(k)==len(arm)+4 and set(k[-3:]) <= {"0","1"}}
        if len(values)==8:
            table[arm] = {f:decompose({k:v[f] for k,v in values.items()}) for f in fields}
        else:
            require(not values or arm=="true" and set(values)=={"000","001"},"incomplete factorial")
    return table
