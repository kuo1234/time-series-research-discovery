"""CPU: python tables.py from results.json, or --points from points.npz,
or --collect to pack cache/*.npz and recompute metrics (numpy/sklearn/TSB-AD).
"""
import json
from pathlib import Path
import sys
from statistics import mean


def collect():
    import numpy as np
    from design import cases, key
    arrays = {}
    for k,i,_,samples in cases():
        for c,s in enumerate(samples):
            name = key(k,i,c)
            if name+"_x" in arrays:
                np.testing.assert_array_equal(arrays[name+"_x"],s.x)
                continue
            arrays[name+"_x"] = s.x
            arrays[name+"_y"] = s.y
            arrays[name+"_edges"] = s.boundaries
            for prefix in ("num_",""):
                with np.load(f"cache/{prefix}{name}.npz") as z:
                    for method in z.files:
                        arrays[name+"__"+method] = z[method]
    np.savez_compressed("points.npz",**arrays)


def metrics(args):
    import numpy as np
    from sklearn.metrics import average_precision_score
    from TSB_AD.evaluation.basic_metrics import generate_curve
    k,i,cfg,y,methods = args
    p = cfg["period"]
    lo,hi = p,len(y)-p
    label = y[lo:hi]
    rows = {}
    starts = np.arange(lo,hi-239,60)
    for method,(a,b) in methods.items():
        x,normal = a[lo:hi],b[lo:hi]
        assert np.isfinite(x).all() and np.isfinite(normal).all()
        threshold = float(np.sort(normal)[-1-len(normal)//100])
        row = dict(threshold=threshold, fp=int((normal>threshold).sum()),
                   fpr=float((normal>threshold).mean()),
                   off_event_fp=int((x[~label]>threshold).sum()))
        rows[method] = row
        if not label.any():
            continue
        peak = x[label].max()
        hit = np.flatnonzero(label & (x>threshold))
        pseudo = np.lib.stride_tricks.sliding_window_view(normal,int(label.sum())).max(1)
        # With one alert NMS120 never removes the maximum. Stable earliest tie.
        best = int(starts[np.argmax([a[j:j+240].mean() for j in starts])])
        row.update(peak=float(peak),hit=int(bool(len(hit))),
            auc=float(((normal<peak)+.5*(normal==peak)).mean()),
            pseudo_hit=float((pseudo>threshold).mean()),
            pseudo_auc=float(((pseudo<peak)+.5*(pseudo==peak)).mean()),
            top1=int(y[best:best+240].any()),start=best,
            lag=int(hit[0]-np.argmax(label)) if len(hit) else None,
            ap=float(average_precision_score(label,x)),
            vus=float(generate_curve(label.astype(int),x,30,thre=100)[-1]))
    for row in rows.values():
        if "hit" in row:
            row["delta"] = row["hit"]-rows["L12p_patch"]["hit"]
    return dict(kind=k,i=i,cfg=cfg,span=[lo,hi],methods=rows)


def recompute():
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor
    from design import cases,key
    tasks = []
    with np.load("points.npz") as z:
        for k,i,cfg,(a,b) in cases():
            case,ctrl = [key(k,i,c)+"__" for c in (0,1)]
            methods = {n[len(case):]:(z[n],z[ctrl+n[len(case):]])
                       for n in z.files if n.startswith(case)}
            tasks.append((k,i,cfg,a.y,methods))
    with ProcessPoolExecutor(4) as pool:
        result = list(pool.map(metrics,tasks))
    Path("results.json").write_text(json.dumps(result,allow_nan=False,indent=1))


def tables():
    data = json.loads(Path("results.json").read_text())
    groups = {}
    for row in data:
        name = "stress" if row["i"]>=4 else row["kind"]
        groups.setdefault(name,[]).append(row["methods"])
    methods = list(groups["swap"][0])
    out = ["# 每格 4 條；— 無事件或未測。p=PCW，r=raw；L12p_patch=B0。"]
    for metric in ("hit","auc","top1","ap","vus","fpr","off_event_fp","lag","pseudo_hit","pseudo_auc"):
        out += ["","## "+metric,"","method|"+"|".join(groups),
                "|".join(["---"]*(len(groups)+1))]
        for method in methods:
            vals = []
            for rows in groups.values():
                v = [r[method][metric] for r in rows if r.get(method,{}).get(metric) is not None]
                vals.append(f"{mean(v):.4f}" if v else "—")
            out.append(method+"|"+"|".join(vals))
    Path("TABLES.md").write_text("\n".join(out)+"\n")


def plot():
    import matplotlib.pyplot as plt
    import numpy as np
    data = json.loads(Path("results.json").read_text())
    methods = ("L12p_patch","L12p_NN","L12p_fixed","MPraw")
    fig,axes = plt.subplots(2,1,figsize=(10,5),layout="constrained")
    with np.load("points.npz") as z:
        for ax,i in zip(axes,(6,7)):
            p = data[i]["cfg"]["period"]
            y = np.flatnonzero(z[f"swap_{i}_y"])
            ax.axvspan(y[0],y[-1]+1,color="#cc8822",alpha=.17)
            for m in methods:
                x = z[f"swap_{i}__{m}"]
                ax.plot(x/data[i]["methods"][m]["threshold"],label=m,lw=1.3)
            ax.axhline(1,color="black",ls="--",lw=.8)
            ax.set(xlim=(p,13*p),ylabel="score / threshold",title=f"swap {i}   P={p}, sigma=.45")
    axes[0].legend(ncol=4,fontsize=8)
    axes[1].set_xlabel("sample")
    fig.savefig("stress.png",dpi=130)


if __name__=="__main__":
    if "--collect" in sys.argv:
        collect()
    if "--points" in sys.argv or "--collect" in sys.argv:
        recompute()
    tables()
    if "--plot" in sys.argv:
        plot()
