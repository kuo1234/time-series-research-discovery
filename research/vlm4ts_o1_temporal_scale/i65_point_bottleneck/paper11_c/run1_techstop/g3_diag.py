
import sys, pathlib, json, numpy as np, torch
RUN=pathlib.Path("/home/p76141495/vlm4ts_phase_r"); HERE=pathlib.Path("/home/p76141495/.claude-science-scratch/p11_run")
sys.path.insert(0,str(HERE)); import p11_common as pc
sys.argv=["x",str(RUN),"/tmp/p11diag","/tmp/p11diag"]; import mm_score as ms
out=[]
for b in ("MSL","SMAP"):
    for tp in sorted((RUN/"p11_tokens_w240"/b).glob("*.pt")):
        f=tp.stem; P=torch.load(tp).to(ms.DEV); n=P.shape[0]
        with torch.no_grad():
            L,M,Lm,Mm=ms.multi_scale_aggregation(P,16,ms.MASK); Z={"L":L,"M":M,"P":P}; ids=list(range(n))
            sc={s:ms.medref(z,[ids]*n) for s,z in Z.items()}; v=np.asarray(ms.fuse(sc,{"L":ms.member(Lm),"M":ms.member(Mm)}),float)
        ref=np.load(pc.paths(RUN,b,f)["vit"])["FIXED"]; d=np.abs(v-ref)
        out.append(dict(b=b,f=f,n=n,maxabs=float(d.max()),p999=float(np.quantile(d,.999)),refmax=float(np.abs(ref).max()),rel=float(d.max()/np.abs(ref).max())))
o=sorted(out,key=lambda r:-r["maxabs"]); print(json.dumps(o[:8])); print("n",len(o),"over1e-6",sum(r["maxabs"]>1e-6 for r in o), "max rel", max(r["rel"] for r in o))
import scipy.stats as st; print("spearman(n,maxabs)", st.spearmanr([r["n"] for r in o],[r["maxabs"] for r in o]))
json.dump(o,open("/home/p76141495/.claude-science-scratch/p11_run/g3_diag.json","w"),indent=0)
