
import json, hashlib, pathlib, sys, numpy as np, pandas as pd
R=pathlib.Path("/home/p76141495/vlm4ts_phase_r"); B=pathlib.Path("/home/p76141495/.claude-science-scratch/p11_run_a1")
sys.path.insert(0,str(B)); import p11_common as pc
sha=lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
M=pd.read_csv(B/"man/p11_series_manifest.csv"); P11=R/"p11_20261109/score"
tm_new=json.load(open(P11/"token_manifest.json")); tm_old=json.load(open(R/"mmd_tokens_w240/token_manifest.json"))
sm=json.load(open(P11/"scores_manifest.json")); MM2=pathlib.Path("/home/p76141495/.claude-science-scratch/.claude-science/jobs/bc986ee3-c2ae-4e6c-89c0-062be727272e/out")
mm2m=json.load(open(MM2/"scores_manifest.json")); G={"NAB_Art":"NABDEV","NAB_AdEx":"NABDEV","NAB_AWS":"NABU","NAB_Traffic":"NABU","NAB_Tweets":"NABU","A3":"A3","A4":"A4"}
rows=[]; bad=[]
for r in M.itertuples():
    b,f=r.benchmark,r.series
    if r.reuse: tp=R/"mmd_tokens_w240"/G[b]/f"{f}.pt"; ok=sha(tp)==tm_old[f"{G[b]}/{f}"]
    else: tp=R/"p11_tokens_w240"/b/f"{f}.pt"; ok=sha(tp)==tm_new[f"{b}/{f}"]
    k=f"scores/{b}/{f}.npz"; sok=sha(P11/k)==sm[k]
    mk=f"scores/{G[b]}/{f}.npz" if b in G else None; inmm2=bool(mk and mk in mm2m); mok=None; par=None; m0=None
    if inmm2:
        mok=sha(MM2/mk)==mm2m[mk]; z=np.load(MM2/mk); s=np.load(P11/k); v=np.load(pc.paths(R,b,f)["vit"])
        par=float(np.max(np.abs(z["AP_k3_ovl"]-s["OEWK"]))); m0=float(np.max(np.abs(z["M0"]-v["FIXED"])))
        arms=[a for a in ("M0","AP_med_self","AP_k3_self","AP_k3_ovl","AP_k1_ovl","AP_med_ovl","AP_k1_self") if a in z.files]
    else: arms=[]
    rows.append(dict(benchmark=b,series=f,token_ok=ok,p11score_ok=sok,in_mm2=inmm2,mm2_sha_ok=mok,mm2_k3ovl_vs_p11OEWK=par,mm2_M0_vs_FIXED=m0,mm2_arms=len(arms)))
D=pd.DataFrame(rows); D.to_csv(B/"ma_gate0_inventory.csv",index=False)
print(json.dumps({"n":len(D),"token_ok":int(D.token_ok.sum()),"p11score_ok":int(D.p11score_ok.sum()),"in_mm2":int(D.in_mm2.sum()),"mm2_sha_ok":int(D.mm2_sha_ok.fillna(False).sum()),
 "mm2_all7arms":int((D.mm2_arms==7).sum()),"missing_by_bench":D[~D.in_mm2].groupby("benchmark").size().to_dict(),
 "par_max_by_bench":D[D.in_mm2].groupby("benchmark").mm2_k3ovl_vs_p11OEWK.max().to_dict(),"m0_max_by_bench":D[D.in_mm2].groupby("benchmark").mm2_M0_vs_FIXED.max().to_dict(),
 "p11_manifest_sha":sha(P11/"scores_manifest.json"),"mm2_manifest_sha":sha(MM2/"scores_manifest.json")},indent=0))
