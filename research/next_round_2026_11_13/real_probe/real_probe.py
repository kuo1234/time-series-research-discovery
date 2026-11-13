"""Small real-data waveform-interpolation falsification probe.

Remote execution only. Uses one previously exposed Yahoo/NAB-rendered series,
the upstream 240x240 renderer and frozen VLM4TS encoder. No labels enter
candidate selection or scoring. The untouched windows are the fixed bank.
"""
import hashlib, json, os, pathlib, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.signal import detrend

ROOT = pathlib.Path.home() / "vlm4ts_phase_r"
RUN = ROOT / "g1_nab" / "VLM4TS_Adet"
OUT = pathlib.Path(os.environ.get("REAL_PROBE_OUT", str(pathlib.Path.home() / "tsad_next_round_20261113" / "real_probe")))
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN / "src"))
from models.clip_vision import CLIP_AD
from preprocessing.draw_image import draw_image

SERIES = "exchange-2_cpc_results"
WIDTH = 12
SHAM_SEED = 7113
STEP = 60
WINDOW = 240
DEVICE = torch.device("cuda")

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def tokens(model, imgs):
    ans=[]
    with torch.no_grad():
        for i in range(0,len(imgs),16):
            _, z=model.encode_image(torch.from_numpy(np.ascontiguousarray(imgs[i:i+16])).float().to(DEVICE))
            ans.append(z.detach())
    return torch.cat(ans,0)

def fixed_bank_score(q, Z, query_idx, mode):
    # Z: [n,225,896] frozen reference bank (not guaranteed normal). Query is not added/changed.
    # Deep final tokens only. k3 score is the third-nearest non-overlapping
    # reference window per query token; M0 uses the frozen tokenwise median.
    zq=F.normalize(q,dim=-1)
    if mode=="M0":
        ref=F.normalize(torch.median(Z,dim=0).values,dim=-1)
        return (0.5*(1-zq@ref.T).min(dim=1).values).reshape(15,15)
    ids=[j for j in range(len(Z)) if abs(j-query_idx)>3]
    refs=F.normalize(Z[ids],dim=-1)
    # [225, nref, 225] max over reference spatial tokens.
    sim=torch.einsum("pd,rqd->prq",zq,refs).amax(dim=2)
    return torch.kthvalue(0.5*(1-sim),k=min(3,len(ids)),dim=1).values.reshape(15,15)

def interp(x, center, width):
    y=x.copy(); a=max(1,center-width//2); b=min(len(x)-2,a+width)
    # Preserve endpoints; deterministic shoulder interpolation.
    y[a:b]=np.linspace(x[a-1],x[b],b-a+2)[1:-1]
    return y,(a,b)

def main():
    t0=time.time(); raw=RUN/"data/raw"/(SERIES+".csv")
    imfile=RUN/"results/realAdExchange"/SERIES/(SERIES+"_line_img.npy")
    # This A-det cache is the matching 24-window, w240/s60 renderer run.
    xraw=pd.read_csv(raw)["value"].to_numpy(float)
    x=detrend(xraw); x=(x-x.min())/(x.max()-x.min()) if x.max()>x.min() else np.zeros_like(x)
    imgs=np.load(imfile)
    assert len(imgs)==1+(len(x)-WINDOW)//STEP, (len(imgs),len(x))
    model=CLIP_AD(model_name="ViT-B-16-plus-240",device=DEVICE).eval()
    Z=tokens(model.model,imgs)
    assert tuple(Z.shape[1:])==(225,896) and torch.isfinite(Z).all()
    # Existing label-free OEWK k3 series score proposes a window, labels are not read.
    base=np.load(ROOT/"p11_20261109/score/scores/NAB_AdEx"/(SERIES+".npz"))["OEWK"]
    # Restrict to fully editable, renderer-covered interior points. The cached
    # scorer emits a 1620-point prefix for this 1624-point raw series.
    margin=WINDOW//2
    point=int(margin+np.argmax(base[margin:len(base)-margin]))
    wi=int(np.clip(np.round((point-(WINDOW//2))/STEP),0,len(imgs)-1))
    center=point
    # Fixed shams sampled deterministically from non-overlapping locations.
    rng=np.random.default_rng(SHAM_SEED); candidates=np.arange(WINDOW+WIDTH,len(x)-WINDOW-WIDTH)
    candidates=candidates[np.abs(candidates-center)>2*WINDOW]
    sham_centers=np.sort(rng.choice(candidates,size=min(8,len(candidates)),replace=False))
    probes=[("target",center,wi)]
    for k,c in enumerate(sham_centers):
        j=int(np.clip(round((int(c)-WINDOW//2)/STEP),0,len(imgs)-1))
        probes.append((f"sham{k+1}",int(c),j))
    rows=[]; img_dir=OUT/"counterfactual_images";img_dir.mkdir(exist_ok=True)
    for name,c,j in probes:
        edited,span=interp(x,c,WIDTH)
        # Render only the affected query window under the original full-series
        # detrend/minmax transform, fixed 0..1 axes, and exact upstream draw_image.
        s=j*STEP; w=edited[s:s+WINDOW]
        im,_=draw_image(f"{name}_{j}",str(img_dir),w,np.arange(s,s+WINDOW),
                        image_size=(240,240),dpi=100,
                        plot_params=('-',1,'*',0.1,'black',(0,1)),transform_type='line')
        # Explicit no-op: re-render the untouched query and verify score parity.
        no_op,_=draw_image(f"noop_{name}_{j}",str(img_dir),x[s:s+WINDOW],np.arange(s,s+WINDOW),
                           image_size=(240,240),dpi=100,
                           plot_params=('-',1,'*',0.1,'black',(0,1)),transform_type='line')
        pixel_err=float(np.max(np.abs(no_op-imgs[j])))
        if pixel_err > 1/255:
            raise RuntimeError(f"render parity failure {name}: max_abs_pixel={pixel_err}")
        _,q0=model.model.encode_image(torch.from_numpy(np.ascontiguousarray(no_op[None])).float().to(DEVICE))
        q0=q0[0].detach()
        _,q=model.model.encode_image(torch.from_numpy(np.ascontiguousarray(im[None])).float().to(DEVICE))
        q=q[0].detach()
        orig=Z[j]
        for arm in ("M0","OEWK_k3"):
            before=fixed_bank_score(orig,Z,j,"M0" if arm=="M0" else "k3")
            noop=fixed_bank_score(q0,Z,j,"M0" if arm=="M0" else "k3")
            after=fixed_bank_score(q,Z,j,"M0" if arm=="M0" else "k3")
            rows.append(dict(probe=name,center=c,window=j,span_start=span[0],span_end=span[1],arm=arm,
                             score_before=float(before.mean()),score_after=float(after.mean()),
                             score_drop=float(before.mean()-after.mean()),map_delta_l1=float((before-after).abs().mean()),
                             noop_score=float(noop.mean()),noop_delta=float(before.mean()-noop.mean()),render_max_abs=pixel_err,
                             waveform_delta_l1=float(np.abs(edited-x).mean()),
                             offspan_exact=bool(np.array_equal(edited[:span[0]],x[:span[0]]) and np.array_equal(edited[span[1]:],x[span[1]:]))))
    df=pd.DataFrame(rows);df.to_csv(OUT/"probe_scores.csv",index=False)
    # Save full raw per-point score candidate source and immutable input proof.
    np.savez_compressed(OUT/"candidate_source.npz",oe_wk=base,candidate_point=np.array(point),candidate_window=np.array(wi),
                        target_center=np.array(center),sham_centers=sham_centers)
    meta={"series":SERIES,"source_tree":"g1_nab/VLM4TS_Adet","remote_source_csv":str(raw),
          "raw_csv_sha256":sha(raw),"render_input_sha256":sha(imfile),"cached_images_shape":list(imgs.shape),
          "raw_length":len(xraw),"render_window":WINDOW,"step":STEP,"num_windows":len(imgs),
          "model":"ViT-B-16-plus-240 / frozen CLIP_AD","device":str(DEVICE),"encoder_tokens_shape":list(Z.shape),
          "candidate_selection":"argmax of pre-existing label-free p11 OEWK point scores; labels never loaded",
          "candidate_point":point,"candidate_window":wi,"target_center":center,"width":WIDTH,
          "sham_seed":SHAM_SEED,"sham_centers":sham_centers.tolist(),"reference_bank":"all original windows unchanged, potentially anomalous; k3 excludes |window_id-query_id|<=3",
          "intervention":"linear shoulder interpolation inside fixed 12-sample interval; full-series detrend/minmax frozen; original y limits [0,1]",
          "scoring":"P-only mean final-token cosine anomaly map (interpretation names P_M0/P_OEWK_k3); M0 tokenwise median all-window bank and OEWK k3 non-overlap bank; not full three-scale stitched score",
          "labels_read":False,"duration_s":round(time.time()-t0,3),"source_revision":__import__('subprocess').check_output(['git','-C',str(RUN), 'rev-parse','HEAD'],text=True).strip()}
    (OUT/"manifest.json").write_text(json.dumps(meta,indent=2))
    print(df.to_string(index=False)); print(json.dumps(meta,indent=2));

if __name__=="__main__": main()
