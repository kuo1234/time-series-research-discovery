"""Post-hoc oracle diagnostic at the broad NAB annotation midpoint.

Not deployable candidate selection and not a confirmation benchmark. Uses the
same frozen bank, renderer, width, M0/P-k3 readouts and no-op check as run2.
"""
import json, os, pathlib, time, sys
import numpy as np, pandas as pd, torch
from scipy.signal import detrend
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import real_probe as rp

OUT=pathlib.Path(os.environ.get("REAL_PROBE_OUT",str(pathlib.Path.home()/"tsad_next_round_20261113/real_probe/run3_event_midpoint")))
OUT.mkdir(parents=True,exist_ok=True)

def main():
    t0=time.time(); raw=rp.RUN/"data/raw"/(rp.SERIES+".csv")
    cache=rp.RUN/"results/realAdExchange"/rp.SERIES/(rp.SERIES+"_line_img.npy")
    xraw=pd.read_csv(raw).value.to_numpy(float); x=detrend(xraw);x=(x-x.min())/(x.max()-x.min())
    imgs=np.load(cache); model=rp.CLIP_AD(model_name="ViT-B-16-plus-240",device=rp.DEVICE).eval()
    Z=rp.tokens(model.model,imgs)
    center=325; width=rp.WIDTH; j=int(round((center-rp.WINDOW//2)/rp.STEP));s=j*rp.STEP
    edited,span=rp.interp(x,center,width)
    outdir=OUT/"images";outdir.mkdir(exist_ok=True)
    no_op,_=rp.draw_image("event_noop",str(outdir),x[s:s+rp.WINDOW],np.arange(s,s+rp.WINDOW),
        image_size=(240,240),dpi=100,plot_params=('-',1,'*',0.1,'black',(0,1)),transform_type="line")
    pixel_err=float(np.max(np.abs(no_op-imgs[j])))
    if pixel_err>1/255: raise RuntimeError(f"renderer parity failed: {pixel_err}")
    edited_im,_=rp.draw_image("event_interpolated",str(outdir),edited[s:s+rp.WINDOW],np.arange(s,s+rp.WINDOW),
        image_size=(240,240),dpi=100,plot_params=('-',1,'*',0.1,'black',(0,1)),transform_type="line")
    with torch.no_grad():
        _,q0=model.model.encode_image(torch.from_numpy(np.ascontiguousarray(no_op[None])).float().to(rp.DEVICE))
        _,q1=model.model.encode_image(torch.from_numpy(np.ascontiguousarray(edited_im[None])).float().to(rp.DEVICE))
    rows=[]
    for arm,mode in (("P_M0","M0"),("P_OEWK_k3","k3")):
        b=rp.fixed_bank_score(Z[j],Z,j,mode); n=rp.fixed_bank_score(q0[0].detach(),Z,j,mode); a=rp.fixed_bank_score(q1[0].detach(),Z,j,mode)
        rows.append({"arm":arm,"center":center,"window":j,"span_start":span[0],"span_end":span[1],
                     "score_before":float(b.mean()),"score_noop":float(n.mean()),"noop_delta":float((b-n).mean()),
                     "score_after":float(a.mean()),"score_drop":float((b-a).mean()),
                     "map_delta_l1":float((b-a).abs().mean()),"render_max_abs":pixel_err,
                     "waveform_l1_mean":float(np.abs(edited-x).mean()),
                     "offspan_exact":bool(np.array_equal(edited[:span[0]],x[:span[0]]) and np.array_equal(edited[span[1]:],x[span[1]:]))})
    pd.DataFrame(rows).to_csv(OUT/"event_midpoint_scores.csv",index=False)
    meta={"series":rp.SERIES,"center":center,"selection":"post-hoc midpoint of broad labeled event [index 244,406]; diagnostic only",
          "window":j,"span":list(span),"width":width,"source_sha256":rp.sha(raw),"render_cache_sha256":rp.sha(cache),
          "raw_length":len(xraw),"window_count":len(imgs),"model":"same frozen ViT-B-16-plus-240; same original-window bank as run2",
          "readouts":"P-only final-token M0 and nonoverlap k3 means; not stitched detector score",
          "label_use":"label location used only for this isolated oracle diagnostic after run2 scores froze",
          "max_render_error":pixel_err,"runtime_s":round(time.time()-t0,3)}
    (OUT/"manifest.json").write_text(json.dumps(meta,indent=2))
    print(pd.DataFrame(rows).to_string(index=False));print(json.dumps(meta,indent=2))
if __name__=="__main__":main()
