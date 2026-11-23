"""CLP-0 encode: render with upstream draw_image, frozen CLIP CPU forward, hooks B3/B6/B9/B12. No labels."""
import os,sys,json,hashlib,time,numpy as np
os.environ['MPLBACKEND']='Agg'
sys.path.insert(0,os.path.abspath('VLM4TS/src')); sys.path.insert(0,os.path.abspath('probe'))
import torch,torch.nn.functional as F,open_clip
from preprocessing.draw_image import draw_image
from generator import pairs,WIDTHS
torch.set_num_threads(14)
def render(wave,tag):
    img,_=draw_image(tag,'clp0/render_tmp',wave,np.arange(240),anomaly_intervals=None,save_image=False,
        image_size=(240,240),dpi=100,transform_type='line',plot_params=('-',1,'*',.1,'black',(-2,2)))
    return np.asarray(img,dtype=np.float32)
def build_eval():
    ims=[];idx=[]
    for s in range(3001,3021):
        b,v=pairs(s)
        for w,x in [(0,b),*v.items()]: ims.append(render(x,f'{s}_{w}')); idx.append((s,w))
    return np.stack(ims),idx
def build_fit():
    ims=[]
    for s in range(4001,4201):
        b,_=pairs(s); ims.append(render(b,f'fit{s}'))
    return np.stack(ims)
model,_,_=open_clip.create_model_and_transforms('ViT-B-16-plus-240',pretrained='weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt',
    vision_cfg={"output_tokens":True,"width":896,"image_size":240,"layers":12,"patch_size":16})
model.eval(); v=model.visual
cap={}
for L in (3,6,9,12): v.transformer.resblocks[L-1].register_forward_hook(lambda m,i,o,L=L: cap.__setitem__(L,o[:,1:,:].detach()))
def encode(ims,bs=10):
    out={k:np.zeros((len(ims),225,896),np.float32) for k in ['F','B3','B6','B9']}; par=0.
    with torch.no_grad():
        for o in range(0,len(ims),bs):
            _,fin=model.encode_image(torch.from_numpy(ims[o:o+bs]).float())
            par=max(par,float((v.ln_post(cap[12])-fin).abs().max()))
            out['F'][o:o+bs]=fin.numpy()
            for L in (3,6,9): out[f'B{L}'][o:o+bs]=v.ln_post(cap[L]).numpy()
    return out,par
t=time.time()
ev,idx=build_eval(); ref=np.load('probe/inputs.npz')['images']
t1=dict(max_abs=float(np.abs(ev-ref).max()),n_diff_pixels=int((np.abs(ev-ref)>0).any(0).sum()))
print('T1',t1,flush=True)
ev_tok,par_e=encode(ev); print('enc eval',time.time()-t,flush=True)
# T2: response maps vs committed
rm=np.load('probe/response_maps.npz'); worst={}
name={'F':'final','B3':'B3_shared_ln','B6':'B6_shared_ln','B9':'B9_shared_ln'}
for si,s in enumerate(range(3001,3021)):
    c=si*5
    for j,w in enumerate(WIDTHS,1):
        for k,nm in name.items():
            a=ev_tok[k][c].astype(np.float64); b=ev_tok[k][c+j].astype(np.float64)
            d=np.maximum(0,1-(a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)))
            worst[k]=max(worst.get(k,0),float(np.abs(d-rm[f'{s}_{w}_{nm}']).max()))
t2=dict(resp_max_abs=worst,b12_ln_vs_final=par_e)
print('T2',t2,flush=True)
fit=build_fit(); fit_tok,par_f=encode(fit); print('enc fit',time.time()-t,flush=True)
np.savez('clp0/tokens_eval.npz',**ev_tok,idx=np.array(idx)); np.savez('clp0/tokens_fit.npz',**fit_tok)
json.dump(dict(T1=t1,T2=t2,fit_parity=par_f,wall=time.time()-t,torch=torch.__version__,open_clip=open_clip.__version__,
  numpy=np.__version__),open('clp0/gates.json','w'),indent=2)
print('DONE',time.time()-t)
