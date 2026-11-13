"""Reference-only and native ViT4TS scoring on identical observed patches."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

SRC = Path.home()/'vlm4ts_phase_r/VLM4TS/src'
sys.path.insert(0,str(SRC))
from models.clip_vision import multi_scale_aggregation
from models.model_utils import patch_scale,stitch_anomaly_maps

def geometry(mask, original=False):
    ids = torch.arange(225,device='cuda') + int(original)
    return (ids[:,None,None] == mask.T.to('cuda')[None,:,:]).any(-1)

def harmonic(dist, membership):
    den = torch.where(membership[None], 1/dist.double()[:,None], 0.).sum(-1)
    return (membership.sum(1)/den).reshape(-1,15,15)

@torch.no_grad()
def legacy(ref, query, native=False, ink=None):
    helper = patch_scale(image_size=(240,240))
    ref = torch.as_tensor(ref,device='cuda',dtype=torch.float32)
    query = torch.as_tensor(query,device='cuda',dtype=torch.float32)
    rl,rm,_,_ = multi_scale_aggregation(ref,16,helper)
    ql,qm,lmask,mmask = multi_scale_aggregation(query,16,helper)
    maps={a:[] for a in ('ORIG','FIXED','OEWK1','OEWK3')}
    column=[]
    for reference,observed,mask in ((rl,ql,lmask),(rm,qm,mmask),(ref,query,None)):
        median = F.normalize(reference.median(0).values,dim=-1)
        bank = F.normalize(reference,dim=-1)
        distances={a:[] for a in maps}
        for i,q in enumerate(F.normalize(observed,dim=-1)):
            med=.5*(1-q@median.T).min(-1).values
            allowed=[j for j in range(len(bank)) if not native or abs(i-j)>3]
            if len(allowed)<3: raise ValueError('ineligible native OEWK bank')
            # Bound bank chunk size even for real reference segments.
            by_window=torch.cat([.5*(1-(q@bank[idx].transpose(1,2)).amax(-1)) for idx in
                                 (allowed[j:j+16] for j in range(0,len(allowed),16))],0)
            distances['ORIG'].append(med); distances['FIXED'].append(med)
            distances['OEWK1'].append(by_window.min(0).values)
            distances['OEWK3'].append(by_window.kthvalue(3,dim=0).values)
        for arm,items in distances.items():
            d=torch.stack(items)
            maps[arm].append(d.reshape(-1,15,15) if mask is None else harmonic(d,geometry(mask,arm=='ORIG')))
            if mask is None and ink is not None and arm=='OEWK3':
                weights=torch.as_tensor(ink,device='cuda')
                column=(weights*d.reshape(-1,15,15)).sum(1).cpu().numpy()
    result={}
    for arm,levels in maps.items():
        grid=torch.nan_to_num(sum(levels)/3,nan=0.,posinf=0.,neginf=0.)
        images=F.interpolate(grid[:,None],size=(240,240),mode='bilinear',align_corners=False)[:,0]
        result[arm]=stitch_anomaly_maps(images.cpu().numpy(),4,.25)
    if len(column):
        size=240+(len(column)-1)*60
        acc=np.zeros(size); count=np.zeros(size)
        for i,row in enumerate(column):
            sl=slice(60*i,60*i+240); acc[sl]+=np.interp(np.arange(240),16*np.arange(15)+7.5,row);count[sl]+=1
        result['OEWK3_column']=acc/count
    return result

def parity():
    from models.clip_vision import CLIP_AD
    root=SRC.parent.parent
    f='A3Benchmark-TS2'
    imgs=np.load(root/'VLM4TS/results/YAHOOA3'/f/(f+'_line_img.npy'))
    model=CLIP_AD(device='cuda').eval().model
    with torch.no_grad():
        tokens=torch.cat([model.encode_image(torch.tensor(imgs[i:i+25]).float().cuda())[1] for i in range(0,len(imgs),25)])
    arms=legacy(tokens,tokens,native=True)
    vit=np.load(root/'e_align_20261027/scores/A3_w240'/f'{f}.npz')
    oewk=np.load(root/'p11ma_20261109/score/scores/A3'/f'{f}.npz')
    truth={'ORIG':vit['ORIG'],'FIXED':vit['FIXED'],'OEWK3':oewk['AP_k3_ovl'],'OEWK1':oewk['AP_k1_ovl']}
    errors={a:float(np.max(np.abs(arms[a]-v))) for a,v in truth.items()}
    return errors

if __name__=='__main__':
    import json
    e=parity();print(json.dumps(e));assert max(e.values())<=1e-6,e
