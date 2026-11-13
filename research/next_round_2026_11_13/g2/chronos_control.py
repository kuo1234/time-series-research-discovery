"""Supplementary past-only residual using reference-scaled inputs supplied by runner."""
import sys
import numpy as np
import torch
from chronos import BaseChronosPipeline
pipe=BaseChronosPipeline.from_pretrained('amazon/chronos-bolt-base',device_map='cuda',torch_dtype=torch.float32)
arrays=np.load(sys.argv[1])
outputs={}
for key in ('cal','test'):
    x=arrays[key]
    past=np.lib.stride_tricks.sliding_window_view(x[:-1],50)
    pred=[]
    for start in range(0,len(past),512):
        q,_=pipe.predict_quantiles(torch.tensor(past[start:start+512],dtype=torch.float32),prediction_length=1,quantile_levels=[.5])
        pred.extend(q[:,0,0].cpu().numpy())
    error=(x[50:]-np.asarray(pred))**2
    outputs[key]=np.r_[np.repeat(error[0],50),error]
np.savez_compressed(sys.argv[2],**outputs)
