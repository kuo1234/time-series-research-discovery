"""CPU preflight inside the exact inference image, offline with only PNGs mounted."""
from pathlib import Path
from hashlib import sha256
import json,inspect
import torch
import numpy as np
from PIL import Image
from transformers import AutoProcessor

torch.set_num_threads(1)
rev='4d35041fcd017a5608bd83bb65388757919d029c'
processor=AutoProcessor.from_pretrained('Qwen/Qwen4-35B-A3B-FP8',revision=rev,trust_remote_code=True,local_files_only=True)
proc=processor.image_processor
assert type(processor).__name__=='Qwen4VLProcessor' and proc.patch_size==16 and proc.merge_size==2
def sha(b):
    return sha256(b).hexdigest()


def check(path):
    im=Image.open(path).convert('RGB')
    data=proc(images=[im],return_tensors='pt')
    (t,h,w),=data['image_grid_thw'].tolist()
    pixels=data['pixel_values']
    assert (t,h,w)==(1,46,64)
    # Undo merge blocks, spatial patches and the repeated temporal frame.
    a=pixels.reshape(23,32,2,2,3,2,16,16)
    assert torch.equal(a[:,:,:,:,:,0],a[:,:,:,:,:,1])
    rgb=a[:,:,:,:,:,0].permute(0,2,5,1,3,6,4).reshape(736,1024,3)
    rgb=((rgb+1)*127.5).round().byte().numpy()
    assert np.array_equal(rgb,np.asarray(im))
    ticks=np.flatnonzero(rgb[314,:,0]<90).reshape(61,3).mean(axis=1)
    assert np.array_equal(ticks,32+16*np.arange(61)) and np.diff(ticks).min()>=8
    assert all((rgb[20:301,x,0]<90).any() for x in ticks.astype(int))
    red=np.flatnonzero(rgb[359,:,0]==176)
    assert len(red)<=1
    marker=None if not len(red) else int((red[0]-32)//16)
    return dict(png=sha(path.read_bytes()),processed=sha(pixels.numpy().tobytes()),marker=marker,
                width=16*w,height=16*h,pitch=16,offset=0,grid=[t,h,w])


paths=sorted(Path('/views').glob('*.png'))
assert len(paths)==960
results={p.stem:check(p) for p in paths}
print(json.dumps(dict(views=results,revision=rev,processor=type(proc).__name__,
                 code=sha(inspect.getsource(type(proc)).encode()),
                 tokenizer=sha(inspect.getsource(type(processor.tokenizer)).encode()),
                 template=sha(inspect.getsource(processor.tokenizer.apply_chat_template).encode())),sort_keys=True))
