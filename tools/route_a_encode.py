"""One-shot bounded HAI feature acquisition, no label reads or training."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np


def file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()


def main():
    started=time.monotonic()
    import torch
    from tools.swat_openai_jit_loader import load_verified_openai
    from tools.swat_p2_attempt2_vision import render_pair, tensor_from_image, _Ledger
    root=Path(__file__).resolve().parents[1]
    out=root/'experiments/routes_review'
    manifest_path=out/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    private=out/'private'
    if hashlib.sha256((private/'prepared.npz').read_bytes()).hexdigest()!=manifest['prepared_sha256']:
        raise ValueError('prepared inputs do not match sealed manifest')
    ledger=_Ledger(out/'encode_ledger.json',cap=manifest['image_equivalent_cap'])
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.set_num_threads(4)
    model,evidence=load_verified_openai('/home/p76141495/.cache/clip/ViT-B-16.pt')
    model=model.cuda().eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    source=np.load(private/'prepared.npz')
    train,test=source['train'],source['test']
    indices=manifest['reference_indices']+manifest['diagnostic_indices']+manifest['calibration_indices']
    items=[('train',manifest['normal_starts'][i]) for i in indices]+[('test',s) for s in manifest['test_starts']]
    center=np.array(manifest['scaler']['center'])
    width=np.array(manifest['scaler']['half_width'])
    arms=('joint','independent_half','independent_full')
    counts={'joint':1,'independent_half':2,'independent_full':2}
    caches={arm:np.lib.format.open_memmap(private/(arm+'_tokens.npy'),mode='w+',dtype=np.float32,shape=(len(items),counts[arm],196,768)) for arm in arms}
    timing={arm:{'render':0.,'transfer':0.,'encode':0.,'cache':0.} for arm in arms}

    def encode(arm,batch):
        if time.monotonic()-started>manifest['gpu_wall_cap_seconds']:
            raise RuntimeError('wall cap reached; no automatic retry')
        ledger.before_attempt(arm,len(batch),manifest['batch_size'])
        try:
            t=time.perf_counter()
            tensor=torch.from_numpy(np.stack(batch)).cuda()
            torch.cuda.synchronize()
            timing[arm]['transfer']+=time.perf_counter()-t
            t=time.perf_counter()
            with torch.inference_mode(): result=model.encode_image(tensor)
            torch.cuda.synchronize()
            timing[arm]['encode']+=time.perf_counter()-t
            if result[1].shape!=(len(batch),196,768) or not torch.isfinite(result[1]).all():
                raise ValueError('patch shape/finite contract failed')
            t=time.perf_counter()
            array=result[1].float().cpu().numpy()
            timing[arm]['cache']+=time.perf_counter()-t
            if time.monotonic()-started>manifest['gpu_wall_cap_seconds']:
                raise RuntimeError('wall cap exceeded during forward')
            ledger.finish_attempt('success')
            return array
        except BaseException:
            ledger.finish_attempt('failed')
            raise

    def render(arm,kind,start):
        t=time.perf_counter()
        values=(train if kind=='train' else test)[start:start+224]
        if arm=='joint':
            images=[render_pair(values,center,width,layout='joint')]
        elif arm=='independent_half':
            images=[render_pair(values,center,width,layout=arm,channel=c) for c in (0,1)]
        else:
            images=[render_pair(values[:,[c]],center[c:c+1],width[c:c+1],layout=arm,channel=c) for c in (0,1)]
        arrays=[tensor_from_image(image) for image in images]
        timing[arm]['render']+=time.perf_counter()-t
        return arrays

    for arm in arms:
        images=render(arm,*items[0])+render(arm,*items[1])
        encode(arm,images[:2])
    # Rotate layout order per 10-window chunk to avoid one fixed warm/order bias.
    for chunk,offset in enumerate(range(0,len(items),10)):
        rotated=arms[chunk%3:]+arms[:chunk%3]
        for arm in rotated:
            rows=items[offset:offset+10]
            images=[image for kind,start in rows for image in render(arm,kind,start)]
            values=encode(arm,images).reshape(len(rows),counts[arm],196,768)
            caches[arm][offset:offset+len(rows)]=values
        if chunk%20==0: print(json.dumps({'windows_done':offset+len(rows),'total':len(items),'images':ledger.image_equivalents}),flush=True)
    for cache in caches.values(): cache.flush()
    cache_hashes={arm:file_sha(private/(arm+'_tokens.npy')) for arm in arms}
    if time.monotonic()-started>manifest['gpu_wall_cap_seconds']:
        raise RuntimeError('wall cap exceeded before completion')
    evidence.update({'status':'ENCODE_COMPLETE','cache_sha256':cache_hashes,'device':torch.cuda.get_device_name(0),'max_cuda_memory_bytes':torch.cuda.max_memory_allocated(),
                     'elapsed_seconds':time.monotonic()-started,'timings':timing,
                     'manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                     'items':len(items),'image_equivalents':ledger.image_equivalents,
                     'forward_invocations':ledger.forward_invocations,'model_parameters_updated':False,
                     'test_labels_read':False,'layout_order':'rotate per ten windows',
                     'torch_cuda':torch.version.cuda})
    if ledger.image_equivalents!=manifest['planned_image_equivalents']: raise ValueError('count mismatch')
    (out/'runtime.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(json.dumps({'status':'ENCODE_COMPLETE','images':ledger.image_equivalents,'seconds':evidence['elapsed_seconds']}),flush=True)


if __name__=='__main__': main()
