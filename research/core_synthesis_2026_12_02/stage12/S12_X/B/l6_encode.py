"""Encode L6 tokens (output of transformer.resblocks[5], CLS dropped; same hook as
S12_X/fixture/gpu.py) for the W240 (A0) and C15 (C15_Srel) windows. Stored FP16 (disk);
the matching L12 output of the same forward pass is compared against workstream A's FP32
cache and the max abs difference is recorded. usage: l6_encode.py [series-substring ...]"""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'A'))
import encode_s7_tokens as enc   # noqa: E402
import s4_vit4ts as s4           # noqa: E402
import xlib as L                 # noqa: E402
from a_run import arms, arm_starts   # noqa: E402

HARNESS = Path(s4.__file__).parent


@torch.no_grad()
def main():
    enc.MEMORY_FRACTION = .25
    args = SimpleNamespace(harness_dir=HARNESS, expected_commit='0be0fc5',
                           upstream_src=L.DATA/'S4_BENCH/code/upstream/src',
                           weights=Path.home()/'.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt')
    _, _, _, model, preprocess, *_ = enc.load_encoder(args)
    os.chdir(L.X/'B')
    middle = []
    model.model.visual.transformer.resblocks[5].register_forward_hook(lambda m, i, y: middle.append(y.detach()))
    rs = sorted(L.rows(), key=lambda r: int(r['T']))
    if sys.argv[1:]:
        rs = [r for r in rs if any(a in r['id'] for a in sys.argv[1:])]
    for r in rs:
        sid, T, cut, p = r['id'], int(r['T']), int(r['train_end']), int(r['P0'])
        x, _ = L.load(sid)
        t0 = L.anchor(x, cut, p)
        plan = arms(T, p, t0)
        z = np.asarray(preprocess(x), dtype=np.float64)
        d = L.CACHE/L.key(sid)
        d.mkdir(parents=True, exist_ok=True)
        for fam, aname in (('W240', 'A0'), ('C15', 'C15_Srel')):
            name = next((n for n, a in plan.items() if n == aname or aname in a['alias']), None)
            meta = d/f'L6_{fam}.json'
            if name is None or meta.exists():
                continue
            t = time.monotonic()
            a = plan[name]
            starts, _ = arm_starts(a, T, p)
            W = a['W']
            l6 = np.lib.format.open_memmap(d/f'L6_{fam}.npy', mode='w+', dtype=np.float16, shape=(len(starts), 225, 896))
            l12 = np.empty((len(starts), 225, 896), np.float32)
            for j, images in L.render(z, W, starts):
                middle.clear()
                tok = model.encode_image(torch.from_numpy(images).cuda(), 16, use_mask=False)[2]
                mid = middle.pop()
                if mid.shape[0] == 226:
                    mid = mid.transpose(0, 1)
                l6[j:j+len(images)] = mid[:, 1:].float().cpu().numpy().astype(np.float16)
                l12[j:j+len(images)] = tok.squeeze(2).float().cpu().numpy()
            l6.flush()
            np.save(d/f'L6_{fam}_starts.npy', starts)
            diff = None
            if (d/f'{fam}.json').exists():
                cst = np.load(d/f'{fam}_starts.npy')
                ctok = np.load(d/f'{fam}.npy', mmap_mode='r')
                idx = np.clip(np.searchsorted(cst, starts), 0, len(cst)-1)
                if np.array_equal(cst[idx], starts) and ctok.dtype == np.float32:
                    diff = float(np.max(np.abs(np.asarray(ctok[idx], dtype=np.float32)-l12)))
            m = dict(id=sid, key=L.key(sid), family='L6_'+fam, W=int(W), n=int(len(starts)), dtype='float16',
                     shape=[int(len(starts)), 225, 896], encode_seconds=time.monotonic()-t,
                     layer='transformer.resblocks[5] output, CLS dropped (fixture/gpu.py hook)',
                     l12_same_pass_vs_A_cache_maxabs=diff, arm=name,
                     starts_sha=L.hashlib.sha256(starts.tobytes()).hexdigest())
            m['sha256'] = L.sha_file(d/f'L6_{fam}.npy')
            m['bytes'] = (d/f'L6_{fam}.npy').stat().st_size
            meta.write_text(json.dumps(m, indent=1))
            with open(L.CACHE/'manifest.jsonl', 'a') as f:
                f.write(json.dumps(m)+'\n')
            print(time.strftime('%T'), sid[:40], fam, len(starts), f'{m["encode_seconds"]:.0f}s', 'L12 diff', diff, flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
