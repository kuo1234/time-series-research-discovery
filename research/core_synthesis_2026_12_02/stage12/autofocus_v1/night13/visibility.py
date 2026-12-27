"""Post-gate synthetic diagnostic. No real examples or score-side inputs."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from replay_cuda import portable


def examples():
    t = np.arange(60)
    base = np.tile(.50+.062*np.sin(2*np.pi*t/60)+.018*np.cos(2*np.pi*t/15),20)
    for sign in (-1,1):
        for offset in range(2,60,4):
            p = 660+offset
            solo = base.copy()
            solo[p] += sign*.36
            regular = base.copy()
            regular[60+offset::120] += sign*.36
            yield p,solo,regular


def drift(g,eng):
    import torch
    hashes = [hashlib.sha256(),hashlib.sha256()]
    n = changed = 0
    max_diff = l1 = 0.
    for _,w,z,_,_ in g['signals']():
        st = eng.starts_of(len(z),w,60,tail=True)
        x = torch.from_numpy(z[st[:,None]+np.arange(w)].astype('f'))
        pair = []
        for dev,h in zip(('cpu','cuda'),hashes):
            eng.DEV,eng._FR = dev,None
            v = eng.raster(x.to(dev)).cpu().numpy()
            h.update(v.tobytes())
            pair.append(v)
        d = abs(pair[0]-pair[1])
        n += d.size
        changed += int(np.count_nonzero(d))
        max_diff = max(max_diff,float(d.max()))
        l1 += float(d.sum(dtype=float))
    return dict(pixels=n,changed=changed,max_diff=max_diff,mean_diff=l1/n,
                cpu=hashes[0].hexdigest(),cuda=hashes[1].hexdigest())


def main(root,engine,weights,out):
    os.environ.update(NX_DEV='cuda',CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',CUDA_CACHE_DISABLE='1')
    g = portable(root,engine,weights)
    eng,encode = g['setup']('cuda')
    import torch
    out.mkdir()
    batch = []
    cf = g['cf13']
    with torch.inference_mode():
        pixels = drift(g,eng)
        for p,solo,periodic in examples():
            # Equal pulse, same target, same cadence. Third case has two clear
            # windows before pulses start; the matching rule favours early ties.
            late = periodic.copy()
            late[:120] = solo[:120]
            for mode,z in [('isolated',solo),('periodic',periodic),('late',late)]:
                starts = eng.starts_of(len(z),60,60,tail=True)
                i,col = g['select'](starts,p,60)
                images = eng.raster(torch.from_numpy(z.reshape(-1,60).astype('f')).cuda()).cpu().numpy()
                ids = cf.donors(images,starts,i,col,60,[(p,p+1)])
                assert len(ids)==2
                batch.append((mode,60,col,torch.from_numpy(images[[i,i]]).cuda(),
                              torch.from_numpy(images[ids]).cuda()))
        bill = dict(images=0)
        records = g['replay'](batch,encode,'cuda',bill)
    rows = []
    for j in range(3):
        ii = range(j,len(records),3)
        rows.append(dict(panel='synthetic',arm='D_CF',reference='isolated',policy=batch[j][0],
                         n=len(ii),status='POST_GATE',accepted=sum(records[i]['ok'] for i in ii),
                         same_target=sum(torch.equal(batch[i][3],batch[i-j][3]) for i in ii),
                         same_donors=sum(torch.equal(batch[i][4],batch[i-j][4]) for i in ii),
                         agree=sum(records[i]['ok']==records[i-j]['ok'] for i in ii),
                         max_error=max(max(records[i]['error'],records[i]['effect_error']) for i in ii)))
    g['write_csv'](out/'visibility.csv',rows)
    result = dict(**pixels,**bill,sha=g['sha'](out/'visibility.csv'),code=g['sha'](Path(__file__)))
    (out/'pixels.json').write_bytes(json.dumps(result,sort_keys=True).encode())
    print(result,rows)


if __name__=='__main__':
    if not __debug__ or sys.platform!='win32':
        raise SystemExit('Windows CUDA only; use one thread per library')
    main(Path.cwd(),*map(Path,sys.argv[1:]))
