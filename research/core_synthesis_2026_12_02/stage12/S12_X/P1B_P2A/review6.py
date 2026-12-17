"""Run on lab beside the original caches. No benchmark reads."""
import hashlib, json, math, time
from pathlib import Path

import numpy as np
import encode as e
from score import unit, peak, transitions, write


def probe(c,s,subtract):
    z = np.zeros((1200,896),np.float32)
    count = np.zeros(1200,int)
    residual = c-c.mean(0) if subtract else c
    energy = np.square(residual).sum(dtype=float)/np.square(c).sum(dtype=float)
    for i,start in enumerate(s//4):
        z[start:start+60] += residual[i].repeat(4,axis=0)
        count[start:start+60] += 1
    assert count.min()>0
    z = unit(z/count[:,None].astype('f'))
    lag,value = peak(z)
    active = all(v>=.25 and abs(h-lag)<=max(8,.1*lag)
                 for h,v in [(lag,value),peak(z[:600]),peak(z[600:])])
    g = z@z.T
    return lag,int(active),energy,{4*h:g.diagonal(h).mean(dtype=float) for h in range(8,151)}


def main():
    start = time.monotonic()
    old = json.loads(Path('index.json').read_text())
    e.code = old['code']+e.sha(__file__)+e.sha('encode.py')
    e.model = e.load()
    e.captured = []
    e.model.model.visual.transformer.resblocks[5].register_forward_hook(
        lambda m,i,o:e.captured.append(o.detach()))
    fixed = np.arange(77)*60
    uneven = fixed.copy()
    uneven[1:-1] += 4*np.random.default_rng(61217).integers(-6,7,size=75)
    assert np.all(np.diff(uneven)>0)
    records, results, pairs = [],[],[]
    for name,x in e.signals():
        if name=='walk_0_1':
            break
        kind,p,_ = name.split('_')
        if kind not in ('base','harm') or int(p) not in (48,60,120,160,240):
            continue
        z = e.v.prefix_normalize(x,4800)[:4800]
        for layout,s in [('fixed',fixed),('uneven',uneven)]:
            key = 'r6full_'+layout+'_'+name
            rec = e.save(key,z,s)
            rec['input_sha'] = hashlib.sha256(x[:4800].tobytes()).hexdigest()
            records.append(rec)
            with np.load(key+'.npz') as f:
                assert np.array_equal(f['start'],s)
                for layer,c in zip([6,12],f['col']):
                    for sub in [0,1]:
                        lag,active,energy,similarity = probe(c,s,sub)
                        truth = int(p)
                        common = math.lcm(truth,60)
                        results.append(dict(name=name,layer=layer,layout=layout,subtract=sub,
                            lag=lag,active=active,energy=energy,p=truth,common=common,
                            at_p=similarity[truth],at_common=similarity[common],
                            left=similarity[truth-4],right=similarity[truth+4]))
    assert len(results)==160
    for record in old['records']:
        key = record['name']
        if not key.startswith('pair_'):
            continue
        path = key+'.npz'
        assert e.sha(path)==record['sha']
        _,offset,noise,seed = key.split('_')
        z = e.paired(int(seed),int(offset),float(noise))
        z[:28800] = e.v.prefix_normalize(z[:28800],28800)
        with np.load(path) as f:
            digest = hashlib.sha256(z.tobytes()+f['start'].tobytes()+old['code'].encode())
            assert digest.hexdigest()==record['fingerprint']
            sha = hashlib.sha256(z[28800:34560].tobytes()).hexdigest()
            for layer,c in zip([6,12],f['col']):
                for r in transitions(key,layer,c):
                    pairs.append(dict(r,original_sha=sha))
    assert len(pairs)==2880
    write('spacing.csv',results)
    write('streams.csv',pairs)
    Path('index6.json').write_text(json.dumps(dict(records=records,uneven=uneven.tolist(),
        seconds=time.monotonic()-start,code=e.code),indent=1))


if __name__=='__main__':
    main()
