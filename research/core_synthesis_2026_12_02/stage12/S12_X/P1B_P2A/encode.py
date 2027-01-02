import csv, hashlib, json, os, resource, time
from pathlib import Path
import numpy as np
import torch, open_clip
import visual as v


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load():
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    cwd = Path.cwd()
    _, clip, _, _, commit = v.s4.load_source(v.ROOT/'src', '0be0fc5')
    os.chdir(cwd)
    weights = v.ROOT/'model.pt'
    assert sha(weights) == '8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba'
    create = open_clip.create_model_and_transforms

    def pinned(name, *args, **kw):
        assert kw['pretrained'] == 'laion400m_e31'
        kw['pretrained'] = str(weights)
        return create(name, *args, **kw)

    open_clip.create_model_and_transforms = pinned
    model = clip(model_name='ViT-B-16-plus-240', device=torch.device('cuda'),
                 image_size=(240, 240)).eval()
    print(commit, torch.__version__, torch.cuda.get_device_name())
    return model


@torch.no_grad()
def columns(z, starts):
    out = []
    for _, images in v.render(z, 240, starts):
        last = model.encode_image(torch.from_numpy(images).cuda(), 16, use_mask=False)[2]
        mid = captured.pop()
        if mid.shape[0] == 226:
            mid = mid.transpose(0, 1)
        assert not captured and mid.dtype == last.dtype == torch.float32
        both = torch.stack([mid[:, 1:], last.squeeze(2)])
        out.append(both.reshape(2, len(images), 15, 15, 896).mean(2).cpu().numpy())
    return np.concatenate(out, axis=1)


def signals():
    for seed in range(2):
        rng = np.random.default_rng(183+seed)
        for p in [16,48,60,97,120,160,191,240,317,480]:
            u = 2*np.pi*(np.arange(8400)/p + .37*seed)
            for kind, a in [('base', .25), ('harm', 2.)]:
                x = np.sin(u)+a*np.sin(2*u+.4)+rng.normal(0,.03,len(u))
                x[4800:6000] = rng.normal(0,1,1200)
                yield f'{kind}_{p}_{seed}', x
        t = np.arange(4800)
        yield f'speed_120_{seed}', np.sin(2*np.pi*(np.minimum(t,2400)/120+
            np.maximum(t-2400,0)/156+.37*seed))+rng.normal(0,.03,len(t))
        yield f'white_0_{seed}', rng.normal(size=len(t))
        yield f'walk_0_{seed}', np.cumsum(rng.normal(size=len(t)))
    groups = set()
    for row in csv.DictReader(open('cohort.csv')):
        assert row['E'] == '1'
        if row['group'] in groups or int(row['train_end']) < 4800:
            continue
        groups.add(row['group'])
        sid = row['id']
        key = hashlib.sha256(sid.encode()).hexdigest()
        with np.load(v.SRC/f'core/S4_BENCH/data/series/{key[:24]}.npz') as f:
            assert f['id'].item() == sid
            yield 'real_0_'+key, f['x'].reshape(-1)[:4800].astype(float)
        if len(groups) == 4:
            return


def paired(seed, offset, noise):
    rng = np.random.default_rng(seed+2300)
    t = np.arange(144*240)-offset
    state, pos = divmod(t,240)
    phase = pos/240
    eps = rng.normal(0,noise,len(t))

    def draw(s, u):
        return np.sin(2*np.pi*(1+s%3)*u)+eps

    x = draw(state,phase)
    cut = 120*240
    a = cut+12*240
    swapped = x.copy()
    swapped[a:a+480] = x[a:a+480].reshape(2,240)[::-1].ravel()
    rot = x.copy()
    rot[cut:] = np.roll(x[cut:],-240)
    jitter = draw(state,phase+rng.uniform(-.015,.015,145)[state+1]*(t>=cut))
    bad = draw(state+(t>=a),phase)
    assert np.array_equal(np.where(np.diff((state+(t>=a))%3)%3==2)[0]+1,[a+offset])
    variants = [x, swapped, rot, jitter, bad]
    assert all(np.array_equal(y[:cut],x[:cut]) for y in variants)
    return np.concatenate([x[:cut]]+[v.prefix_normalize(y,cut) [cut:] for y in variants])


def save(name, z, s):
    path = Path(name+'.npz')
    meta = path.with_suffix('.json')
    fingerprint = hashlib.sha256(z.tobytes()+s.tobytes()+code.encode()).hexdigest()
    if meta.exists():
        old = json.loads(meta.read_text())
        assert old['fingerprint'] == fingerprint and old['sha'] == sha(path)
        return old
    start = time.monotonic()
    col = columns(z,s)
    assert np.isfinite(col).all()
    left = s[:,None]+16*np.arange(15)
    np.savez(path, col=col, start=s, left=left, right=left+16, ready=s+239)
    record = dict(name=name, fingerprint=fingerprint, sha=sha(path), n=len(s),
                  seconds=time.monotonic()-start, bytes=path.stat().st_size,
                  gpu=torch.cuda.max_memory_allocated(), rss=resource.getrusage(0).ru_maxrss)
    meta.write_text(json.dumps(record))
    print(name,record['seconds'])
    return record


if __name__ == '__main__':
    code = ''.join(sha(p) for p in [__file__,'cohort.csv','run.sh',v.__file__,v.s4.__file__])
    model = load()
    captured = []
    model.model.visual.transformer.resblocks[5].register_forward_hook(
        lambda m,i,o: captured.append(o.detach()))
    records = []
    for name,x in signals():
        s = np.r_[np.arange(0,len(x)-239,60),np.arange(7,4800-239,60)]
        records.append(save(name,v.prefix_normalize(x,4800),s))
    for offset in [0,53]:
        for noise in [.03,.12]:
            for seed in range(12):
                z = paired(seed,offset,noise)
                z[:28800] = v.prefix_normalize(z[:28800],28800)
                records.append(save(f'pair_{offset}_{noise}_{seed}',z,np.arange(0,len(z),240)))
    Path('index.json').write_text(json.dumps(dict(code=code,records=records),indent=1))
