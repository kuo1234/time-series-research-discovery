"""NIGHT13 D: synthetic-only preflight. No path to CPU scores or identity data."""
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import cf13

PINS = {
    'cf13.py': 'ff28b518ad172f779d9ceb2b1bf200d2e082e9da8e76f415c6151347fd9f9fc2',
    'clip.safetensors': 'f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840',
    'eng.py': 'e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee',
    'frame.npy': '276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9',
}
TOL = 1e-6


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def select(starts, p, width, band=None):
    valid = [i for i, a in enumerate(starts) if a <= p < a+width]
    if not valid:
        return None
    i = valid[0] if width == 60 else min(
        valid, key=lambda j: (abs(2*(p-starts[j])-width+1), starts[j]))
    a = int(starts[i])
    if band is not None and not a <= band[0] <= p < band[1] <= a+width:
        return None
    return i, cf13.column(p-a, width)


def arms(curves, targets, short, long, sham_s, sham_l):
    """Caller supplies only blind increments and two-donor sham strengths (None on refusal)."""
    rng = np.random.default_rng(13)

    def controls(flags, scores):
        assert len(flags) == len(scores)
        k = sum(flags)
        paired = [i for i, s in enumerate(scores) if s is not None]
        assert all(not flags[i] or i in paired for i in range(len(flags)))
        ranked = sorted(paired, key=lambda i: -scores[i])[:k]
        sampled = rng.permutation(paired)[:k]
        return [[True]*len(flags), flags, [i in sampled for i in range(len(flags))],
                [i in ranked for i in range(len(flags))]]

    s, l = controls(short, sham_s), controls(long, sham_l)
    modes = dict(ALL=(0, 0), CF=(1, 1), S=(1, 0), L=(0, 1), RANDOM=(2, 2), SHAM=(3, 3))
    return {'D_'+name: cf13.apply(curves, targets, s[i], l[j], targets['bands'])
            for name, (i, j) in modes.items()}


def separates(rates):
    return min(rates['single'], rates['double']) > max(rates['seam'], rates['regular'])


def gpu_idle():
    def query(spec):
        return subprocess.check_output(['nvidia-smi', '-i', '0', '--query-'+spec,
                                        '--format=csv,noheader,nounits'], text=True).strip()
    processes = query('compute-apps=pid').splitlines()
    if any(p != str(os.getpid()) for p in processes):
        return False
    return bool(processes) or int(query('gpu=utilization.gpu')) == 0


def setup(device):
    assert __debug__ and device in ('cpu', 'cuda')
    assert all(os.environ[k] == '1' for k in
               ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'))
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ('0' if device == 'cuda' else '')
    assert device != 'cuda' or gpu_idle()
    root, = Path.home().glob('second-look-*/phase3070')
    engine = root/'code'/'eng.py'
    weights = root/'clip.safetensors'
    for f in [Path(cf13.__file__), weights, engine, engine.with_name('frame.npy')]:
        assert sha(f) == PINS[f.name], f.name
    import torch
    import open_clip
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(13)
    spec = importlib.util.spec_from_file_location('eng', engine)
    eng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if device == 'cuda':
        assert gpu_idle()
        torch.cuda.set_per_process_memory_fraction(.05)
        assert torch.cuda.mem_get_info()[0] > 5*1024**3
    net = open_clip.create_model('ViT-B-16-plus-240', pretrained=str(weights),
                                 device=device, precision='fp32').eval().requires_grad_(False)
    assert all(p.dtype == torch.float32 for p in net.parameters())
    net.visual.output_tokens = True
    hidden = {}
    blocks = net.visual.transformer.resblocks
    assert len(blocks) == 12
    for layer in (4, 8, 12):
        blocks[layer-1].register_forward_hook(
            lambda m, x, y, i=layer: hidden.__setitem__(i, y.detach()))

    def encode(images):
        assert images.shape == (8, 240, 240) and torch.is_inference_mode_enabled()
        net.encode_image(images[:, None].expand(-1, 3, -1, -1))
        result = []
        for layer in (4, 8, 12):
            h = hidden.pop(layer)
            if h.shape[0] == 226:
                h = h.transpose(0, 1)
            assert h.shape == (8, 226, 896)
            result.append(torch.nn.functional.normalize(h[:, 1:], dim=-1).reshape(8, 15, 15, 896))
        return result
    return eng, encode


def signals():
    """Matched positive/negative polarity. Regular pulses recur every 83 samples."""
    t = np.arange(1200)
    p = 629
    base = .5 + .062*np.sin(2*np.pi*t/60) + .018*np.cos(2*np.pi*t/15)
    for sign in (1, -1):
        short = (p, p+1)
        step = (p-40, p+41)
        plateau = base + sign*.15*(abs(t-p) <= 40)
        mixed = plateau + sign*.24*(t == p)
        # Construct one exact periodic view in FP32, including the zero crossings.
        yield 'no_event', 60, np.tile(base[:60], 20), p, short
        yield 'background', 60, base + sign*.12*(abs(t-p) < 30), p, short
        yield 'regular', 60, base + sign*.30*((t-p) % 83 == 0), p, short
        yield 'seam', 60, base + sign*.20*((p <= t) & (t < p+30)), p, short
        yield 'single', 60, base + sign*.36*(t == p), p, short
        yield 'double', 60, base + sign*.36*((t == p) | (t == p+2)), p, (p, p+3)
        yield 'step', 240, plateau, p, step
        yield 'mixed_short', 60, mixed, p, step
        yield 'mixed_long', 240, mixed, p, step


def trials(eng, device, bill, digest):
    import torch
    for name, width, z, p, band in signals():
        starts = eng.starts_of(len(z), width, 60, tail=True)
        i, col = select(starts, p, width, band if width == 240 else None)
        assert col == min(14, int((p-starts[i])*15/(width-1)))
        windows = z[starts[:, None]+np.arange(width)].astype('f')
        images = eng.raster(torch.from_numpy(windows).to(device)).cpu().numpy()
        digest.update(images.tobytes())
        bill['renders'] += len(images)
        js = cf13.donors(images, starts, i, col, width, [band])
        assert len(js) == 2
        target = torch.from_numpy(images[[i, i]]).to(device)
        donor = torch.from_numpy(images[js]).to(device)
        if name == 'no_event':
            assert torch.equal(target, donor)
        yield name, width, col, target, donor
        if name == 'single':
            yield 'self', width, col, target, target
            same = donor.clone()
            s = slice(16*col, 16*col+16)
            same[:, :, s] = target[:, :, s]
            yield 'same_patch', width, col, target, same


def replay(batch, encode, device, bill):
    import torch
    records = []
    for reverse in (False, True):
        indices = range(len(batch))
        for i in (reversed(indices) if reverse else indices):
            name, width, col, t, d = batch[i]
            if device == 'cuda' and not gpu_idle():
                raise RuntimeError('GPU occupied')
            if reverse:
                t, d = t.flip(0), d.flip(0)
            columns = []

            def capture(images):
                tokens = encode(images)
                bill['images'] += len(images)
                # Restore the original donor order within each TT/DT/TD/DD pair.
                order = [1, 0, 3, 2, 5, 4, 7, 6] if reverse else list(range(8))
                columns.append(torch.stack([h[order, :, col] for h in tokens]).cpu().numpy())
                return tokens

            obs = cf13.paired(t, d, col, capture)
            ok = cf13.accept(obs, 'short' if width == 60 else 'long')
            unchanged = name in ('self', 'no_event', 'same_patch')
            if unchanged:
                assert not ok and not obs['passed'].any()
                assert np.max(abs(obs['real'][..., :2])) <= TOL
            if not reverse:
                records.append(dict(name=name, width=width, ok=ok, obs=obs, columns=columns))
            else:
                rec = records[i]
                rec['error'] = float(np.max(np.abs(np.array(rec.pop('columns'))-columns)))
                rec['effect_error'] = max(float(np.max(abs(obs[key][::-1]-rec['obs'][key])))
                                          for key in ('real', 'sham', 'net'))
                assert rec['ok'] == ok and np.array_equal(obs['passed'][::-1], rec['obs']['passed'])
                assert max(rec['error'], rec['effect_error']) <= TOL
    return records


def restore():
    base = np.arange(16, dtype=float)/16
    curves = dict(PERM=base, C_SHORT=base+.25, C_LONG=base+.5)
    targets = dict(short=[0, 3], long=[3], bands=[[2, 5]])
    off = cf13.apply(curves, targets, [False]*2, [False], targets['bands'])
    on = cf13.apply(curves, targets, [True]*2, [True], targets['bands'])
    expected = base.copy()
    expected[[0, 3]] += .25
    expected[2:5] += .5
    assert np.array_equal(off, base) and np.array_equal(on, expected)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fields, restval='NA', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def report(out, records, bill, receipt):
    common = dict(panel='synthetic', arm='D_CF', reference='D_ALL', policy='two_donors',
                  n=len(records), status=receipt['status'], device=bill['device'])
    omitted = dict(common, panel='blind', n=0, status='NOT_RUN_AWAITING_AUTHORIZATION')
    rows = []
    for name in dict.fromkeys(r['name'] for r in records):
        group = [r for r in records if r['name'] == name]
        for j, layer in enumerate((4, 8, 12)):
            width = group[0]['width']
            row = dict(common, n=len(group), case=name, width=width, layer=layer,
                       used=int((width == 60) == (layer == 4)), matched=len(group),
                       donors=2*len(group), accepted=sum(r['ok'] for r in group),
                       vetoed=sum(not r['ok'] for r in group),
                       replay_max=max(r['error'] for r in group),
                       effect_replay_max=max(r['effect_error'] for r in group))
            for kind in ('real', 'sham', 'net'):
                values = np.concatenate([r['obs'][kind][:, j] for r in group])
                for k, data in enumerate(values.reshape(len(values), -1).T):
                    label = kind if kind == 'net' else kind+'_'+('u', 'v', 'b', 'direction')[k]
                    for stat, fn in [('min', np.min), ('median', np.median), ('max', np.max)]:
                        row[label+'_'+stat] = float(fn(data))
            rows.append(row)
    write_csv(out/'gpu_controls.csv', rows+[omitted])
    write_csv(out/'gpu_cost.csv', [dict(common, **bill), omitted])
    write_csv(out/'phase.csv', [dict(common, arm='D_PHASE', n=0, status='NOT_RUN_GATE_ONLY'),
                                dict(omitted, arm='D_PHASE')])
    receipt['tables'] = {p.name: sha(p) for p in out.glob('*.csv')}
    (out/'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')


def main():
    if not __debug__ or len(sys.argv) != 2 or not sys.argv[1].isidentifier():
        raise SystemExit('require a fresh output directory name and assertions')
    # Linux PR_SET_THP_DISABLE: avoid direct compaction on this shared host.
    # Process-local only; never alter sysfs, the host cache, or peer processes.
    import ctypes
    import signal
    libc = ctypes.CDLL(None)
    assert libc.prctl(41, 1, 0, 0, 0) == 0 and libc.prctl(42, 0, 0, 0, 0) == 1

    def check_pressure(*_):
        usage = resource.getrusage(resource.RUSAGE_SELF)
        if usage.ru_stime > max(6, usage.ru_utime) or usage.ru_maxrss > 3*1024**2:
            raise RuntimeError('stop on kernel stalls or memory budget')

    out = Path(sys.argv[1])
    out.mkdir(mode=0o700)
    device = os.environ['NX_DEV']
    start = time.time()
    bill = dict(device=device, batch=8, renders=0, images=0, cache_hits=0, cpu_slots=1,
                peak_cuda_bytes='NA', clock_mhz='NA')
    receipt = dict(start_utc_s=start, seed=13, pins=PINS, tolerance=TOL, device=device,
                   thp=False, max_rss_mib=3072,
                   real_files=0, blind='NOT_RUN_AWAITING_AUTHORIZATION', phase='NOT_RUN_GATE_ONLY',
                   criterion='min(single,double) > max(regular,seam) on two-donor acceptance rates',
                   code={p: sha(p) for p in ('d13_gate.py', 'test_gate.py', 'run.sh')})
    records = []
    try:
        signal.signal(signal.SIGPROF, check_pressure)
        signal.setitimer(signal.ITIMER_PROF, 2, 2)
        restore()
        eng, encode = setup(device)
        import torch
        from importlib.metadata import version
        receipt['environment'] = dict(python=platform.python_version(), arch=platform.machine(),
                                      numpy=np.__version__, torch=torch.__version__,
                                      open_clip=version('open_clip_torch'), tf32=False, threads=1)
        digest = hashlib.sha256()
        with torch.inference_mode():
            if device == 'cuda':
                bill['clock_mhz'] = subprocess.check_output(
                    ['nvidia-smi', '-i', '0', '--query-gpu=clocks.sm',
                     '--format=csv,noheader,nounits'], text=True).strip()
            batch = list(trials(eng, device, bill, digest))
            receipt['render_sha256'] = digest.hexdigest()
            t = time.monotonic()
            print('READY', device, len(batch), flush=True)
            records = replay(batch, encode, device, bill)
            bill['inference_seconds'] = time.monotonic()-t
            bill['images_per_second'] = bill['images']/bill['inference_seconds']
            if device == 'cuda':
                bill['peak_cuda_bytes'] = torch.cuda.max_memory_allocated()
        rates = {name: float(np.mean([r['ok'] for r in records if r['name'] == name]))
                 for name in ('single', 'double', 'regular', 'seam')}
        receipt.update(rates=rates, reverse_equal=True, restore_equal=True,
                       max_token_error=max(r['error'] for r in records),
                       max_effect_error=max(r['effect_error'] for r in records),
                       status='PASS_SYNTHETIC' if separates(rates) else 'FAIL_DISCRIMINATION')
    except Exception as exc:
        receipt.update(status='STOP_ERROR', error=type(exc).__name__)
        raise
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        receipt['end_utc_s'] = time.time()
        bill['seconds'] = receipt['end_utc_s']-start
        bill['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report(out, records, bill, receipt)
        print(receipt['status'], sha(out/'receipt.json'))
    if not separates(rates):
        raise SystemExit(3)


if __name__ == '__main__':
    main()
