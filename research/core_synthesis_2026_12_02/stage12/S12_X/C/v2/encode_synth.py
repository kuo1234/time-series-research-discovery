"""GPU: encode v2 synthetic cycles (k=1,3,5). Stores row-mean column features only."""
import hashlib, json, os, resource, time
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from encode import render, root  # v1 renderer (S12_PERIOD drawing, explicit ends)
from synth import samples

FRACTION = .15
here = Path(__file__).resolve().parent
cache = here/'cache'


def main():
    import torch, encode_s7_tokens as enc
    enc.MEMORY_FRACTION = FRACTION
    torch.cuda.set_per_process_memory_fraction(FRACTION)
    args = SimpleNamespace(harness_dir=root/'S7/code', upstream_src=root/'S4_BENCH/code/upstream/src',
        expected_commit='0be0fc5',
        weights=Path.home()/'.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt')
    _, _, _, model, _, _, commit, sha, _ = enc.load_encoder(args)
    os.chdir(here)  # upstream import chdirs
    cache.mkdir(exist_ok=True)
    for name, x, y, cut, p, e, kind, labels, ev in samples():
        z = (x-x[:cut].min())/(np.ptp(x[:cut]) or 1)
        digest = hashlib.sha256(z.tobytes()+e.tobytes()).hexdigest()
        for k in (1, 3, 5):
            path = cache/f'{name}_{k}.npy'
            meta = path.with_suffix('.json')
            if meta.exists() and path.exists():
                assert json.loads(meta.read_text())['digest'] == digest
                continue
            t, cpu = time.perf_counter(), time.process_time()
            torch.cuda.reset_peak_memory_stats()
            out = np.empty((len(e)-k, 15, 896), np.float32)
            images = render(z, e, k)
            gpu = 0.
            for i in range(0, len(out), 32):
                batch = torch.from_numpy(np.stack(list(islice(images, 32)))).cuda()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                with torch.no_grad():
                    patch = model.encode_image(batch, 16, use_mask=False)[2]
                b.record()
                out[i:i+len(batch)] = patch.reshape(-1, 15, 15, 896).float().mean(1).cpu().numpy()
                gpu += a.elapsed_time(b)/1000
            np.save(path, out)
            meta.write_text(json.dumps(dict(digest=digest, commit=commit, weights=sha, views=len(out),
                starts=e[:-k].tolist(), W=(e[k:]-e[:-k]).tolist(), S=np.diff(e[:-k]).tolist(),
                publish=(e[k:]-1).tolist(), seconds=time.perf_counter()-t, cpu=time.process_time()-cpu,
                gpu_s=gpu, peak_gpu=torch.cuda.max_memory_allocated(), fraction=FRACTION,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, feature='row_mean_fp32')))
        print('encoded', name, flush=True)


if __name__ == '__main__':
    main()
