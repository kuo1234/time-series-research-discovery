"""Run on lab2 in the scorer environment; xlib.py is S12_X/A/xlib.py."""
import json
import numpy as np
import torch
import xlib
from probe import (OUT, START, REF, W, HARNESS, T, ROOT, b0, sha, load,
                   draw, encode, cases, tempfile)


@torch.no_grad()
def check():
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    count = 0
    for path in sorted(OUT.glob('[0-5]_*.json')):
        for r in json.loads(path.read_text())['rows']:
            f = OUT/r['file']
            assert f.stat().st_size == r['bytes'] and sha(f) == r['sha']
            with np.load(f) as archive:
                for key, v in r['arms'].items():
                    arm = 'L12patch' if key == 'max' else key
                    mat = archive[arm+'_points'].astype(float)[2400:]
                    windows = np.lib.stride_tricks.sliding_window_view(mat, W)[::60]
                    val = windows.max(1) if key == 'max' else windows.mean(1)
                    assert np.array_equal(val, v['values'])
                    assert archive[arm].shape == (140, 15 if arm.endswith('col') else 225)
                for pair in r['pairs']:
                    for layer, z in pair['layers'].items():
                        g = archive[f"r{pair['start']//60}_{layer}"]
                        assert np.array_equal(g.mean(0), z['col'])
            count += 1
    assert count == 156
    print('archives checked:', count)
    model, preprocess = load()
    name, x, *_ = next(cases(0, 'full'))
    rgb = draw(x, 'full', name, preprocess)
    for i, im in xlib.render(preprocess(x), W, START):
        assert np.array_equal(im, rgb[i:i+len(im)].transpose(0, 3, 1, 2).astype(np.float32)/255)
    native = encode(model, rgb)[-1]
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        f = b0.fit_pcw_official(native, harness_dir=HARNESS, scratch_dir=tmp)
        grids, legal = xlib.knn_unrestricted(f, START, REF, W, b0)
        assert legal.min() == 133
        pts = b0.patch_grids_to_official_points(grids, START, T, HARNESS, device='cuda')
    with np.load(OUT/'0_full_clean.npz') as saved:
        for k, val in [('L12patch', grids), ('L12patch_points', pts)]:
            print(k, 'max_abs_diff', abs(saved[k]-val).max())
            assert np.allclose(saved[k], val, atol=1e-6, rtol=0)


if __name__ == '__main__':
    check()
