"""Read existing private artifacts on kuo; metadata and geometry only, no labels/model/scoring."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '4'
import numpy as np
import torch

torch.set_num_threads(4)
run, source, output = map(Path, sys.argv[1:4])
started = time.monotonic()
spec = importlib.util.spec_from_file_location('fc', source / 'g2_fc_harness.py')
fc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fc)
spec = importlib.util.spec_from_file_location('eu', run / 'VLM4TS/src/evaluation/evaluation_utils.py')
eu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eu)

def metadata(path, digest=False):
    if not path.is_file():
        raise RuntimeError(f'missing required artifact: {path}')
    item = {'path': str(path), 'bytes': path.stat().st_size}
    if digest:
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(block)
        item['sha256'] = h.hexdigest()
    return item

def packed(pool):
    selected = []
    for k in sorted(pool):
        if not selected or k - selected[-1] >= 4:
            selected.append(k)
    return selected

result = {'status': 'RUNNING', 'encodes': 0, 'new_scores': 0, 'labels_read': False,
          'host': os.uname().nodename, 'availability': [], 'p0': []}
try:
    for d, f in fc.SERIES:
        coarse = run / 'VLM4TS/results' / d / f / f'{f}_agg.npy'
        fine = run / ('g1_pilot' if d == 'YAHOOA3' else 'g1_nab') / 'VLM4TS_B/results' / d / f
        result['availability'].append({'dataset': d, 'series': f,
            'coarse': metadata(coarse), 'full_fine': metadata(fine / f'{f}_agg.npy'),
            'fine_render': metadata(fine / f'{f}_line_img.npy')})
    for number in [2, 4, 5, 13, 23]:
        f = f'A3Benchmark-TS{number}'
        root = run / 'g1_pilot/VLM4TS_B/results/YAHOOA3' / f
        coarse = np.load(run / 'VLM4TS/results/YAHOOA3' / f / f'{f}_agg.npy', allow_pickle=False)
        fine = np.load(root / f'{f}_agg.npy', allow_pickle=False)
        for a in [coarse, fine]:
            if a.ndim != 1 or not np.isfinite(a).all():
                raise RuntimeError(f'invalid saved score: {f}, shape={a.shape}')
        # T=1680 is fixed by Phase R A3 data manifest; not inferred from test labels.
        T, n = 1680, 237
        aligned = eu.align_anomaly_vector(coarse, T, 240, 60, 25)
        cand = fc.candidates(aligned, n)
        mem = fc.memory_positions(n, cand)
        near_c = {j for c in cand for j in range(c-3, c+4)}
        near_m = {j for m in mem for j in range(m-3, m+4)}
        pool_c = [j for j in range(n) if j not in near_c]
        pool_cm = [j for j in pool_c if j not in near_m]
        cache_path = run / 'g2_p0_cache' / f'{f}.pt'
        info = metadata(cache_path, digest=True)
        ck = torch.load(cache_path, map_location='cpu', weights_only=True, mmap=True)
        tensors = {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in ck['cache'].items()}
        if set(tensors) != {'large', 'mid', 'patch'} or any(v['shape'][0] != n for v in tensors.values()):
            raise RuntimeError(f'invalid cache shape: {f}')
        if len(cand) != 10 or len(mem) != 12 or set(cand) & set(mem) or any(m in near_c for m in mem):
            raise RuntimeError(f'invalid sealed selection geometry: {f}')
        result['p0'].append({'series': f, 'cache': info, 'tensors': tensors,
            'saved_score_shapes': {'coarse': list(coarse.shape), 'fine': list(fine.shape)},
            'candidate_count': len(cand), 'memory_count': len(mem),
            'memory_pairwise_disjoint_count': len(packed(mem)),
            'candidate_excluded_pool': len(pool_c), 'candidate_memory_excluded_pool': len(pool_cm),
            'disjoint_candidate_excluded': len(packed(pool_c)),
            'disjoint_candidate_memory_excluded': len(packed(pool_cm)),
            'full_grid_disjoint': len(packed(range(n))),
            'hypothetical_rank_resolution_12': 1/13,
            'hypothetical_rank_resolution_disjoint_heldout': 1/(len(packed(pool_cm))+1)})
        del ck
    result['status'] = 'INVENTORY_PASS_NULL_UNVERIFIED'
except Exception as exc:
    result['status'] = 'INVENTORY_TECH_FAIL'
    result['error'] = str(exc)
finally:
    result['wall_seconds'] = time.monotonic()-started
    with output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))
if result['status'] == 'INVENTORY_TECH_FAIL':
    sys.exit(2)
