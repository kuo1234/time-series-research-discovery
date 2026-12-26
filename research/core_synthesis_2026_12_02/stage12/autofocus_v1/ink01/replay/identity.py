"""Float64 test of the column readout; no label, training, encoder run, or weight export."""
import os, hashlib, json
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
import numpy as np
from safetensors import safe_open
model = Path('../clip.safetensors')
h = hashlib.sha256()
with model.open('rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
        h.update(chunk)
assert h.hexdigest() == 'f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840'
with safe_open(str(model), framework='numpy') as f:
    key, = [k for k in f.keys() if k.endswith('visual.conv1.weight')]
    W = f.get_tensor(key)
    assert W.shape == (896, 3, 16, 16)
H = np.tile(np.eye(16), (16, 1))
X = np.random.default_rng(17).random((1024, 256))
X[:2] = [np.zeros(256), np.ones(256)]
ans = {}
for label, T in [('pretrained', W), ('gaussian', (np.random.default_rng(4218402).normal(size=W.shape) / np.sqrt(768)).astype('f'))]:
    G = T.astype(float).sum(1).reshape(896, 256)
    D, _, rank, s = np.linalg.lstsq(G.T, H, rcond=1e-09)
    assert rank == 256
    rec = (np.ones(256) @ G.T - X @ G.T) @ D
    truth = (1 - X).reshape(-1, 16, 16).sum(1)
    a = float(np.max(abs(G.T @ D - H)))
    b = float(np.max(abs(rec - truth)))
    assert a < 1e-06 and b < 1e-06
    ans[label] = dict(rank=int(rank), condition=float(s[0] / s[-1]), operator_residual=a, patch_max_error=b)
print(json.dumps(ans))
