"""Frozen-checkpoint inference: CPU, FP32, batch 1, single thread, eval mode."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import torch
from safetensors.torch import load_file

import models
import nf


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load(model_name, path, static=None):
    torch.manual_seed(0)  # construction draws are overwritten by the checkpoint
    m = models.build("N4" if model_name == "N4_static" else model_name)
    sd = load_file(str(path))
    m.load_state_dict(sd, strict=True)
    if model_name == "N4_static":
        m.static = torch.as_tensor(np.asarray(static, dtype=np.float32))
    m.eval()
    return m


@torch.inference_mode()
def run(model, x):
    """x: numpy [T,5] or [T,4,5] float32. Returns d, p (float32 numpy) and extras."""
    xt = torch.from_numpy(np.ascontiguousarray(x))[None]
    extra = {}
    if isinstance(model, models.N4) and model.static is None:
        extra["gates"] = model.gates(xt)[0].numpy()
    if isinstance(model, models.N7):
        a, _ = model.attention(xt)
        extra["attention"] = a[0].numpy()
    d, p = model(xt)
    d, p = d[0].numpy(), p[0].numpy()
    if not (np.isfinite(d).all() and np.isfinite(p).all()):
        raise FloatingPointError("nonfinite network output")
    return d, p, extra
