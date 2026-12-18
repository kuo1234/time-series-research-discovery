"""Record actual numerical runtime and the script that writes each result."""
import hashlib
import json
import os
from pathlib import Path
import platform
import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_info


def runtime():
    pools = [p for p in threadpool_info() if p["user_api"] == "blas"]
    if not pools:
        raise RuntimeError("BLAS information unavailable")
    return dict(host=platform.node(), numpy=np.__version__, scipy=scipy.__version__,
                blas=pools, environment={k:os.environ.get(k) for k in (
                    "OPENBLAS_CORETYPE","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS")})


def record(path, arms):
    path = Path(path)
    return dict(entrypoint=path.name, entrypoint_sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                runtime=runtime(), parameters=dict(arms=arms, grid_start="train_end",
                right_edge="60*floor(T/60)", window=240, stride=60, pooling="direct float64 mean",
                tie="early", nms_min_distance=120, budget="ceil(candidates/100)",
                event="any overlap", calibration="SHORT finite prefix median/IQR; B0 fallback",
                mean_weight=.5, short_max=60, p99="strictly greater on normal test points",
                bootstrap_unit="source group", bootstrap_draws=10000, seed=202712161000,
                percentiles=[2.5,97.5]))


if __name__ == "__main__":
    print(json.dumps(runtime(),sort_keys=True,indent=2))
