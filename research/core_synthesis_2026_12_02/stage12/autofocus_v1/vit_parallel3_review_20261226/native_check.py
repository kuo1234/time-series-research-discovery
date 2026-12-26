"""Test the checked-out shortcut against the hash-pinned upstream. No released private scores."""

from hashlib import sha256
from pathlib import Path
from types import ModuleType
import inspect
import numpy as np
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.evaluation.basic_metrics import basic_metricor

if not __debug__:
    raise RuntimeError("Assertions required")
for fn, digest in [
    (get_metrics, "13957d15d3ebb2b743a4bebfa3a68af31e82a58ecc568557b4081ad90e38094d"),
    (basic_metricor, "1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707"),
]:
    assert sha256(Path(inspect.getfile(fn)).read_bytes()).hexdigest() == digest
path = Path(__file__).resolve().parents[1] / "vit_parallel3/code/fastvus.py"
src = path.read_bytes()
assert sha256(src).hexdigest() == "73898e1ccace3e8c12109b8f59ff87dff1d6fc35d2a69f89ff201dd0c39eee4d"
fast = ModuleType("fast")
exec(compile(src, str(path), "exec"), fast.__dict__)
rng = np.random.default_rng(8402)
errors = []
for n in (83, 317, 707):
    for kind in ("constant", "quantized", "continuous", "perfect", "inverted"):
        w = 11
        y = np.zeros(n, dtype=int)
        y[[0, 13, 16, 17, n - 1]] = 1
        y[n // 3 : 2 * n // 3] = 1
        x = {
            "constant": np.zeros(n),
            "quantized": rng.integers(0, 5, n),
            "continuous": rng.normal(size=n),
            "perfect": y,
            "inverted": 1 - y,
        }[kind].astype(float)
        z = (x - x.min()) / np.ptp(x) if np.ptp(x) else np.zeros_like(x)
        for k in [250, n]:
            opt = basic_metricor().RangeAUC_volume_opt(y.copy(), z, w, thre=k)[-1]
            errors.append(abs(opt - fast.vus_pr(z, y, w, k)))
            if k == 250 and kind in ("quantized", "continuous"):
                native = get_metrics(z, y.copy(), slidingWindow=w, pred=None, version="opt", thre=k)
                errors.append(abs(native["VUS-PR"] - opt))
assert np.isfinite(errors).all() and max(errors) < 1e-9
print("15 fixtures, 30 opt and 6 get_metrics comparisons, max error", max(errors))
