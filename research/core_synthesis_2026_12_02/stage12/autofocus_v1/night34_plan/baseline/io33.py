"""Per-file workers and a receipt reader. Does not own cluster locks or start GPUs."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from experts33 import check



def read(path, keys):
    with np.load(path, allow_pickle=False) as a:
        check(sorted(a.files) == sorted(keys.split()), 'unexpected NPZ keys')
        return {k: a[k] for k in a.files}


def write(path, arrays):
    # Hard-link publication: no partial or replaced result, even with competing writers.
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.link(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def digest(data):
    h = hashlib.sha256()
    for name, a in sorted(data.items()):
        h.update(json.dumps([name, a.dtype.str, a.shape]).encode())
        h.update(a.tobytes(order='C'))
    return h.hexdigest()
