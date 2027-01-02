"""In-memory adapter for trusted, anonymous staging. Never opens a seal or an archive."""
import hashlib
import json
import re

import numpy as np
import cf13
from d13_gate import select


def validate(targets):
    if (set(targets) != {'short', 'long', 'bands', 'outside'} or
            len(targets['short']) > 25 or len(targets['outside']) > 5 or
            not len(targets['long']) == len(targets['bands']) <= 5):
        raise ValueError('blind target schema')


def blind_batch(raw, external_pin):
    """For trusted staging only. Mirror seal13 smoke order; never select on a response."""
    if hashlib.sha256(raw).hexdigest() != external_pin:
        raise ValueError('seal digest')
    seal = json.loads(raw)
    files = seal['files']
    if (len(files) != 396 or seal['replay'] != 396 or
            not all(re.fullmatch('[a-f0-9]{32}', k) for k in files)):
        raise ValueError('expected complete blind seal')
    chosen = {k: files[k]['meta']['targets'] for k in sorted(files)[:4]}
    for targets in chosen.values():
        validate(targets)
    return chosen


def pair_views(images, starts, width, boxes, targets):
    """Return private (grid index, column, donors) or refusal, in the sealed order."""
    validate(targets)
    starts = np.asarray(starts)
    if (width not in (60, 240) or starts.ndim != 1 or starts.dtype.kind not in 'iu'
            or images.shape != (len(starts), 240, 240) or images.dtype != np.float32
            or len(starts) and (starts[0] != 0 or np.any(starts[1:] <= starts[:-1])
                                or np.any(np.diff(starts[:-1]) != 60)
                                or len(starts) > 1 and starts[-1]-starts[-2] > 60)):
        raise ValueError('blind view grid')
    points = targets['short' if width == 60 else 'long']
    result = []
    for j, p in enumerate(points):
        band = targets['bands'][j] if width == 240 else None
        view = select(starts, p, width, band)
        if view is None:
            result.append('missing_view')
            continue
        i, col = view
        ds = cf13.donors(images, starts, i, col, width, boxes)
        result.append((i, col, tuple(ds)) if ds else 'missing_pair')
    return result
