"""Paired descriptive scores for synth02; no access to traces required."""
import numpy as np

_WIDTHS = (1, 3, 5, 15)
_PRIORITY = np.array([2, 1, 3, 0, 4])  # nearest to hint, then earlier


def _pairs(meta):
    groups = {}
    for i, m in enumerate(meta):
        bucket = groups.setdefault(m['group'], {})
        key = (m['kind'], m['width'])
        if key in bucket:
            raise ValueError('duplicate condition within group')
        bucket[key] = i
    keys = [('none', 0), ('stroke', 0)] + [('inject', w) for w in _WIDTHS]
    if not groups or any(set(g) != set(keys) for g in groups.values()):
        raise ValueError('expected complete matched groups')
    indices = np.array([[g[k] for k in keys] for g in groups.values()])
    centers = np.array([m['center'] for m in meta])[indices]
    hints = np.array([m['seedpos'] for m in meta])[indices]
    if (centers.dtype.kind not in 'iu' or hints.dtype.kind not in 'iu'
            or np.any(centers != centers[:, :1]) or np.any(hints != hints[:, :1])
            or np.any(hints < 2) or np.any(hints > 57)
            or np.any(centers > 59)):
        raise ValueError('invalid or mismatched coordinates')
    target = centers[:, 0].astype(int) - hints[:, 0].astype(int) + 2
    if np.any((target < 0) | (target > 4)):
        raise ValueError('center outside candidate window')
    return indices, target


def _contrast(a, b):
    """One difference per matched background, never one per candidate."""
    d = a - b
    return dict(mean_delta=float(d.mean()), median_delta=float(np.median(d)),
                wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                losses=int((d < 0).sum()))


def evaluate(meta, pred):
    """Score each [N,5] method in input row order; higher is more salient."""
    idx, target = _pairs(meta)
    blind = target == 2
    methods = {}
    for name, values in pred.items():
        a = np.asarray(values)
        if (not isinstance(name, str) or a.shape != (len(meta), 5)
                or a.dtype.kind not in 'iuf' or not np.isfinite(a).all()):
            raise ValueError('expected named finite numeric [N,5] scores')
        scores = a.astype(np.float64)[idx]
        peak = scores.max(axis=2)
        choice = _PRIORITY[scores[:, :, _PRIORITY].argmax(axis=2)]
        hit = choice == target[:, None]
        clean, stroke, spike = peak[:, 0], peak[:, 1], peak[:, 2]
        widths = {}
        for j, w in enumerate(_WIDTHS, 2):
            h = hit[:, j].astype(int)
            row = dict(exact=float(h.mean()), mean_max=float(peak[:, j].mean()),
                       exact_vs_blind=_contrast(h, blind),
                       exact_vs_none=_contrast(h, hit[:, 0]),
                       max_vs_none=_contrast(peak[:, j], clean),
                       max_vs_stroke=_contrast(peak[:, j], stroke))
            if w != 1:
                row['max_vs_spike'] = _contrast(peak[:, j], spike)
            widths[str(w)] = row
        methods[name] = dict(
            none=dict(mean_max=float(clean.mean()), anchor_rate=float(hit[:, 0].mean())),
            stroke=dict(mean_max=float(stroke.mean()), anchor_rate=float(hit[:, 1].mean()),
                        max_vs_none=_contrast(stroke, clean)),
            widths=widths)
    return dict(n_groups=len(idx), center_blind_exact=float(blind.mean()), methods=methods)
