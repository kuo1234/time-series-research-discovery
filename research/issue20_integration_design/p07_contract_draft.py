"""P07 v2 numerical contract draft: fixtures only, no experiment entry point."""
import numpy as np

VERSION = 'P07_MAD_REJECT_V2'
INPUT_LENGTH, TRIM, OUTPUT_LENGTH = 896, 8, 880
MAX_ABS_Z = 1e6
OPERATORS = ('candidate', 'mean', 'max', 'hardgate', 'fusion_only', 'local_only')


class CustomScaleIneligible(ValueError):
    def __init__(self, reason, audit):
        super().__init__(reason)
        self.reason, self.audit = reason, audit


def _vector(values, name):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or len(a) < 32:
        raise ValueError(f'{name} needs a one-dimensional array, n>=32')
    if not np.isfinite(a).all():
        raise CustomScaleIneligible('NONFINITE_INPUT', {
            'input': name, 'n': len(a), 'nonfinite_count': int((~np.isfinite(a)).sum())})
    return a


def _check_standardized(z, audit):
    finite = bool(np.isfinite(z).all())
    maximum = float(np.max(np.abs(z))) if finite else None
    record = {**audit, 'max_abs_standardized': maximum,
              'standardized_nonfinite_count': int((~np.isfinite(z)).sum())}
    if not finite or maximum > MAX_ABS_Z:
        raise CustomScaleIneligible('STANDARDIZED_MAGNITUDE_INELIGIBLE', record)
    return record


def fit_scale(values):
    x = _vector(values, 'normal_scale_cal')
    with np.errstate(over='ignore', invalid='ignore'):
        median = float(np.median(x))
        mad = float(np.median(np.abs(x - median)))
        q05, q95 = (float(v) for v in np.quantile(x, [.05, .95], method='linear'))
        spread, scale = q95 - q05, 1.4826 * mad
    _, counts = np.unique(x, return_counts=True)
    audit = {'version': VERSION, 'n': len(x), 'median': median, 'mad': mad,
             'q05': q05, 'q95': q95, 'spread': spread, 'scale': scale,
             'unique_count': len(counts), 'unique_fraction': len(counts)/len(x),
             'max_equal_fraction': float(counts.max()/len(x))}
    if not all(np.isfinite(v) for v in (median, mad, q05, q95, spread, scale)):
        invalid = [key for key, value in audit.items()
                   if isinstance(value, (float, np.floating)) and not np.isfinite(value)]
        sanitized = {key: (None if key in invalid else value) for key, value in audit.items()}
        raise CustomScaleIneligible('SCALE_STATISTICS_OVERFLOW', {
            **sanitized, 'nonfinite_statistic_fields': invalid,
            'reject_reason': 'SCALE_STATISTICS_OVERFLOW'})
    bound = max(1e-6, 1e-3 * spread)
    audit['rejection_bound'] = bound
    if scale <= bound:
        raise CustomScaleIneligible('MAD_SCALE_TOO_SMALL', {**audit, 'reject_reason': 'MAD_SCALE_TOO_SMALL'})
    z, numerical_audit = normalize(audit, x)
    return {**audit, **numerical_audit, 'reject_reason': None}


def normalize(fitted, values):
    x = _vector(values, 'branch_values')
    with np.errstate(over='ignore', invalid='ignore'):
        z = (x - fitted['median']) / fitted['scale']
    return z, _check_standardized(z, {'version': VERSION})


def _aligned(local, fusion):
    l, f = _vector(local, 'local'), _vector(fusion, 'fusion')
    if len(l) != INPUT_LENGTH or len(f) != INPUT_LENGTH:
        raise ValueError('Both score streams must have exactly 896 centers')
    return l, f


def prominence(local):
    l = _vector(local, 'normalized_local')
    if len(l) != INPUT_LENGTH:
        raise ValueError('Prominence needs 896 original centers')
    neighbors = np.asarray([np.r_[l[t-8:t], l[t+1:t+9]]
                            for t in range(TRIM, INPUT_LENGTH-TRIM)])
    return np.maximum(0.0, l[TRIM:-TRIM] - np.median(neighbors, axis=1))


def fit_operator_context(local_scale_cal, fusion_scale_cal):
    l, f = _aligned(local_scale_cal, fusion_scale_cal)
    scales = {'local': fit_scale(l[TRIM:-TRIM]), 'fusion': fit_scale(f[TRIM:-TRIM])}
    lz, la = normalize(scales['local'], l)
    _, fa = normalize(scales['fusion'], f)
    cutoff = float(np.quantile(prominence(lz), .95, method='linear'))
    return {'version': VERSION, 'scales': scales, 'hard_cutoff': cutoff,
            'normalization_audit': {'local': la, 'fusion': fa}}


def fuse(local_normalized, fusion_normalized, hard_cutoff):
    l, f = _aligned(local_normalized, fusion_normalized)
    _check_standardized(l, {}); _check_standardized(f, {})
    if not np.isfinite(hard_cutoff) or hard_cutoff < 0:
        raise ValueError('Hard-gate cutoff must be finite and nonnegative')
    d = prominence(l)
    w = 1.0 / (1.0 + d)
    lc, fc = l[TRIM:-TRIM], f[TRIM:-TRIM]
    scores = {'candidate': (1-w)*lc + w*fc, 'mean': .5*lc + .5*fc,
              'max': np.maximum(lc, fc), 'hardgate': np.where(d > hard_cutoff, lc, fc),
              'fusion_only': fc.copy(), 'local_only': lc.copy()}
    assert all(len(v) == OUTPUT_LENGTH and np.isfinite(v).all() for v in scores.values())
    return {'scores': scores, 'D': d, 'w': w}


def score_operators(local_raw, fusion_raw, context):
    l, f = _aligned(local_raw, fusion_raw)
    lz, la = normalize(context['scales']['local'], l)
    fz, fa = normalize(context['scales']['fusion'], f)
    result = fuse(lz, fz, context['hard_cutoff'])
    return {**result, 'normalization_audit': {'local': la, 'fusion': fa}}


def joint_threshold(scores):
    a = _vector(scores, 'joint_alarm_cal')
    if len(a) != OUTPUT_LENGTH:
        raise ValueError('Threshold calibration must use the common 880-point mask')
    return float(np.quantile(a, .99, method='higher'))


def classify_ci(low, high, margin):
    if low is None or high is None or not all(np.isfinite(v) for v in (low, high, margin)) or low > high:
        return 'INCONCLUSIVE'
    if low >= margin:
        return 'PASS'
    if high < margin:
        return 'FAIL'
    return 'INCONCLUSIVE'
