"""CPU-only Phase 0 plot-overlay grouping and raster smoke utilities."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CANVAS = 224
ARMS = ('SEP_C', 'OVERLAY_SIM_G', 'OVERLAY_RANDOM_G', 'REP_G', 'MEAN_G')
PALETTE = ('#1565c0', '#c62828', '#2e7d32', '#6a1b9a', '#ef6c00', '#00838f', '#4e342e', '#ad1457')


def _array(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] < 1 or not np.isfinite(a).all():
        raise ValueError('series must be a finite 2D [time, channel] array with at least two rows')
    return a


def _rank(x):
    """Average ranks preserve ties; a constant series stays constant."""
    x = np.asarray(x)
    order = np.argsort(x, kind='stable')
    sorted_x = x[order]
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2
        i = j
    return ranks


def group_channels(train, units, sample_rates, max_group_size=4, min_rank_rho=0.8):
    """Greedy deterministic average-rank-correlation groups fit on normal data only."""
    x = _array(train)
    c = x.shape[1]
    if c > len(PALETTE):
        raise ValueError(f'Phase 0 renderer supports at most {len(PALETTE)} palette channels')
    if len(units) != c or len(sample_rates) != c or max_group_size < 1:
        raise ValueError('channel metadata lengths and positive max_group_size must match')
    if any(not isinstance(unit, str) or not unit.strip() for unit in units):
        raise ValueError('each channel needs a non-empty unit tag')
    if any(not np.isfinite(rate) or rate <= 0 for rate in sample_rates):
        raise ValueError('each channel needs a finite positive sample rate')
    ranks = np.column_stack([_rank(x[:, i]) for i in range(c)])
    corr = np.zeros((c, c), dtype=float)
    for i in range(c):
        for j in range(c):
            if np.std(ranks[:, i]) and np.std(ranks[:, j]):
                corr[i, j] = np.corrcoef(ranks[:, i], ranks[:, j])[0, 1]
    if not -1 <= min_rank_rho <= 1:
        raise ValueError('min_rank_rho must be in [-1, 1]')
    groups = []
    remaining = set(range(c))
    while remaining:
        seed = min(remaining)
        compatible = [j for j in remaining if units[j] == units[seed] and sample_rates[j] == sample_rates[seed]]
        group = [seed]
        candidates = sorted((j for j in compatible if j != seed), key=lambda j: (-corr[seed, j], j))
        for j in candidates:
            if len(group) >= max_group_size:
                break
            if all(corr[j, member] >= min_rank_rho for member in group):
                group.append(j)
        groups.append(group)
        remaining.difference_update(group)
    return groups


def random_groups(groups, seed=0, strata=None):
    """Random fixed-seed partition preserving the similarity arm's group sizes."""
    channels = sorted(i for g in groups for i in g)
    if len(channels) != len(set(channels)):
        raise ValueError('groups must partition unique channels')
    strata = strata or {i: 'all' for i in channels}
    rng = np.random.default_rng(seed)
    out = [None] * len(groups)
    by_tag = {}
    for gi, group in enumerate(groups):
        by_tag.setdefault(strata[group[0]], []).append(gi)
    for tag, indices in by_tag.items():
        members = sorted(i for gi in indices for i in groups[gi])
        shuffled = rng.permutation(members).tolist()
        pos = 0
        for gi in indices:
            out[gi] = shuffled[pos:pos + len(groups[gi])]
            pos += len(groups[gi])
    return out


def fit(train, units, sample_rates, max_group_size=4, seed=0):
    x = _array(train)
    groups = group_channels(x, units, sample_rates, max_group_size, min_rank_rho=.8)
    strata = {i: (units[i], sample_rates[i]) for i in range(x.shape[1])}
    lo, hi = x.min(axis=0), x.max(axis=0)
    return {'groups': groups, 'random_groups': random_groups(groups, seed, strata),
            'scaler': {'min': lo.tolist(), 'max': hi.tolist()},
            'units': list(units), 'sample_rates': list(sample_rates),
            'seed': seed, 'max_group_size': max_group_size, 'min_rank_rho': .8, 'grouping': 'greedy complete-link average-rank correlation',
            'train_sha256': hashlib.sha256(x.tobytes()).hexdigest(),
            'channel_sha256': [hashlib.sha256(x[:, i].tobytes()).hexdigest() for i in range(x.shape[1])]}


def render_series(data, groups, scaler, colors=None, alpha=0.55, antialias=1,
                  color_indices=None, return_metadata=False):
    """Draw fixed fit-scaled viewport [-.5, 1.5]; return explicit clipping counts."""
    x = _array(data)
    colors = colors or list(PALETTE)
    color_indices = color_indices or list(range(x.shape[1]))
    if (len(color_indices) != x.shape[1] or any(i < 0 or i >= len(colors) for i in color_indices)
            or not 0 <= alpha <= 1 or antialias not in (1, 2, 4)):
        raise ValueError('palette must cover all channel color IDs; alpha/antialias settings must be valid')
    scale = antialias
    image = Image.new('RGB', (CANVAS * scale, CANVAS * scale), 'white')
    draw = ImageDraw.Draw(image, 'RGBA')
    lo, hi = np.asarray(scaler['min']), np.asarray(scaler['max'])
    if len(lo) != x.shape[1] or len(hi) != x.shape[1]:
        raise ValueError('scaler channel count mismatch')
    span = np.where(hi != lo, hi - lo, 1.0)
    normalized = (x - lo) / span
    outside_by_channel = ((normalized < -.5) | (normalized > 1.5)).sum(axis=0).astype(int).tolist()
    outside = sum(outside_by_channel)
    normalized = np.clip(normalized, -.5, 1.5)
    n_groups = len(groups)
    for gi, group in enumerate(groups):
        top, bottom = gi * CANVAS / n_groups, (gi + 1) * CANVAS / n_groups
        pad = min(2, (bottom - top) / 5)
        for ci in group:
            points = []
            for ti, val in enumerate(normalized[:, ci]):
                px = round(ti * (CANVAS - 1) / (len(x) - 1) * scale)
                y = bottom - pad - ((val + .5) / 2) * (bottom - top - 2 * pad)
                py = round(np.clip(y, top + .5 / scale, bottom - .5 / scale) * scale)
                points.append((px, py))
            color = Image.new('RGBA', (1, 1), colors[color_indices[ci]])
            rgba = color.getpixel((0, 0))[:3] + (round(alpha * 255),)
            draw.line(points, fill=rgba, width=scale)
    if scale != 1:
        image = image.resize((CANVAS, CANVAS), Image.Resampling.LANCZOS)
    if return_metadata:
        return image, {'outside_fit_viewport_values': outside,
                       'outside_fit_viewport_by_channel': outside_by_channel,
                       'clipping': 'values outside viewport are clamped to subplot boundary and counted',
                       'viewport': [-.5, 1.5], 'alpha': alpha,
                       'palette': list(colors), 'color_indices': list(color_indices),
                       'antialias': antialias, 'line_width_px': 1}
    return image




def render_arms(data, fitted, labels=None):
    """Render evaluation data with grouping/scaling frozen from fit()."""
    x = _array(data)
    if x.shape[1] != len(fitted['scaler']['min']):
        raise ValueError('data channel count mismatch')
    labels = labels or [f'channel_{i}' for i in range(x.shape[1])]
    if len(labels) != x.shape[1]:
        raise ValueError('label channel count mismatch')
    groups = fitted['groups']
    reps = [g[0] for g in groups]
    lo, hi = np.asarray(fitted['scaler']['min']), np.asarray(fitted['scaler']['max'])
    span = np.where(hi != lo, hi - lo, 1.0)
    fit_scaled = (x - lo) / span
    mean_x = np.column_stack([fit_scaled[:, g].mean(axis=1) for g in groups])
    mean_scale = {'min': [0.] * len(groups), 'max': [1.] * len(groups)}
    specs = {'SEP_C': ([[i] for i in range(x.shape[1])], x, fitted['scaler'], list(range(x.shape[1]))),
             'OVERLAY_SIM_G': (groups, x, fitted['scaler'], list(range(x.shape[1]))),
             'OVERLAY_RANDOM_G': (fitted['random_groups'], x, fitted['scaler'], list(range(x.shape[1]))),
             'REP_G': ([[i] for i in reps], x, fitted['scaler'], list(range(x.shape[1]))),
             'MEAN_G': ([[i] for i in range(len(groups))], mean_x, mean_scale, reps)}
    data_sha = hashlib.sha256(x.tobytes()).hexdigest()
    out = {}
    for name, (gs, render_data, scaler, color_ids) in specs.items():
        start = time.perf_counter()
        image, render_meta = render_series(render_data, gs, scaler, color_indices=color_ids, return_metadata=True)
        provenance = []
        for gi, group in enumerate(gs):
            for ci in group:
                source_group = groups[gi] if name == 'MEAN_G' else None
                provenance.append({'channel': ci, 'label': f'mean({source_group})' if source_group else labels[ci],
                                   'group': gi, 'representative_channel': reps[gi] if name in ('REP_G', 'MEAN_G') else None,
                                   'contributors': source_group or [ci]})
        out[name] = {'image': image, 'groups': gs, 'provenance': provenance,
                     'omitted_channels': [i for i in range(x.shape[1]) if name == 'REP_G' and i not in reps],
                     'lossy': name in ('REP_G', 'MEAN_G'), 'scaler': scaler,
                     'source_sha256': data_sha, 'channel_sha256': [hashlib.sha256(x[:, i].tobytes()).hexdigest() for i in range(x.shape[1])],
                     'render_config': {**render_meta, 'group_order': gs, 'similarity_groups': groups,
                                       'random_groups': fitted['random_groups'], 'representative_channels': reps,
                                       'fit_source_sha256': fitted['train_sha256'],
                                       'fit_channel_sha256': fitted['channel_sha256'],
                                       'scaler_sha256': hashlib.sha256(json.dumps(scaler, sort_keys=True).encode()).hexdigest()},
                     'render_seconds_cpu_only': time.perf_counter() - start}
    return out


def _delta(a, b):
    aa, bb = np.asarray(a, dtype=np.int16), np.asarray(b, dtype=np.int16)
    diff = np.any(aa != bb, axis=2)
    patches = sum(bool(diff[y:y + 16, x:x + 16].any()) for y in range(0, 224, 16) for x in range(0, 224, 16))
    return {'changed_pixels': int(diff.sum()), 'changed_16x16_patches': int(patches)}


def smoke(outdir):
    """Write five-arm synthetic PNGs and arm-wise pixel/patch comparisons."""
    root = Path(outdir)
    root.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, 8 * np.pi, 128)
    train = np.column_stack([np.sin(t + i * .01) + .01 * i * np.cos((i + 2) * t) for i in range(4)] +
                            [np.cos(t + i * .01) + .01 * i * np.sin((i + 2) * t) for i in range(4)])
    fitted = fit(train, ['u'] * 8, [1] * 8, max_group_size=2, seed=17)
    baseline = render_arms(train, fitted)
    summary = {'scope': 'synthetic CPU renderer mechanism only; no TSAD/model/E2E cost claim',
               'environment': {'python': __import__('sys').version, 'numpy': np.__version__, 'pillow': __import__('PIL').__version__},
               'input_shape': list(train.shape), 'canvas_px': [CANVAS, CANVAS],
               'renderer_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'fit_config': fitted, 'fit_train_sha256': fitted['train_sha256'],
               'group_config_sha256': hashlib.sha256(json.dumps(fitted, sort_keys=True).encode()).hexdigest(),
               'arms': {}, 'scenarios': {}}
    for arm, result in baseline.items():
        result['image'].save(root / f'{arm}.png')
        summary['arms'][arm] = {'groups': result['groups'], 'lossy': result['lossy'],
                                'provenance': result['provenance'], 'render_config': result['render_config'],
                                'source_sha256': result['source_sha256'], 'channel_sha256': result['channel_sha256'],
                                'render_seconds_cpu_only': result['render_seconds_cpu_only']}
    variants = {}
    spike = train.copy(); spike[64:68, 1] += 2
    variants['spike'] = spike
    step = train.copy(); step[70:78, 1] += .75
    variants['step'] = step
    lag = train.copy(); lag[:, 1] = np.sin(t - .4)
    variants['phase_lag'] = lag
    # Preserve G=4 and all size-two groups while crossing sine/cosine families.
    dissimilar = dict(fitted)
    dissimilar['groups'] = [[0, 4], [1, 5], [2, 6], [3, 7]]
    dissimilar['random_groups'] = dissimilar['groups']
    misgroup_normal = render_arms(train, dissimilar)
    summary['misgroup_layout_normal_vs_similarity_layout_normal'] = {
        arm: _delta(baseline[arm]['image'], misgroup_normal[arm]['image']) for arm in ARMS}
    misgroup_anomaly = render_arms(spike, dissimilar)
    variants['dissimilar_misgroup_spike'] = (spike, dissimilar, misgroup_normal)
    for key, data in variants.items():
        if isinstance(data, tuple):
            values, fitted_for_variant, normal_reference = data
        else:
            values, fitted_for_variant, normal_reference = data, fitted, baseline
        rendered = render_arms(values, fitted_for_variant)
        summary['scenarios'][key] = {}
        for arm, result in rendered.items():
            summary['scenarios'][key][arm] = {
                'normal_vs_variant': _delta(normal_reference[arm]['image'], result['image']),
                'source_sha256': result['source_sha256'], 'channel_sha256': result['channel_sha256'],
                'outside_fit_viewport': result['render_config']['outside_fit_viewport_values'],
                'render_config': result['render_config']}
            result['image'].save(root / f'scenario_{key}_{arm}.png')
    control = train[:, :2].copy(); control[:, 1] = control[:, 0]
    scale = {'min': [float(control.min())] * 2, 'max': [float(control.max())] * 2}
    single = render_series(control[:, :1], [[0]], {'min': [scale['min'][0]], 'max': [scale['max'][0]]}, colors=['black'], alpha=1)
    over = render_series(control, [[0, 1]], scale, colors=['black', 'black'], alpha=1)
    summary['exact_overlap_same_color_opaque'] = {'single_vs_overlay': _delta(single, over)}
    controls = {}
    for key, kwargs in [('color', {'colors': ['black', 'red'], 'alpha': 1, 'antialias': 1}),
                        ('alpha', {'colors': ['black', 'black'], 'alpha': .55, 'antialias': 1}),
                        ('antialias', {'colors': ['black', 'black'], 'alpha': 1, 'antialias': 2})]:
        variant = render_series(control, [[0, 1]], scale, colors=['black', 'black'], alpha=1, antialias=1)
        changed = render_series(control, [[0, 1]], scale, **kwargs)
        controls[key] = _delta(variant, changed)
    summary['nuisance_controls'] = controls
    (root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', type=Path, required=True, help='output directory for CPU-only synthetic smoke')
    args = parser.parse_args()
    print(json.dumps(smoke(args.smoke), indent=2))
