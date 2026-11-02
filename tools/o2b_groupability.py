"""Bounded CPU-only channel groupability and raster visibility audit."""
from __future__ import annotations
import argparse
import csv
import colorsys
from functools import lru_cache
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PALETTE = ('#1565c0', '#c62828', '#2e7d32', '#6a1b9a')
CONFIGS = ((.8, 2), (.8, 4), (.9, 2), (.9, 4))
CANVASES = (224, 168)


def _matrix(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError('expected finite [time, channel] matrix with at least two rows')
    return x


def average_rank_columns(values):
    x = _matrix(values)
    out = np.empty_like(x)
    for col in range(x.shape[1]):
        order = np.argsort(x[:, col], kind='stable')
        sorted_values = x[order, col]
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and sorted_values[j] == sorted_values[i]:
                j += 1
            out[order[i:j], col] = (i + j - 1) / 2
            i = j
    return out


def spearman_matrix(values):
    ranks = average_rank_columns(values)
    centered = ranks - ranks.mean(axis=0)
    norm = np.sqrt(np.sum(centered * centered, axis=0))
    valid = norm > 0
    z = np.zeros_like(centered)
    z[:, valid] = centered[:, valid] / norm[valid]
    # Constant series have zero similarity to every other channel, including themselves.
    return z.T @ z


def fit_groups(values, rho=.8, cap=4, unit_tags=None, sample_rates=None):
    """Greedy deterministic complete-link positive Spearman grouping."""
    x = _matrix(values)
    c = x.shape[1]
    if not 0 <= rho <= 1 or cap < 1:
        raise ValueError('rho must be in [0,1] and cap must be positive')
    unit_tags = list(unit_tags) if unit_tags is not None else [f'unknown:{i}' for i in range(c)]
    sample_rates = list(sample_rates) if sample_rates is not None else [None] * c
    if len(unit_tags) != c or len(sample_rates) != c:
        raise ValueError('unit/rate metadata must match channel count')
    if any(not isinstance(u, str) or not u.strip() for u in unit_tags):
        raise ValueError('every channel needs a non-empty unit tag')
    if any(r is not None and (not np.isfinite(r) or r <= 0) for r in sample_rates):
        raise ValueError('sample rates must be finite and positive')
    corr = spearman_matrix(x)
    constant = np.ptp(x, axis=0) == 0
    remaining = set(range(c))
    result = []
    while remaining:
        seed = min(remaining)
        if constant[seed]:
            result.append([seed]); remaining.remove(seed); continue
        compatible = [j for j in remaining if not constant[j] and sample_rates[seed] is not None
                      and sample_rates[j] is not None and unit_tags[j] == unit_tags[seed]
                      and sample_rates[j] == sample_rates[seed]]
        candidates = sorted((j for j in compatible if j != seed), key=lambda j: (-corr[seed, j], j))
        group = [seed]
        for j in candidates:
            if len(group) == cap:
                break
            if all(corr[j, member] >= rho for member in group):
                group.append(j)
        result.append(group)
        remaining.difference_update(group)
    return result


def _validate_tags(unit_tags, sample_rates, n):
    if len(unit_tags) != n or len(sample_rates) != n:
        raise ValueError('unit/rate metadata must match channel count')
    if any(not isinstance(u, str) or not u.strip() for u in unit_tags):
        raise ValueError('every channel needs a non-empty unit tag')
    if any(r is not None and (not np.isfinite(r) or r <= 0) for r in sample_rates):
        raise ValueError('sample rates must be finite and positive')


def diverse_indices(fit_data, count=50):
    """Fit-only farthest-point proxy: minimize max absolute rho to selected IDs."""
    x = _matrix(fit_data)
    if not 1 <= count <= x.shape[1]:
        raise ValueError('requested proxy count exceeds available channels')
    corr = np.abs(spearman_matrix(x))
    # Constants are not active proxy candidates; fail rather than pad the 50 with them.
    active_ids = [i for i in range(x.shape[1]) if np.ptp(x[:,i]) > 0]
    if count > len(active_ids):
        raise ValueError('not enough non-constant active channels for the requested proxy')
    selected = [active_ids[0]]
    active = set(active_ids[1:])
    while len(selected) < count:
        nxt = min(active, key=lambda i: (float(np.max(corr[i, selected])), i))
        selected.append(nxt); active.remove(nxt)
    return selected


def random_indices(total, count=50, seed=17):
    if not 1 <= count <= total:
        raise ValueError('requested random count exceeds available channels')
    return sorted(np.random.default_rng(seed).choice(total, size=count, replace=False).tolist())


def random_groups(groups, seed=17):
    ids = [i for g in groups for i in g]
    if len(ids) != len(set(ids)):
        raise ValueError('groups must partition unique IDs')
    order = np.random.default_rng(seed).permutation(sorted(ids)).tolist()
    out, pos = [], 0
    for group in groups:
        out.append(order[pos:pos + len(group)]); pos += len(group)
    return out


def pack_groups(groups, max_groups=50):
    """Pack largest whole groups first, ID tie-break; never split or force coverage."""
    ordered = sorted((list(g) for g in groups), key=lambda g: (-len(g), min(g)))
    chosen = ordered[:max_groups]
    ids = sorted(i for g in chosen for i in g)
    return {'groups': chosen, 'channel_ids': ids, 'G': len(chosen), 'covered_channels': len(ids),
            'targets': {str(t): {'achieved': len(ids) >= t,
                                 'groups_needed': next((n for n in range(1, len(ordered)+1)
                                                        if sum(map(len, ordered[:n])) >= t), None)}
                        for t in (50, 60, 80)}}


def fit_scaler(fit_data):
    x = _matrix(fit_data)
    return {'min': x.min(axis=0).tolist(), 'max': x.max(axis=0).tolist(), 'constant_range_fallback': 1.0}


def scale_for_render(values, scaler):
    """Fit-only minmax with constant fallback and a fixed, counted viewport."""
    x = _matrix(values)
    lo, hi = np.asarray(scaler['min']), np.asarray(scaler['max'])
    if x.shape[1] != len(lo):
        raise ValueError('scaler/data channel mismatch')
    span = np.where(hi != lo, hi - lo, scaler.get('constant_range_fallback', 1.0))
    scaled = (x - lo) / span
    outside = int(((scaled < -.5) | (scaled > 1.5)).sum())
    return np.clip(scaled, -.5, 1.5), {'outside_fit_viewport': outside, 'viewport': [-.5, 1.5],
                                        'clipping': 'clamped and counted; fit scaler unchanged'}


def _pair_set(groups):
    return {tuple(sorted((a, b))) for g in groups for i, a in enumerate(g) for b in g[i+1:]}


def _pair_rhos(data, groups):
    corr = spearman_matrix(data)
    return [float(corr[a, b]) for g in groups for i, a in enumerate(g) for b in g[i+1:]]


def group_metrics(fit_data, holdout, groups, rho, holdout_refit=None):
    fit_x, hold_x = _matrix(fit_data), _matrix(holdout)
    fit_rho, held_rho = _pair_rhos(fit_x, groups), _pair_rhos(hold_x, groups)
    scaler = fit_scaler(fit_x)
    lo, hi = np.asarray(scaler['min']), np.asarray(scaler['max'])
    span = np.where(hi != lo, hi-lo, 1.0)
    fit_scaled = (fit_x-lo)/span
    held_scaled = (hold_x-lo)/span
    def mae(values):
        return [float(np.mean(np.abs(values[:, a] - values[:, b]))) for g in groups for i, a in enumerate(g) for b in g[i+1:]]
    all_ids = sorted(i for g in groups for i in g)
    pairs = len(fit_rho)
    rho_drift = [abs(a-b) for a,b in zip(fit_rho, held_rho)]
    jaccard = None
    if holdout_refit is not None:
        a, b = _pair_set(groups), _pair_set(holdout_refit)
        jaccard = len(a & b) / len(a | b) if a | b else 1.0
    return {'G': len(groups), 'C': len(all_ids), 'singleton_count': sum(len(g)==1 for g in groups),
            'singleton_fraction': sum(len(g)==1 for g in groups)/len(groups),
            'within_fit_rho_min': min(fit_rho) if pairs else None,
            'within_holdout_rho_min': min(held_rho) if pairs else None,
            'within_holdout_rho_median': float(np.median(held_rho)) if pairs else None,
            'holdout_fraction_below_fit_threshold': sum(r < rho for r in held_rho)/pairs if pairs else None,
            'within_pair_abs_rho_drift_median': float(np.median(rho_drift)) if pairs else None,
            'within_pair_abs_rho_drift_gt_0_2_fraction': sum(d > .2 for d in rho_drift)/pairs if pairs else None,
            'fit_scaled_within_pair_mae': float(np.mean(mae(fit_scaled))) if pairs else None,
            'holdout_scaled_within_pair_mae': float(np.mean(mae(held_scaled))) if pairs else None,
            'holdout_pairset_jaccard': jaccard, 'pair_count': pairs,
            'group_sizes': [len(g) for g in groups]}


def _patch_stats(diff, patch_size):
    h, w = diff.shape
    full_h, full_w = h // patch_size, w // patch_size
    patches = sum(bool(diff[y*patch_size:(y+1)*patch_size, x*patch_size:(x+1)*patch_size].any())
                  for y in range(full_h) for x in range(full_w))
    covered = np.zeros_like(diff, dtype=bool)
    covered[:full_h*patch_size, :full_w*patch_size] = True
    border = int(np.count_nonzero(diff & ~covered))
    return patches, border


@lru_cache(maxsize=None)
def _channel_rgb(global_id):
    """Stable collision-free RGB for a non-negative global channel ID."""
    if not isinstance(global_id, (int, np.integer)) or global_id < 0:
        raise ValueError('global channel IDs must be non-negative integers')
    used = set(); result = None
    for i in range(int(global_id)+1):
        hue = (i * 0.6180339887498949) % 1.0
        rgb = tuple(round(v*255) for v in colorsys.hsv_to_rgb(hue, .72, .82))
        while rgb in used:
            hue = (hue + 1/4096) % 1.0
            rgb = tuple(round(v*255) for v in colorsys.hsv_to_rgb(hue, .72, .82))
        used.add(rgb)
        result = rgb
    return result


def render_arm(values, groups, arm, channel_names, size=224, scaler=None, channel_ids=None):
    """Render stable global-ID colors with fit-only scale and panel-local leave-one-out."""
    x = _matrix(values)
    if size not in CANVASES or len(channel_names) != x.shape[1]:
        raise ValueError('unsupported canvas or channel-name count mismatch')
    ids = list(range(x.shape[1])) if channel_ids is None else list(channel_ids)
    if len(ids) != x.shape[1] or len(set(ids)) != len(ids) or scaler is None:
        raise ValueError('unique global IDs and explicit frozen fit scaler are required')
    z, scale_meta = scale_for_render(x, scaler)
    reps = [g[0] for g in groups]
    if arm == 'REP_G':
        draw_groups = [[g[0]] for g in groups]
    elif arm in ('OVERLAY_SIM_G', 'OVERLAY_RANDOM_G', 'SEP_C'):
        draw_groups = ([[i] for i in range(x.shape[1])] if arm == 'SEP_C' else groups)
    else:
        raise ValueError('unknown render arm')
    colors = {_id: _channel_rgb(_id) for _id in ids}
    if len(draw_groups) > size:
        return {'image':None, 'metadata':{'arm':arm,'canvas':[size,size],
                'status':'UNRENDERABLE_PANEL_BUDGET','panel_count':len(draw_groups),
                'minimum_rows_per_panel':1,'scaler':scaler,**scale_meta},
                'channel_mapping':[], 'visibility':None,
                'leave_one_out':[{'channel_id':ids[i],'rendered':False,'reason':'panel budget exceeds canvas height'}
                                 for i in range(x.shape[1])]}
    for group in draw_groups:
        group_colors = [colors[ids[i]] for i in group]
        if len(set(group_colors)) != len(group_colors):
            raise ValueError('global color IDs collide within a plotted group')
    x_coords = np.rint(np.linspace(0, size-1, len(x))).astype(int)
    panels, panel_masks, bounds = [], [], []
    for gi, group in enumerate(draw_groups):
        y0, y1 = round(gi*size/len(draw_groups)), round((gi+1)*size/len(draw_groups))
        height = max(1, y1-y0); bounds.append((y0,y1))
        panel = Image.new('RGB', (size,height), 'white')
        pen = ImageDraw.Draw(panel)
        masks = []
        for ci in group:
            ynorm = z[:,ci]
            y = np.rint(height-.5-((ynorm+.5)/2)*(height-1)).astype(int)
            y = np.clip(y,0,height-1)
            pts = list(zip(x_coords.tolist(), y.tolist()))
            mask_img = Image.new('L',(size,height),0)
            ImageDraw.Draw(mask_img).line(pts,fill=255,width=1)
            mask = np.asarray(mask_img)>0; masks.append((ci,mask))
            pen.line(pts,fill=colors[ids[ci]],width=1)
        panels.append(panel); panel_masks.append(masks)
    image = Image.new('RGB',(size,size),'white')
    pixel_count = np.zeros((size,size),dtype=np.uint16)
    for gi,(panel,(y0,y1),masks) in enumerate(zip(panels,bounds,panel_masks)):
        image.paste(panel,(0,y0))
        local_count = np.zeros((y1-y0,size),dtype=np.uint8)
        for _,mask in masks: local_count += mask
        pixel_count[y0:y1,:] = local_count
    occupied = int(np.count_nonzero(pixel_count))
    loo = []
    mapping = []
    for gi,(group,masks,(y0,y1),panel) in enumerate(zip(draw_groups,panel_masks,bounds,panels)):
        height = y1-y0
        for local,(ci,_) in enumerate(masks):
            representative = ci if arm == 'SEP_C' else reps[gi]
            mapping.append({'channel_id':ids[ci],'channel_name':channel_names[ci],'group':gi,
                            'local_color_id':local,'rgb':list(colors[ids[ci]]),
                            'representative_channel_id':ids[representative]})
            without = Image.new('RGB',(size,height),'white')
            draw_without = ImageDraw.Draw(without)
            for other in group:
                if other == ci: continue
                norm = z[:,other]
                yy = np.rint(height-.5-((norm+.5)/2)*(height-1)).astype(int)
                yy = np.clip(yy,0,height-1)
                draw_without.line(list(zip(x_coords.tolist(),yy.tolist())),fill=colors[ids[other]],width=1)
            panel_diff = np.any(np.asarray(panel) != np.asarray(without),axis=2)
            diff = np.zeros((size,size),dtype=bool); diff[y0:y1,:] = panel_diff
            p16,b16 = _patch_stats(diff,16); p14,b14 = _patch_stats(diff,14)
            loo.append({'channel_id':ids[ci],'rendered':True,'changed_pixels':int(diff.sum()),
                        'changed_pixel_fraction_of_canvas':float(diff.sum()/(size*size)),
                        'changed_pixel_fraction_of_occupied':float(diff.sum()/max(1,occupied)),
                        'changed_16px_patches':p16,'changed_16px_border_pixels':b16,
                        'changed_14px_patches':p14,'changed_14px_border_pixels':b14})
    rendered_ids = {ids[ci] for g in draw_groups for ci in g}
    for ci,global_id in enumerate(ids):
        if global_id not in rendered_ids:
            loo.append({'channel_id':global_id,'rendered':False,'changed_pixels':0,
                        'changed_pixel_fraction_of_canvas':0.,'changed_pixel_fraction_of_occupied':0.,
                        'changed_16px_patches':0,'changed_16px_border_pixels':0,
                        'changed_14px_patches':0,'changed_14px_border_pixels':0})
    occupied = int(np.count_nonzero(pixel_count))
    pixels = np.asarray(image)
    saturated = np.any((pixels==0)|(pixels==255),axis=2) & (pixel_count>0)
    vis = {'occupied_pixels':occupied,'occupied_fraction':occupied/(size*size),
           'crowding_pixels':int(np.count_nonzero(pixel_count>1)),
           'crowding_fraction_of_occupied':float(np.count_nonzero(pixel_count>1)/max(1,occupied)),
           'saturated_pixels':int(np.count_nonzero(saturated)),
           'drawn_curve_count':sum(map(len,draw_groups))}
    return {'image':image,'metadata':{'arm':arm,'canvas':[size,size],'window_rows':len(x),
             'groups':[[ids[i] for i in g] for g in draw_groups], 'scaler':scaler,**scale_meta,
             'color_rule':'stable golden-angle RGB keyed by global channel ID; within-group collisions rejected; human distinguishability not established'},
            'channel_mapping':mapping,'visibility':vis,'leave_one_out':loo}


def load_csv_prefix(path, rows=1008, channels=321):
    """Read at most the requested historical prefix and numeric channel columns."""
    records = []
    with Path(path).open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        header = next(reader)
        try:
            [float(v) for v in header]
            header_is_data = True
        except ValueError:
            header_is_data = False
        if header_is_data:
            records.append(header)
        for row in reader:
            records.append(row)
            if len(records) >= rows + int(not header_is_data):
                break
    if len(records) < rows:
        raise ValueError(f'need {rows} data rows, found {len(records)}')
    first = records[:rows]
    offset = 0
    if not header_is_data:
        try: float(first[0][0])
        except (ValueError, IndexError): offset = 1
    names = header[offset:offset+channels]
    if len(names) != channels:
        raise ValueError(f'expected {channels} numeric columns after timestamp, found {len(names)}')
    x = np.asarray([[float(v) for v in row[offset:offset+channels]] for row in first], dtype=float)
    time_values = [row[0] for row in first] if offset == 1 else [str(i) for i in range(rows)]
    return _matrix(x), names, time_values


def run_analysis(fit_data, holdout, channel_names, unit_tags, sample_rates, outdir,
                 fit_rows=672, holdout_rows=336, seed=17, source_sha256=None, timestamp_values=None):
    """Run fixed 672/336 split groupability audit; only rho=.8 cap4 is rendered."""
    fit_x, held = _matrix(fit_data), _matrix(holdout)
    if len(fit_x) != fit_rows or len(held) != holdout_rows or fit_x.shape[1] != held.shape[1]:
        raise ValueError('input must match the frozen 672-fit/336-holdout split and channel count')
    if len(channel_names) != fit_x.shape[1]:
        raise ValueError('channel name count mismatch')
    _validate_tags(unit_tags, sample_rates, fit_x.shape[1])
    root = Path(outdir); root.mkdir(parents=True, exist_ok=True)
    scaler = fit_scaler(fit_x)
    configs = {}
    for rho, cap in CONFIGS:
        full_groups = fit_groups(fit_x, rho, cap, unit_tags, sample_rates)
        hold_refit = fit_groups(held, rho, cap, unit_tags, sample_rates)
        diverse_ids = diverse_indices(fit_x, min(50, fit_x.shape[1]))
        random_ids = random_indices(fit_x.shape[1], min(50, fit_x.shape[1]), seed)
        subset_specs = {}
        for name, ids in [('diverse50', diverse_ids), ('random50', random_ids)]:
            subset_groups_local = fit_groups(fit_x[:, ids], rho, cap,
                                             [unit_tags[i] for i in ids], [sample_rates[i] for i in ids])
            subset_groups = [[ids[j] for j in g] for g in subset_groups_local]
            subset_hold_refit_local = fit_groups(held[:, ids], rho, cap,
                                                 [unit_tags[i] for i in ids], [sample_rates[i] for i in ids])
            singleton = [[i] for i in range(len(ids))]
            subset_specs[name] = {'ids': ids, 'groups': subset_groups,
                                  'metrics': group_metrics(fit_x[:, ids], held[:, ids], subset_groups_local, rho, subset_hold_refit_local),
                                  'reference_sep50_metrics': group_metrics(fit_x[:, ids], held[:, ids], singleton, rho, singleton)}
        packed = pack_groups(full_groups, 50)
        packed_refit = pack_groups(hold_refit, 50)
        packed_local = {gid: pos for pos, gid in enumerate(packed['channel_ids'])}
        packed_groups_local = [[packed_local[i] for i in g] for g in packed['groups']]
        packed_fit_ids = packed['channel_ids']
        packed_refit_local = fit_groups(held[:, packed_fit_ids], rho, cap,
                                        [unit_tags[i] for i in packed_fit_ids],
                                        [sample_rates[i] for i in packed_fit_ids])
        packed_metrics = group_metrics(fit_x[:, packed['channel_ids']], held[:, packed['channel_ids']],
                                       packed_groups_local, rho, packed_refit_local) if packed['channel_ids'] else {}
        configs[f'rho{rho}_cap{cap}'] = {'rho': rho, 'cap': cap,
            'all321': {'groups': full_groups, 'metrics': group_metrics(fit_x, held, full_groups, rho, hold_refit)},
            **subset_specs, 'max50_group_coverage': {**packed, 'metrics': packed_metrics,
                                                       'holdout_refit_groups': packed_refit['groups']}}
        config_record = configs[f'rho{rho}_cap{cap}']
        config_record['config_sha256'] = hashlib.sha256(json.dumps({'rho':rho,'cap':cap,'groups':full_groups,
                                                                     'diverse50':diverse_ids,'random50':random_ids,
                                                                     'max50':packed['groups']}, sort_keys=True).encode()).hexdigest()
        if (rho,cap) == (.8,4):
            primary_groups = full_groups
    # Fixed first 168 hourly samples of holdout are the only rendered window.
    window = held[:168]
    primary = configs['rho0.8_cap4']
    render_records = {}
    coverage = primary['max50_group_coverage']
    for case, data, ids, groups in [
        ('diverse50', window[:, primary['diverse50']['ids']], primary['diverse50']['ids'],
         primary['diverse50']['groups']),
        ('random50', window[:, primary['random50']['ids']], primary['random50']['ids'],
         primary['random50']['groups']),
        ('coverage_max50', window[:, coverage['channel_ids']], coverage['channel_ids'], coverage['groups'])]:
        local_of = {global_id: local_id for local_id, global_id in enumerate(ids)}
        groups_local = [[local_of[i] for i in g] for g in groups]
        random_g = random_groups(groups_local, seed)
        records = {}
        for canvas in CANVASES:
            for arm, gs in [('SEP_C', [[i] for i in range(len(ids))]),
                            ('OVERLAY_SIM_G', groups_local), ('OVERLAY_RANDOM_G', random_g), ('REP_G', groups_local)]:
                rendered = render_arm(data, gs, arm, [channel_names[i] for i in ids],
                                      canvas, scaler={'min':[scaler['min'][i] for i in ids],
                                                      'max':[scaler['max'][i] for i in ids], 'constant_range_fallback':1.0},
                                      channel_ids=ids)
                key=f'{canvas}_{arm}'
                if rendered['image'] is not None:
                    filename=f'{case}_{key}.png'; rendered['image'].save(root / filename)
                else:
                    filename=None
                records[key] = {k:v for k,v in rendered.items() if k != 'image'}
                records[key]['image_file'] = filename
        render_records[case]=records
    manifest = {'split': {'fit_rows': fit_rows, 'holdout_rows': holdout_rows, 'render_window_rows': 168,
                           'fit_start': 0, 'fit_end_exclusive': fit_rows,
                           'holdout_start': fit_rows, 'holdout_end_exclusive': fit_rows+holdout_rows},
                'input_shape': list(np.vstack([fit_x,held]).shape), 'channel_count': fit_x.shape[1],
                'channel_names': list(channel_names), 'unit_tags': list(unit_tags), 'sample_rates': list(sample_rates),
                'channel_metadata_provenance': 'caller supplied; normalized benchmark units are not asserted to be original meter units',
                'render_cases': {'diverse50': {'C': 50, 'description': '50-channel low-redundancy proxy, includes SEP_C G=50 reference'},
                                 'random50': {'C': 50, 'description': 'seeded random 50-channel proxy'},
                                 'coverage_max50': {'C': primary['max50_group_coverage']['covered_channels'],
                                                    'G': primary['max50_group_coverage']['G'],
                                                    'description': 'whole similarity groups packed within G<=50; actual C retained'}},
                'timestamps': list(timestamp_values) if timestamp_values is not None else None,
                'source_file_sha256': source_sha256,
                'data_diagnostics': {'fit_constant_channel_ids': [channel_names[i] for i in np.where(np.ptp(fit_x, axis=0)==0)[0]],
                                     'holdout_constant_channel_ids': [channel_names[i] for i in np.where(np.ptp(held, axis=0)==0)[0]],
                                     'fit_negative_value_count': int(np.count_nonzero(fit_x < 0)),
                                     'holdout_negative_value_count': int(np.count_nonzero(held < 0)),
                                     'fit_zero_value_count': int(np.count_nonzero(fit_x == 0)),
                                     'holdout_zero_value_count': int(np.count_nonzero(held == 0))},
                'fit_sha256': hashlib.sha256(fit_x.tobytes()).hexdigest(),
                'fit_channel_sha256': [hashlib.sha256(fit_x[:,i].tobytes()).hexdigest() for i in range(fit_x.shape[1])],
                'holdout_channel_sha256': [hashlib.sha256(held[:,i].tobytes()).hexdigest() for i in range(held.shape[1])],
                'holdout_sha256': hashlib.sha256(held.tobytes()).hexdigest(),
                'scaler': scaler, 'seed': seed, 'configs': configs, 'render': render_records,
                'environment': {'python': sys.version, 'numpy': np.__version__},
                'limits': ['CPU raster visibility is not encoder/anomaly sensitivity',
                           'unknown units/rates must be isolated before calling this function',
                           'no GPU, model, token, or end-to-end cost claim']}
    (root/'groupability_results.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--assume-unit', help='explicit shared benchmark unit label when original meter units are unavailable')
    parser.add_argument('--assume-rate', type=float, help='explicit shared cadence in Hz')
    parser.add_argument('--unit', action='append', help='channel-specific unit tag; repeat once or 321 times')
    parser.add_argument('--sample-rate', type=float, action='append', help='channel-specific cadence; repeat once or 321 times')
    args=parser.parse_args()
    data,names,timestamps=load_csv_prefix(args.csv)
    n=data.shape[1]
    if args.unit is not None and args.sample_rate is not None:
        units=args.unit if len(args.unit)==n else args.unit*n if len(args.unit)==1 else []
        rates=args.sample_rate if len(args.sample_rate)==n else args.sample_rate*n if len(args.sample_rate)==1 else []
    elif args.assume_unit and args.assume_rate:
        units=[args.assume_unit]*n; rates=[args.assume_rate]*n
    else:
        parser.error('supply both per-channel tags or explicit --assume-unit and --assume-rate')
    if not units or not rates:
        parser.error('unit/rate values must be supplied once or once per numeric channel')
    source_hash=hashlib.sha256(args.csv.read_bytes()).hexdigest()
    result=run_analysis(data[:672],data[672:1008],names,units,rates,args.out,
                        source_sha256=source_hash,timestamp_values=timestamps)
    print(json.dumps({'channel_count':result['channel_count'],'result':str(args.out/'groupability_results.json')}))
