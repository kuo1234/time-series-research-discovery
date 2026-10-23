"""CPU-only, model-free injection and local-feature preflight for VLM4TS."""
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).parent))

from run_g0 import phase_surrogate, series
from provenance import image_windows, candidate_support


def _lag_corr(x, y, lag):
    if lag:
        x, y = x[:-lag], y[lag:]
    return float(np.corrcoef(x, y)[0, 1])


def _features(x):
    return np.array([np.mean(x), np.std(x), np.mean(np.abs(np.fft.rfft(x)) ** 2)])


def validate_relation(before, after, lag, minimum_change=.20):
    """Return invariant evidence or fail closed for relation-only injections."""
    old_corr = _lag_corr(before[:, 0], before[:, 1], lag)
    new_corr = _lag_corr(after[:, 0], after[:, 1], lag)
    other_delta = float(np.max(np.abs(after[:, 0::2] - before[:, 0::2])))
    marginal = float(np.max(np.abs(np.sort(before[:, 1]) - np.sort(after[:, 1]))))
    old_psd = np.abs(np.fft.rfft(before[:, 1])) ** 2
    new_psd = np.abs(np.fft.rfft(after[:, 1])) ** 2
    psd = float(np.linalg.norm(new_psd-old_psd)/(np.linalg.norm(old_psd)+1e-12))
    result = {'lag_corr_before': old_corr, 'lag_corr_after': new_corr,
        'lag_corr_change': abs(new_corr-old_corr), 'unchanged_other_channels_max_abs': other_delta,
        'marginal_sorted_max_abs': marginal, 'psd_relative_l2': psd}
    if result['lag_corr_change'] < minimum_change or other_delta > 1e-12 or marginal > 1e-9 or psd > .05:
        raise ValueError(f'injection invariant failed: {result}')
    return result


def inject_relation(cfg, case, event_index=0):
    """Generate one declared relation event using its externally frozen seed."""
    seed = int(case['seed'])
    normal = case['normal']
    test = series(cfg['test_points'], cfg, seed + 200, normal)
    start, length = int(cfg['relation_event_starts'][event_index]), int(cfg['event_length'])
    end = start + length
    before = test[start:end].copy()
    if case.get('injection', 'independent_segment') == 'independent_segment':
        test[start:end, 1] = phase_surrogate(before[:, 1], np.random.default_rng(seed + event_index + 3000))
    elif case['injection'] == 'single_channel_roll':
        test[start:end, 1] = np.roll(before[:, 1], cfg['relation_roll'])
    else:
        raise ValueError('unsupported predeclared injection')

    lag = int(cfg['normal_lag_per_channel']) if normal == 'lagged' else 0
    checks = validate_relation(before, test[start:end], lag)

    # A 224-point stitched candidate may depend on input extending 168 points
    # beyond either candidate edge. Keep only candidates whose full support is
    # inside the event, and compare local uni-channel features.
    offset = int(cfg.get('train_points', 0) + cfg.get('calibration_points', 0))
    windows = image_windows(offset+len(test), int(cfg['window_size']), int(cfg['stride']))
    width = int(cfg['window_size'])
    feature_shifts = []
    for s in range(start, end-width+1, int(cfg['stride'])):
        support = candidate_support(offset+s, width, windows)
        if support.start < offset+start or support.end > offset+end:
            continue
        a, b = s-start, s-start+width
        feature_shifts.append((_features(before[a:b, 1]), _features(test[start:end, 1][a:b])))
    shifts = np.max(np.abs(np.asarray([b-a for a,b in feature_shifts])), axis=0) if feature_shifts else np.zeros(3)
    evidence = {'seed': seed, 'start': start, 'end': end, 'lag': lag, **checks,
        'local_valid_window_count': len(feature_shifts),
        'local_feature_max_abs_shift_mean_std_psd': shifts.tolist()}
    return test, evidence


def run_preflight(cfg):
    """Audit every predeclared relation event; never replace an invalid case."""
    rows=[]
    for seed in cfg['seeds']:
        for normal in cfg['normal_mechanisms']:
            for injection in cfg['relation_injections']:
                case={'seed':seed,'normal':normal,'injection':injection}
                for index in range(len(cfg['relation_event_starts'])):
                    try:
                        _,evidence=inject_relation(cfg,case,index)
                        rows.append({**case,'event_index':index,'event_invariants_valid':True,
                            'attribution_identifiability_valid':False,
                            'confirmatory_run_authorized':False,**evidence})
                    except ValueError as error:
                        rows.append({**case,'event_index':index,'event_invariants_valid':False,
                            'attribution_identifiability_valid':False,
                            'confirmatory_run_authorized':False,'error':str(error)})
    return rows


if __name__=='__main__':
    import argparse,json
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args()
    cfg=json.loads(Path(args.protocol).read_text(encoding='utf-8'))
    rows=run_preflight(cfg)
    Path(args.out).write_text(json.dumps({'protocol_id':cfg['protocol_id'],
        'attribution_identifiability_valid':False,'confirmatory_run_authorized':False,
        'gate':'G0_PROTOCOL_INVALID','events':rows},indent=2),encoding='utf-8')
    if not all(r['event_invariants_valid'] for r in rows): raise SystemExit('PROTOCOL_INVALID: see event evidence')
