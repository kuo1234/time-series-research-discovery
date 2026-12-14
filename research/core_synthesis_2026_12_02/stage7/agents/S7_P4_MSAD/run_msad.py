"""GPU P4-A5 controller. Run from a fresh output directory on kuo."""
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import msad_core as m
import msad_eval as ev
import s7_a4_data as binding
import s7_parallel_metrics as parallel
import s7_p1 as s7
import s7_streaming_scores as store

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'S7_P4'))
from p4_pt import point_expert
from msad_core import require

CORE = Path.home() / 'core2612'
POOL = CORE / 'S7/out/S7_A3_G1_PILOT025_20261210'
PHASE = HERE.parent / 'S7_RUN/phase1_formal'
HARNESS = HERE.parents[2] / 'stage4/harness'
CPU = torch.device('cpu')


def save(name, data):
    tmp = Path(name + '.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False) + '\n')
    tmp.replace(name)


def status(step, **extra):
    print(time.ctime(), step, extra, flush=True)
    save('STATUS.json', dict(status=step, pid=os.getpid(), **extra))


def guard():
    require(parallel.available_gib() >= 6, 'insufficient RAM')


def formal():
    folder = CORE / 'S7/inputs'
    pool, _ = s7.build_cohort_metadata(folder/'dev_series_v1.csv', folder/'groups_v1.csv',
                                      folder/'p5_training_lineage_exclusion_v1.csv')
    with (PHASE/'s7_a4_oof.csv').open() as f:
        oof = {r['id']: r for r in csv.DictReader(f)}
    rows = [r for r in pool if r['id'] in oof]
    require(len(pool) == 589 and len(rows) == len(oof) == 586 and
            len({r['group_id'] for r in rows}) == 286, 'wrong cohort')
    vus = {}
    with (PHASE/'s7_a4_single_components.csv').open() as f:
        for r in csv.DictReader(f):
            s = r['id']
            c = 'B0__T7_k3' if r['component'] == 'T7' else r['component']
            if c in m.CANDIDATES:
                v = vus.setdefault(s, {'B0': float(oof[s]['B0_VUS-PR'])})
                require(c not in v and float(r['B0_VUS-PR']) == v['B0'] and
                        r['group_id'] == oof[s]['group_id'], s)
                v[c] = float(r['component_VUS-PR'])
    receipt = json.loads((POOL/'s7_data_receipt_source_repair_20261212_retry3.json').read_bytes())
    metrics = binding.load_s4_metrics_module(HARNESS, expected_sha256=receipt['s4_metrics_module_sha256'])
    loader = binding.VerifiedRecordLoader(CORE/'S4_BENCH/data/series', metrics, receipt)
    raw, y, scores = {}, {}, {}
    for r in rows:
        guard()
        s = r['id']
        require(set(vus[s]) == set(m.CANDIDATES) and int(oof[s]['fold']) == r['fold'] and
                all(oof[s][k] == r[k] for k in ('group_id', 'stratum')), s)
        rec = loader(s)
        raw[s], y[s] = rec['x'], rec['label'].reshape(-1)
        d = store.score_store_dir(POOL/'scores', s)
        meta = json.loads((d/'meta.json').read_bytes())
        require(meta['id'] == s and meta['status'] == 'complete', s)
        scores[s] = {}
        for c in m.CANDIDATES:
            a = np.load(d/f'{c}.npy', allow_pickle=False)
            require(a.shape == (r['T'],) and a.dtype == np.float32 and
                    store.sha256_array(a) == meta['point_scores'][c]['point_score_sha256'], s+c)
            scores[s][c] = a
    return rows, raw, y, scores, vus, metrics.module


def synthetic():
    rng = np.random.default_rng(104)
    rows, raw, y, scores = [], {}, {}, {}
    for i in range(28):
        s, g = f's{i}', f'g{i//2}'
        rows.append(dict(id=s, group_id=g, fold=s7.fold_for_group(g), T=360,
                         stratum=ev.STRATA[i%3], dataset='TSB-AD-U', family='demo'))
        raw[s] = rng.normal(size=360)
        y[s] = np.zeros(360, dtype=np.uint8)
        y[s][90+i:115+i] = 1
        scores[s] = {c: rng.random(360) for c in m.CANDIDATES}
    return rows, raw, y, scores, {}, binding.load_s4_metrics_module(HARNESS).module


def train_fold(rows, fold, vus, wins, candidates, seed, dry, device=CPU, check=guard):
    train = [r for r in rows if r['fold'] != fold]
    test = [r for r in rows if r['fold'] == fold]
    require(test and not {r['group_id'] for r in train} & {r['group_id'] for r in test}, 'fold leakage')
    labels = m.series_labels(vus, [r['id'] for r in train], candidates)
    model, weights, audit = m.fit_selector(train_rows=train, fold=fold, labels=labels,
        wins=wins, n_classes=len(candidates), seed=seed, device_policy=lambda: device,
        max_epochs=1 if dry else 100, guard=check)
    model.to(device)
    pred = {r['id']: m.series_probs(model, wins[r['id']], device) for r in test}
    return pred, weights, audit


def after_p2(path, ids):
    libc = ctypes.CDLL(None)
    fd = libc.inotify_init1(os.O_CLOEXEC)
    try:
        require(fd >= 0 and libc.inotify_add_watch(fd, os.fsencode(path.parent), 0x80) >= 0, 'inotify')
        while True:
            state = json.loads(path.read_bytes())
            if state['status'] == 'P2_COMPLETE':
                break
            require(state['status'] == 'P2_RUNNING', 'P2 stopped')
            while os.fsencode(path.name)+b'\0' not in os.read(fd, 65536):
                pass
    finally:
        os.close(fd)
    guard()
    receipt = json.loads(Path(state['training_receipt']).read_bytes())
    src = receipt['score_files']['P2']
    file = Path(state['oof_predictions_path'])
    require(state['synthetic'] is False and receipt['outer_predictions_are_oof'] and
            file.samefile(src['path']) and hashlib.sha256(file.read_bytes()).hexdigest() == src['sha256'], 'P2 identity')
    with np.load(file, allow_pickle=False) as z:
        require(set(z.files) == set(ids), 'P2 cohort')
        return dict(z)


def run(dry):
    guard()
    status('INPUTS', synthetic=dry)
    rows, raw, y, scores, vus, harness = synthetic() if dry else formal()
    folds = s7.make_outer_folds(rows)
    require(all(set(ids) == {r['id'] for r in rows if r['fold'] == k} and ids
                for k, ids in folds.items()), 'fold mismatch')

    def evaluate(signals):
        guard()
        return parallel.official_metrics_by_id(records=rows, labels_by_id=y, raw_x_by_id=raw,
            scores_by_method=signals, s4_metrics=harness, max_workers=1 if dry else 5)

    status('PT_METRICS')
    pt = {s: point_expert(x) for s,x in raw.items()}
    metrics = evaluate({'PT': pt})
    save('pt_metrics.json', metrics)
    if dry:
        refs = evaluate({c: {s: scores[s][c] for s in raw} for c in m.CANDIDATES})
        vus = {s: {c: refs[c][s]['VUS-PR'] for c in refs} for s in raw}
    for s in raw:
        vus[s]['PT'] = metrics['PT'][s]['VUS-PR']
    # Isolate CUDA in a short-lived child; the metrics pool never inherits CUDA.
    import subprocess
    save('targets.json', vus)
    np.savez('raw.npz', **raw)
    save('rows.json', rows)
    subprocess.run([sys.executable, '-Bu', __file__, '--train'] + (['--synthetic'] if dry else []), check=True)
    outputs = {'B0': {s: scores[s]['B0'] for s in raw}}
    selections = {}
    for candidates, name, suffix in [(m.CANDIDATES,'MSAD',''), (m.CANDIDATES_PT,'MSAD+PT','+PT')]:
        with np.load(name+'_probs.npz', allow_pickle=False) as archive:
            probs = dict(archive)
        selections[name] = {}
        for s in raw:
            ranks = np.stack([m.point_ranks(pt[s] if c == 'PT' else scores[s][c]) for c in candidates])
            arms, detail = m.combine(probs[s], ranks, len(y[s]))
            selections[name][s] = detail
            for arm, values in arms.items():
                outputs.setdefault(name+'-'+arm, {})[s] = values
            outputs.setdefault('OE'+suffix, {})[s] = m.oe(ranks)
    status('EVALUATE')
    torch.set_num_threads(1)
    for arm, values in outputs.items():
        np.savez(arm+'.npz', **values)
    metrics.update(evaluate(outputs))
    bounds = {}
    for name, candidates in [('MSAD',m.CANDIDATES), ('MSAD+PT',m.CANDIDATES_PT)]:
        for s in raw:
            chosen = candidates[selections[name][s]['vote']]
            require(abs(metrics[name+'-Vote'][s]['VUS-PR'] - vus[s][chosen]) < 1e-9 and
                    abs(metrics['B0'][s]['VUS-PR'] - vus[s]['B0']) < 1e-9, 'metric drift '+s)
        oracle = {s: {'VUS-PR': max(vus[s][c] for c in candidates)} for s in raw}
        bounds[name] = dict(per_id=oracle, versus_B0=ev.contrast({'oracle':oracle,'B0':metrics['B0']},rows,'oracle','B0'))

    def publish():
        ev.write_per_series('per_series.csv', rows, metrics, list(metrics))
        save('results.json', dict(per_id_metrics=metrics, selections=selections, upper_bound_only=bounds,
            levels={a:ev.level(metrics,rows,a) for a in metrics}, bootstrap_seed=ev.SEED,
            contrasts=ev.contrasts(metrics,rows,ev.PAIRS_6+ev.PAIRS_PT), synthetic=dry))
    publish()
    status('WAIT_P2')
    p2 = raw if dry else after_p2(CORE/'S7_P2_RUN_20261212/STATUS.json', raw)
    mixed = {s:m.oe([m.point_ranks(p2[s]), m.point_ranks(pt[s])]) for s in raw}
    np.savez('P2+PT.npz', **mixed)
    metrics.update(evaluate({'P2+PT': mixed}))
    publish()
    status('MSAD_COMPLETE', synthetic=dry)


def train_gpu(dry, check):
    rows = json.loads(Path('rows.json').read_bytes())
    vus = json.loads(Path('targets.json').read_bytes())
    folds = s7.make_outer_folds(rows)
    with np.load('raw.npz', allow_pickle=False) as raw:
        wins = {s: m.windows(raw[s]) for s in raw.files}
    for candidates, name in [(m.CANDIDATES,'MSAD'), (m.CANDIDATES_PT,'MSAD+PT')]:
        probs = {}
        for k, ids in folds.items():
            for seed in m.SEEDS:
                check()
                tag = f'{name}_{k}_{seed}'
                status('TRAIN', model=tag)
                pred, weights, audit = train_fold(rows, k, vus, wins, candidates, seed, dry, torch.device("cuda:0"), check)
                require(audit['history'][0]['device'] == 'cuda:0', 'wrong device')
                torch.save(weights, tag+'.pt')
                save(tag+'.json', audit)
                for s in ids:
                    probs[s] = probs.get(s, 0) + pred[s] / len(m.SEEDS)
        np.savez(name+'_probs.npz', **probs)


if __name__ == '__main__':
    dry = '--synthetic' in sys.argv
    if '--train' in sys.argv:
        from gpu_guard import reserve
        with reserve() as check:
            train_gpu(dry, check)
        sys.exit(0)
    if not dry:
        smoke = json.loads(Path('synthetic/STATUS.json').read_bytes())
        require(smoke['synthetic'] and smoke['status'] == 'MSAD_COMPLETE', 'missing dry run')

    try:
        run(dry)
    except BaseException as exc:
        status('FAILED', error=repr(exc))
        raise
