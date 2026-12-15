"""A8-B. All fitting/replay uses one GPU; CPU harness runs in clean processes."""
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import groups

from inputs import (ROOT, HERE, TOK, SEED, data, pipe, p2, route, m, run_msad,
                    dataset, evaluate, load_tokens, read, save, select, validate)
import msad_eval as ev
import s7_p2_crosscheck

DEVICE = torch.device('cuda:0')
R, S, L = route.ARM, route.SERIES, route.LEN
MEAN = 'ROUTE-mean-gate'


def archive(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def gpu():
    assert torch.cuda.device_count() == 1
    prop = torch.cuda.get_device_properties(DEVICE)
    return dict(device=str(DEVICE), name=prop.name, uuid=str(prop.uuid), torch=str(torch.__version__))


def recipe(mode):
    return (p2.TrainingRecipe(epochs=1, batch_size=4, windows_per_group_per_epoch=4)
            if mode == 'smoke' else p2.DEFAULT_RECIPE)


def train_p2(mode, out):
    rows, _, y, _, store = dataset(mode)
    phase = out/'phase.json'
    result = pipe.run_nested_training(records=rows, phase1_result=read(phase),
        phase1_result_sha256=data.file_sha256(phase), point_score_store=store,
        token_inputs_by_id=load_tokens(rows, mode == 'smoke', aggregate=True), labels_by_id=y,
        token_aggregate_receipt=TOK/'aggregate_receipt.json', modes=('P2',),
        recipe=recipe(mode), device=str(DEVICE), output_dir=out/'P2',
        allow_synthetic_context=mode == 'smoke')
    fits = result['receipt']['training']
    assert len(fits) == 15 and all(x['device'] == str(DEVICE) for x in fits)


def p2_eval(mode, out):
    rows, raw, y, harness, _ = dataset(mode)
    signals = {a: archive(out/'P2/oof_scores'/f'{a}.npz') for a in ('P2', 'B0')}
    metrics = evaluate(rows, raw, y, harness, signals)
    for r in read(out/'phase.json')['outer']['oof']:
        assert abs(metrics['B0'][r['id']]['VUS-PR']-r['B0_VUS-PR']) < 1e-9
    path = out/'p2_metrics.json'
    save(path, dict(per_id_metrics=metrics))
    save(out/'crosscheck.json', s7_p2_crosscheck.check(records=rows, raw_x_by_id=raw,
         labels_by_id=y, scores_by_method=signals, s4_metrics=harness, evaluation_path=path))


def route_inputs(mode, out):
    rows, _, y, _, store = dataset(mode)
    tok = load_tokens(rows, mode == 'smoke')
    items = {}
    for r in rows:
        s = r['id']
        items[s] = route.series(tok[s], {a: store.signal(s, a) for a in route.FIXED})
    receipt = read(out/'P2/s7_p2_nested_training_receipt.json')
    assert data.file_sha256(out/'phase.json') == receipt['phase1_result_sha256']
    phase = read(out/'phase.json')
    assert phase['groups_sha256'] == groups.verify(mode == 'proxy')[2]
    splits = route.partitions(rows, items, y, receipt, recipe(mode),
                              phase1_store=store, phase1=phase)
    if mode == 'smoke':
        # An old B0 choice and a corrupted held-out expert must both fail closed.
        from unittest.mock import patch
        choice = receipt['folds'][0]['phase1_selection_applied_to_train_and_test']['selection']
        s = splits[0]['test_ids'][0]
        for change, msg in [(patch.dict(choice, R=None), 'Phase 1 choice mismatch'),
                            (patch.dict(store.demo[s], R1a=store.b0(s)), 'Phase 1 score mismatch')]:
            with change:
                try:
                    route.partitions(rows, items, y, receipt, recipe(mode),
                                     phase1_store=store, phase1=phase)
                except ValueError as exc:
                    assert msg in str(exc), exc
                else:
                    raise AssertionError('accepted altered Phase 1 inputs')
        save(out/'negative.json', dict(old_choice_rejected=True, wrong_heldout_score_rejected=True))
    return rows, y, items, splits


def train_route(mode, out):
    rows, y, items, splits = route_inputs(mode, out)
    save(out/'partitions.json', dict(splits=splits))
    for arm in (R, S):
        scores, gates = {}, {}
        for split in splits:
            name = f"fold_{split['fold']}"
            pred, weights, _ = route.fit_split(out/arm/name, name, rows, split['test_ids'],
                y, items, recipe(mode), DEVICE, lambda: None, arm)
            assert not scores.keys() & pred.keys()
            scores.update(pred)
            gates.update(weights)
        assert scores.keys() == y.keys()
        pipe._save_score(out/f'{arm}.npz', scores)
        pipe._save_score(out/arm/'gate_weights.npz', gates)
        save(out/arm/'summary.json', route.gate_summary(rows, gates, y))


def train_msad(mode, out):
    rows, raw, _, _, _ = dataset(mode)
    targets = read(out/'targets.json')
    wins = {s: m.windows(x) for s, x in raw.items()}
    probs = {}
    for k, ids in route.s7.make_outer_folds(rows).items():
        for seed in m.SEEDS:
            pred, weights, audit = run_msad.train_fold(rows, k, targets, wins, m.CANDIDATES,
                seed, mode == 'smoke', DEVICE, lambda: None)
            assert all(x['device'] == str(DEVICE) for x in audit['history'])
            frozen = list(map(json.loads, (HERE/'splits.jsonl').read_text().splitlines()))
            assert audit['val_ids'] == frozen[int(mode == 'proxy')]['folds'][k-1]['validation_ids']
            torch.save(weights, out/f'MSAD_{k}_{seed}.pt')
            save(out/f'MSAD_{k}_{seed}.json', audit)
            for s in ids:
                probs[s] = probs.get(s, 0) + pred[s]/len(m.SEEDS)
    # MSAD uses float64 probabilities and ranks, unlike P2/P4 score files.
    np.savez(out/'probs.npz', **probs)


def score(mode, out):
    rows, raw, y, harness, store = dataset(mode)
    choices = read(out/'references.json')['choices'][L]
    probs = archive(out/'probs.npz')
    metrics = read(out/'p2_metrics.json')['per_id_metrics']
    signals, votes = {}, {}
    targets = read(out/'targets.json')
    for s in raw:
        ranks = np.stack([m.point_ranks(store.signal(s, a)) for a in m.CANDIDATES])
        arms, votes[s] = m.combine(probs[s], ranks, len(y[s]))
        for a, values in arms.items():
            signals.setdefault('MSAD-'+a, {})[s] = values
        signals.setdefault('OE', {})[s] = m.oe(ranks)
        signals.setdefault(L, {})[s] = store.signal(s, 'B0__T7_k3' if choices[s]=='T7' else choices[s])
    save(out/'votes.json', votes)
    for a, values in signals.items():
        np.savez(out/f'{a}.npz', **values)
    for a in (R, S):
        signals[a] = archive(out/f'{a}.npz')
    metrics.update(evaluate(rows, raw, y, harness, signals))
    for s in raw:
        assert abs(metrics['MSAD-Vote'][s]['VUS-PR']-targets[s][m.CANDIDATES[votes[s]['vote']]]) < 1e-9
        assert abs(metrics[L][s]['VUS-PR']-targets[s]['B0__T7_k3' if choices[s]=='T7' else choices[s]]) < 1e-9
    primary = route.contrast(metrics, rows, 'P2', 'VUS-PR', seed=SEED)
    save(out/'metrics.json', dict(metrics=metrics, primary=primary, decision=route.classify(primary),
                                  replay=mode == 'smoke' or primary['overall']['delta'] >= .02))


def replay(mode, out):
    if not read(out/'metrics.json')['replay']:
        return
    rows, _, items, splits = route_inputs(mode, out)
    scores = {}
    for split in splits:
        folder = out/R/f"fold_{split['fold']}"
        ctx, scaler = route.scale(split['train_ids'], items)
        per_seed = {}
        for seed in pipe.SEEDS:
            ck = torch.load(folder/f'route_{seed}.pt', map_location='cpu', weights_only=True)
            assert ck['seed'] == seed and ck['arm'] == R and ck['scaler'] == scaler
            assert ck['split'] == folder.name
            model = route.Route(R).to(DEVICE).eval()
            model.load_state_dict(ck['state_dict'])
            per_seed[seed] = {}
            for s in split['test_ids']:
                item = items[s]
                item.hidden_mean = p2._model_hidden_mean(model, item.tokens, DEVICE)
                pred, weights = route.sequence_prediction(model, item, ctx[s], DEVICE)
                route.validate_gate(weights)
                per_seed[seed][s] = pred
            pipe._save_score(folder/f'{MEAN}_{seed}.npz', per_seed[seed])
        scores.update(p2.mean_seed_probabilities(per_seed))
    pipe._save_score(out/f'{MEAN}.npz', scores)


def report(mode, out):
    rows, raw, y, harness, _ = dataset(mode)
    result = read(out/'metrics.json')
    metrics = result['metrics']
    pairs = [(R, b) for b in ('P2', 'MSAD-Vote', 'MSAD-local', 'B0', L, S, 'OE', 'MSAD-Avg3')]
    pairs += [(S, 'P2'), ('MSAD-Vote', L), *ev.PAIRS_6]
    if result['replay']:
        metrics.update(evaluate(rows, raw, y, harness, {MEAN: archive(out/f'{MEAN}.npz')}))
        pairs.append((R, MEAN))
    assert all(a in metrics and b in metrics for a,b in pairs)
    ev.write_per_series(out/'per_series.csv', rows, metrics, list(metrics))
    result.update(mode=mode, seed=SEED, seeds=pipe.SEEDS, bootstrap=10000,
                  contrasts=ev.contrasts(metrics, rows, pairs, seed=SEED),
                  scope='exposed DEV; not a replacement for the original decision')
    if mode != 'smoke':
        old = read(HERE.parent/'S7_RUN/S7_DECISION_FULL.json')
        original = {f'{R} − P2': old['P4']['primary'], **old['P4']['secondary'],
                    **old['p4_a5']['comparisons']}
        result['side_by_side'] = {
            f'{a} − {b}': dict(original=original[f'{a} − {b}']['overall'],
                              rerun=result['contrasts'][f'{a}_minus_{b}']['VUS-PR']['overall'])
            for a,b in pairs if f'{a} − {b}' in original}
        assert len(result['side_by_side']) >= 8
    save(out/'result.json', result)


def audit_chain(mode, out):
    rows, sources, digest = groups.verify(mode == 'proxy')
    ids = set(sources)
    phase = read(out/'phase.json')
    assert phase['groups_sha256'] == digest
    data.validate_phase1_oof(phase, rows)
    receipt = read(out/'P2/s7_p2_nested_training_receipt.json')
    partitions = read(out/'partitions.json')['splits']
    result = read(out/'result.json')
    for mapping in [read(out/'targets.json'), read(out/'votes.json'),
                    read(out/'references.json')['choices'][L], *result['metrics'].values()]:
        assert set(mapping) == ids
    if mode != 'proxy':
        assert all('_OPPORTUNITY_' not in s for s in ids)
    vote_len = result['contrasts'][f'MSAD-Vote_minus_{L}']
    for key in ev.METRICS:
        assert vote_len[key]['overall']['n_series'] == len(ids)
        assert vote_len[key]['bootstrap_seed'] == SEED
    for k, held in route.s7.make_outer_folds(rows).items():
        train = ids - set(held)
        assert sorted(train) == phase['selection_train_ids'][str(k)]
        assert set(phase['a8_inputs'][str(k)]) == ids
        split = partitions[k-1]
        assert split['test_ids'] == sorted(held) and split['scaler']['fit_ids'] == sorted(train)
        fits = [x for x in receipt['training'] if x['outer_fold'] == k]
        assert len(fits) == 3
        for fit in fits:
            assert fit['context_scaler']['fit_ids'] == sorted(train)
            assert set(fit['train_ids']) == train and sorted(fit['test_ids']) == sorted(held)
            ms = read(out/f"MSAD_{k}_{fit['seed']}.json")
            assert set(ms['fit_ids']) | set(ms['val_ids']) == train
            parts = [set.union(*(sources[s] for s in part)) for part in
                     (ms['fit_ids'], ms['val_ids'], held)]
            assert not (parts[0] & parts[1] or (parts[0] | parts[1]) & parts[2])
            for arm in (R, S):
                ck = torch.load(out/arm/f'fold_{k}'/f"route_{fit['seed']}.pt",
                                weights_only=True, map_location='cpu')
                assert ck['scaler']['fit_ids'] == sorted(train)
    save(out/'a9.json', dict(groups_sha256=digest, n=len(ids), phase1_train_checked=5,
         p2_scalers=15, route_series_scalers=30, msad_early_stop=15, source_overlap=0,
         off_cohort_ids=0, expert_choices=[a['selected'] for a in phase['outer']['fold_audit']],
         negative=read(out/'negative.json') if mode == 'smoke' else None,
         paired_vote_len=list(vote_len), seed=SEED))


STEPS = (select, train_p2, p2_eval, train_route, train_msad, score, replay, report, audit_chain)


def folder(mode):
    return ROOT/('smoke_a9' if mode == 'smoke' else mode)


def chain(dry):
    device = gpu()
    if not dry:
        assert read(folder('smoke')/'PASS.json')['gpu'] == device
        assert read(folder('smoke')/'a9.json')['groups_sha256'] == groups.verify(False)[2]
        assert read(ROOT/'verified.json') == validate()
    for mode in (['smoke'] if dry else ['main', 'proxy']):
        out = folder(mode)
        out.mkdir()
        for step in STEPS:
            state = dict(mode=mode, step=step.__name__, gpu=device, pid=os.getpid(), ts=time.time())
            save(ROOT/'STATUS.json', state)
            print(state, flush=True)
            subprocess.run([sys.executable, '-Bu', __file__, mode, step.__name__], check=True)
        save(out/'PASS.json', dict(gpu=device, result=data.file_sha256(out/'result.json')))
    save(ROOT/'STATUS.json', dict(step='SMOKE_PASS' if dry else 'COMPLETE', gpu=device))


if __name__ == '__main__':
    assert __debug__ and ROOT.resolve() == (ROOT.home()/'explore_2612/S7_SRC_RERUN').resolve()
    if len(sys.argv) == 3:
        mode, name = sys.argv[1:]
        assert mode in ('main', 'proxy', 'smoke')
        if name.startswith('train_') or name == 'replay':
            assert gpu() == read(ROOT/'STATUS.json')['gpu']
        next(s for s in STEPS if s.__name__ == name)(mode, folder(mode))
    elif sys.argv[1:] == ['verify']:
        save(ROOT/'verified.json', validate())
    else:
        assert sys.argv[1:] in (['smoke'], ['launch'])
        chain(sys.argv[1] == 'smoke')
