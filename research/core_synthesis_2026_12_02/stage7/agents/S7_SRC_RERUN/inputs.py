"""Read-only inputs for the two frozen A8-B cohorts and the smoke fixture."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

import groups
from groups import HERE, BASE, s7

sys.path[:0] = [str(HERE.parent/n) for n in ('S7_P4', 'S7_P2', 'S7_A4')]
import p4_route as route
from p4_route import data, pipe, p2
import s7_a4_data as binding
import s7_a4_eval as a4
import s7_parallel_metrics as parallel
import run_msad
import msad_core as m

ROOT = BASE.parent
CORE = ROOT/'core'
POOL = CORE/'S7/out/S7_A3_G1_PILOT025_20261210'
PT = CORE/'S7_P4_RUN_20261213/PT'
TOK = ROOT/'tokens'
PHASE = HERE.parent/'S7_RUN/phase1_formal'
HARNESS = BASE/'stage4/harness'
ARMS = (*a4.PRIMARY_VISUAL_ARMS, 'H1', 'H2')
SEED = 202712151145
save = pipe._write_json


def read(path):
    return json.loads(path.read_bytes())


class Store(a4.PointScoreStore):
    """Only primary arms are staged. Use the original accessors and rank fusion."""
    def __init__(self, rows, dry):
        self.score_dir = POOL/'scores'
        self.hydra_available = True
        self.h1_gate_open, self.meta, self.demo = {}, {}, {}
        rng = np.random.default_rng(104)
        for row in rows:
            s = row['id']
            if dry:
                self.h1_gate_open[s] = True
                self.demo[s] = {a: rng.random(row['T'], dtype=np.float32) for a in ARMS}
            else:
                meta = read(self._directory(s)/'meta.json')
                assert meta['id'] == s and meta['status'] == 'complete'
                assert meta['series_length'] == row['T']
                assert meta['expert_availability']['H2'] == 'available'
                self.meta[s] = meta
                self.h1_gate_open[s] = meta['expert_availability']['H1'] == 'available'

    def _read_arm(self, sid, arm):
        if self.demo:
            return self.demo[sid][arm]
        return super()._read_arm(sid, arm)

    def signal(self, sid, name):
        if name.startswith('expert:'):
            return self.expert(sid, name.split(':')[1])
        if name.endswith('_fusion_w50'):
            visual, expert = name.rsplit('__', 1)
            return self.fused(sid, None if visual.startswith('B0') else visual.split('__')[0],
                              visual.endswith('__T7_k3'), expert[:2])
        return self._read_arm(sid, name)


def load_tokens(rows, dry, *, aggregate=False):
    if dry:
        rng = np.random.default_rng(20261208)
        tokens = {}
        for r in rows:
            t = rng.normal(size=(3, 15, 896)).astype(np.float16)
            tokens[r['id']] = dict(tokens=t, length=360, starts=np.arange(0, 180, 60),
                                   token_sha256=data.array_sha256(t))
        return tokens
    ids = [r['id'] for r in (read(TOK/'aggregate_receipt.json')['entries'] if aggregate else rows)]
    return {s: data.load_column_token(TOK, s) for s in ids}


def dataset(mode):
    rows, _, _ = groups.verify(mode == 'proxy')
    if mode == 'smoke':
        # Real frozen IDs and sources, entirely synthetic inputs and outcomes.
        rng = np.random.default_rng(104)
        rows = [dict(r, T=360, train_end=0) for r in rows]
        store = Store(rows, True)
        raw, labels = {}, {}
        for i, r in enumerate(rows):
            s = r['id']
            raw[s] = rng.normal(size=360)
            labels[s] = np.zeros(360, dtype=np.uint8)
            labels[s][90+i%70:115+i%70] = 1
            # Exercise non-legacy selection through the real R/T/H procedure.
            store.demo[s]['R1a'] += labels[s]*2
        return rows, raw, labels, binding.load_s4_metrics_module(HARNESS).module, store
    prov = read(POOL/'s7_data_receipt_source_repair_20261212_retry3.json')
    loaded = binding.load_s4_metrics_module(HARNESS, expected_sha256=prov['s4_metrics_module_sha256'])
    loader = binding.VerifiedRecordLoader(CORE/'S4_BENCH/data/series', loaded, prov)
    raw, labels = {}, {}
    for r in rows:
        s = r['id']
        rec = loader(s)
        raw[s], labels[s] = rec['x'].reshape(-1), rec['label'].reshape(-1)
        assert len(raw[s]) == len(labels[s]) == r['T']
    return rows, raw, labels, loaded.module, Store(rows, False)


def validate():
    assert __debug__ and m.CANDIDATES == route.FIXED and m.SEEDS == pipe.SEEDS
    assert route.p3_eval.P3_BOOTSTRAPS == 10000
    splits = [groups.check(p) for p in (False, True)]
    assert splits == list(map(json.loads, (HERE/'splits.jsonl').read_text().splitlines()))
    for f in [groups.D/'groups_v1.csv', groups.D/'dev_series_v1.csv',
              BASE/'stage5/p5_training_lineage_exclusion_v1.csv']:
        assert f.read_bytes() == (CORE/'S7/inputs'/f.name).read_bytes()
    manifest = ROOT/'inputs.sha256'
    entries = manifest.read_text().splitlines()
    assert len(entries) == 9390
    for line in entries:
        digest, name = line.split('  ')
        assert data.file_sha256(ROOT/name) == digest, name
    print('transfer verified', len(entries), flush=True)
    rows, raw, labels, _, store = dataset('proxy')
    tokens = load_tokens(rows, False, aggregate=True)
    token_receipt = data.validate_complete_token_aggregate_receipt(
        TOK/'aggregate_receipt.json', expected_ids=list(tokens), token_inputs_by_id=tokens)
    assert data.file_sha256(PT/'PT.npz') == read(PT/'scores.json')['sha256']
    with np.load(PT/'PT.npz', allow_pickle=False) as pt:
        assert set(pt.files) == set(tokens)
        for s in raw:
            assert np.array_equal(route.p4_pt.point_expert(raw[s]), pt[s]), s
            assert tokens[s]['length'] == len(labels[s])
    with gzip.open(PHASE/'s7_a4_ledger.jsonl.gz') as f:
        ledger = {(r['sid'], r['arm']): r['score_sha256'] for r in map(json.loads, f)
                  if r.get('event') == 'official_metric' and r['scope'] == 'phase1_selection'
                  and r['metric_status'] == 'ok'}
    checked = 0
    for s in raw:
        for name in a4.primary_metric_arms(True):
            if 'H1' in name and not store.h1_gate_open[s]:
                continue
            score = store.signal(s, name)
            assert score.shape == labels[s].shape and np.isfinite(score).all()
            assert a4.score_sha256(score) == ledger[s, name], (s, name)
            checked += 1
    assert checked == len(ledger)
    return dict(manifest=data.file_sha256(manifest), files=len(entries), tokens=token_receipt['sha256'],
                n_tokens=len(tokens), n_raw=len(raw), n_pt=len(raw), primary_scores=checked,
                splits=[r['sha256'] for r in splits], phase=data.file_sha256(PHASE/'s7_a4_result.json'))


def evaluate(rows, raw, labels, harness, scores):
    ids = [r['id'] for r in rows]
    return parallel.official_metrics_by_id(records=rows, scores_by_method=scores,
        labels_by_id={s: labels[s] for s in ids}, raw_x_by_id={s: raw[s] for s in ids},
        s4_metrics=harness, max_workers=10)


class SelectionTable(a4.MetricTable):
    """Reuse only per-ID fixed-arm metrics. Materialize missing columns on demand."""
    def __init__(self, inputs, dry):
        super().__init__()
        self.inputs, self.dry = inputs, dry
        if dry:
            return
        rows, _, _, _, store = inputs
        old = read(PHASE/'s7_a4_result.json')
        for r in old['outer']['oof']:
            s = r['id']
            if s in store.meta:
                self.put(s, 'B0', {'VUS-PR': r['B0_VUS-PR'], 'AUC-PR': r['B0_AP']})
        for r in old['single_component_rows']:
            s, c = r['id'], r['component']
            if s in store.meta:
                key = (a4.fused_arm_key('B0', c) if c.startswith('H') else
                       'B0__T7_k3' if c == 'T7' else c)
                self.put(s, key, {'VUS-PR': r['component_VUS-PR']})

    def fetch(self, sid, arm, metric):
        if metric not in self._rows.get((sid, arm), {}):
            rows, raw, y, harness, store = self.inputs
            sub = [r for r in rows if not arm.startswith('expert:') or
                   store.expert_active(r['id'], arm.split(':')[1])]
            path = ROOT/('a9_demo' if self.dry else 'fixed_cache')/f'{arm}.json'
            cache = read(path) if path.exists() else {}
            assert set(cache) <= {r['id'] for r in sub}, 'off-cohort cache'
            missing = [r for r in sub if r['id'] not in cache]
            if missing:
                print('Phase 1 fixed metric', arm, len(missing), flush=True)
                signals = {r['id']: store.signal(r['id'], arm) for r in missing}
                cache.update(evaluate(missing, raw, y, harness, {arm: signals})[arm])
                save(path, cache)
            for r in sub:
                s = r['id']
                if (s, arm) in self._rows:
                    assert abs(self._rows[s, arm]['VUS-PR']-cache[s]['VUS-PR']) < 1e-9
                self.put(s, arm, cache[s])
        return a4.result_value(self.row(sid, arm), sid, arm, metric)

    def vus(self, sid, arm):
        return self.fetch(sid, arm, 'VUS-PR')

    def ap(self, sid, arm):
        return self.fetch(sid, arm, 'AUC-PR')


def select(mode, out):
    from unittest.mock import patch
    inputs = dataset(mode)
    rows, _, _, _, store = inputs
    table = SelectionTable(inputs, mode == 'smoke')
    ctx = a4.EvalContext(store, table, True)
    folds = s7.make_outer_folds(rows)
    select_train = {}
    original = a4.nested_select_a4

    def checked(train, context, *, fold):
        expected = {r['id'] for r in rows} - set(folds[fold])
        assert {r['id'] for r in train} == expected
        result = original(train, context, fold=fold)
        assert set(result['train_ids']) == expected
        select_train[str(fold)] = sorted(expected)
        return result

    with patch.object(a4, 'nested_select_a4', checked):
        outer = a4.nested_outer_evaluate_a4(rows, ctx)
    assert len(select_train) == 5
    scores = {}
    for audit in outer['fold_audit']:
        choice = audit['selected']
        if mode == 'smoke':
            assert choice['R'] == 'R1a'
        scores[str(audit['fold'])] = {
            s: [data.array_sha256(store.combination_score(s, choice)), data.array_sha256(store.b0(s))]
            for s in inputs[1]}
    cohort = {}
    if mode != 'smoke':
        cohort = read(PHASE/'s7_a4_result.json')['cohort']
        if mode == 'main':
            cohort['a8_opportunity_excluded_ids'] = [r['id'] for r in groups.verify(True)[0]
                                                     if r['family'] == 'OPPORTUNITY']
        cohort['n_retained'] = len(rows)
        for key in ('n_after_zero_event_removal', 'n_eva_population', 'n_eva_zero_event_removed'):
            cohort.pop(key, None)
    phase = dict(schema='s7-a4-phase1-result-v1', cohort=cohort, outer=outer,
                 selection_train_ids=select_train, a8_inputs=scores,
                 groups_sha256=groups.verify(mode == 'proxy')[2],
                 single_component_rows=a4.single_component_rows(rows, ctx))
    save(out/'phase.json', phase)
    save(out/'references.json', route.select_references(rows, phase))
    save(out/'targets.json', {r['id']: {a: table.vus(r['id'], a) for a in m.CANDIDATES}
                              for r in rows})
