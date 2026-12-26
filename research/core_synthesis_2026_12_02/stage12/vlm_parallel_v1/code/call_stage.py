"""Run one step on sealed proposals. No server management, smoke, apply or scoring.

    python -B call_stage.py prepare --stage dev --workers 8
    python -B call_stage.py pilot   --stage dev --workers 8 --structured guided_json
    # then main, audits, verify with the same stage and structured mode

Pilot is DEV only; run smoke externally before pilot. U requires --tasks R|P|R,P
matching the queue and skips pilot and audits. Receipts are private to answers/<stage>.
"""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile

import ask_local as ask
import audit
import parse as P
import render as rd
import vp_common as C


COUNTS = {'dev': (128, 72, 44), 'confirm': (512, 256, 128)}  # T, FR, FP incl. DEV controls
CONTROL = {'R': 8, 'P': 12}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def seal(path, obj, create):
    data = (P.canon(obj) + '\n').encode()
    if create and not path.exists():
        C.atomic_bytes(path, data)
        path.chmod(0o400)
    check(path.is_file() and path.read_bytes() == data, f'missing or changed {path.name}')


def keys(path, count):
    ids = path.read_text().split()
    check(len(ids) == len(set(ids)) == count, f'wrong count or duplicate: {path.name}')
    return set(ids)


def roster(root, stage, tasks):
    """Logical calls keyed by (task, variant, question_id); pilots are a subset."""
    pr = root / 'private'
    qdir = pr / 'queue' / stage
    qs = qdir / 'QUEUE_SEAL.json'
    ns = pr / 'n0' / stage / 'SEAL.json'
    s, n0 = json.loads(qs.read_bytes()), json.loads(ns.read_bytes())
    names = list(tasks) + (['R_far'] if 'R' in tasks else [])
    check(s['stage'] == n0['stage'] == stage and s['tasks'] == sorted(tasks), 'queue stage/tasks')
    check(set(s['files']) == {'pool.csv', *(t + '.jsonl' for t in names)}, 'queue files')
    check(s['n0_seal_sha256'] == C.sha_file(ns), 'N0 seal mismatch')
    C.check_seal(qs, qdir)
    plan = dict(stage=stage, tasks=tasks, queue_sha256=C.sha_file(qs), prompts=P.prompt_files_sha(), fixed={})
    plan.update(model=ask.MODEL, revision=ask.REVISION, prompt_version=P.PROMPT_VERSION,
                generation={k: v for k, v in ask.SETTINGS.items() if k != 'structured'})
    calls, pilot, first, maps = set(), set(), {}, {}
    series = {f'u{i:04}' for i in range(1, 351)} if stage == 'U' else set()
    if stage != 'U':
        src = root / 'inputs' / 'synth' / stage
        for t, count, n in zip(('T', 'FR', 'FP'), COUNTS[stage], (32, 24, 20)):
            ids = keys(src / f'keys_{t}.txt', count)
            check(all(re.fullmatch(f'{t}-{stage}-[0-9a-f]{{8}}', k) for k in ids), 'bad anonymous key')
            if stage == 'dev':
                first[t] = keys(pr / 'pilot' / f'first_{t}.txt', n)
                check(first[t] <= ids, 'foreign pilot key')
            if t == 'T':
                series = ids
                continue
            for q in ids:
                plan['fixed'][q] = C.sha_file(src / t / (q + '.npz'))
                calls.add((t, 'main', q))
                if q in first.get(t, ()):
                    pilot.add((t, 'main', q))
    check(set(n0['counts']['inputs']) == series and s['counts']['keys'] == len(series), 'series roster')
    far_eligible = set()
    for name in names:
        t, v = name[0], 'far' if name == 'R_far' else 'main'
        rows = rd.load_queue(root, stage, name)
        check(len(rows) == s['counts'][name], 'queue count')
        if v == 'far':
            far_ids = sorted(far_eligible, key=lambda q: (P.sha(f'far|{q}|62101'), q))[:64]
            check(sorted(r['question_id'] for r in rows) == sorted(far_ids), 'far roster or cap')
        seen = Counter()
        for r in rows:
            k, q = r['key'], r['question_id']
            unit = r['j' if t == 'R' else 'alarm_id']
            key = t, v, q
            check(k in series and q == f'{t}/{k}/{unit}' and type(unit) is int and unit >= 0, 'bad queue ID')
            check((r['stage'], r['task'], r['variant']) == (stage, t, v) and key not in calls, 'wrong or duplicate queue row')
            check(r['input_sha256'] == n0['counts']['inputs'][k] and
                  r['n0_sha256'] == n0['files'][f'n0/{stage}/{k}.npz'], 'queue input digest')
            seen[k] += 1
            check(seen[k] <= (8 if t == 'R' else 4), 'per-series cap')
            if name == 'R' and stage != 'U' and len(r['spares']) == 2:
                far_eligible.add(q)
            if v == 'main' and k in first.get('T', ()):
                pilot.add(key)
            calls.add(key)
            maps[key] = r['id_map'] if t == 'P' else {i: r[i] for i in ('B1', 'B2')}
    plan.update(pilot=sorted(pilot), first_T=sorted(first.get('T', ())))
    return plan, calls, pilot, maps


def audit_ids(calls):
    return {t: sorted((q for task, v, q in calls if task == t and v == 'main'),
                      key=lambda q: (audit.audit_rank(t, q), q))[:16] for t in audit.TASKS}


def smoke_budget(smoke):
    for t, controls in CONTROL.items():
        n = sum(task == 'smoke' + t for task, _, _ in smoke)
        check(n + controls <= 32, 'DEV smoke + controls cap: ' + t)


def images(root, stage, calls, maps, structured, require_smoke):
    """Validate the entire index before dispatch. Rebuild exact wire and cache digests offline."""
    rows = {}
    for r in rd.read_index(root, stage):
        key = r['task'], r['variant'], r['question_id']
        check(r['stage'] == stage and key not in rows, 'wrong stage or duplicate render')
        rows[key] = r
    smoke = {k for k in rows if k[1] == 'smoke'}
    if stage == 'dev' and (smoke or require_smoke):
        smoke_budget(smoke)
        check(smoke == {('smoke' + t, 'smoke', f'S-{t}-{i:02}') for t in 'RP' for i in range(1, 10)},
              'incomplete DEV smoke roster')
    else:
        check(not smoke, 'unexpected smoke')
    check(rows.keys() == (calls | smoke), 'missing or extra render')
    expected, ledger = {}, {}
    for key, r in rows.items():
        t, v, q = key
        folder = 'smoke' if v == 'smoke' else t
        name = rd.safe(q) + ('' if v == 'main' else '__' + v) + '.png'
        path = Path('private') / 'render' / stage / folder / name
        check(r['path'] == path.as_posix() and r['layout_version'] == rd.LAYOUT_VERSION and
              (r['width'], r['height']) == ('1344', '1008'), 'render path/layout')
        png = (root / path).read_bytes()
        check(P.sha(png) == r['image_sha256'], 'image digest')
        digest, body = ask.build(t, r, dict(ask.SETTINGS, structured=structured))
        if key in maps:
            check(digest['id_map'] == maps[key], 'render mapping')
        check(digest['ids'] == (sorted(digest['id_map']) if P.kind(t) == 'P' else []), 'shown IDs')
        expected[key] = ask.cache_key(digest, v), P.sha(ask.body_bytes(body, png))
        ledger[key] = {k: r[k] for k in ('task', 'variant', 'question_id', 'input_sha256', 'image_sha256', 'id_map', 'ids', 'layout_version')}
    return expected, ledger, smoke


def attempts(out, stage, expected):
    """One flow per registered question; a lone no-HTTP attempt is resumable, never complete."""
    flows = defaultdict(list)
    for p in out.glob('*.jsonl'):
        if p.stem == 'runs':
            continue
        check(p.stem in P.R_TASKS + P.P_TASKS, 'unexpected log or quarantine: ' + p.name)
        for r in P.load_jsonl(p):
            t, v, q = key = r['task'], r['variant'], r['question_id']
            check(t == p.stem and r['stage'] == stage and key in expected, 'unexpected attempt')
            check((r['cache_key'], r['body_sha256']) == expected[key] and
                  ask.cache_key(r['request'], v) == r['cache_key'], 'request digest')
            flow = flows[key]
            check(type(r['attempt']) is int and r['attempt'] == len(flow) + 1 and
                  len(flow) < 2 and P.primary(flow) is None, 'duplicate or illegal retry')
            status, http = r['status'], r['http_status']
            check(http != 429 and r.get('detail') != 'MODEL_MISMATCH', 'quota or model failure')
            if http is None:
                check(status in ('no_http', 'timeout'), 'missing HTTP status')
            else:
                check(type(http) is int and 100 <= http <= 599 and status != 'no_http', 'bad HTTP status')
            if status in ('ok', 'invalid', 'abstain_valid'):
                check(http == 200 and r['response_model'] == ask.MODEL and
                      P.parse_text(r['raw_text'], t, r['request']['ids'])[:2] == (r['parsed'], status), 'reply mismatch')
            else:
                check(status in ('no_http', 'timeout', 'other') and r['parsed'] is None, 'bad failure record')
            flow.append(r)
    return flows


def receipt(out, step, ids, flows, create=False):
    summary = defaultdict(Counter)
    hashes = []
    for k in sorted(ids):
        flow = flows.get(k, [])
        final = P.primary(flow)
        check(final is not None, f'missing or incomplete {k[0]}/{k[1]} attempt')
        hashes.append(P.sha(P.canon(flow)))
        counts = summary[k[0] + '/' + k[1]]
        counts[final['status']] += 1
        counts['questions'] += 1
        counts['retries'] += len(flow) - 1
        counts['technical_failures'] += final['status'] not in ('ok', 'abstain_valid')
    data = dict(attempts_sha256=P.sha(P.canon(hashes)), counts=summary)
    if step == 'verify':
        data['index_sha256'] = C.sha_file(out / 'answers_index.csv')
    seal(out / (step + '.done.json'), data, create)
    return summary


def run(a, root, out, tasks):
    stage, step = a.stage, a.step
    dev, synth = stage == 'dev', stage != 'U'
    check(step != 'pilot' or dev, 'pilot is DEV only')
    check(step != 'audits' or synth, 'no U audits')
    if step in ('pilot', 'main', 'audits'):
        check((root / 'GPU_OK').is_file(), 'NO_GPU_OK')
    plan, main, pilot, maps = roster(root, stage, tasks)
    ledger, alt = out / 'call_ledger.json', out / 'audit_ledger.json'
    if step == 'prepare' and not ledger.exists():
        check(not any((out / (t + '.jsonl')).exists() for t in ('R', 'P', 'FR', 'FP')), 'unsealed attempts')
        if synth:
            rd.render_fixed(stage, stage, a.workers)
        src = None if synth else C.env('U_PREV') / 'private' / 'inputs'
        for t in tasks:
            rd.render_queue(stage, t, 'main', a.workers, series_dir=src)
            if synth and t == 'R':
                rd.render_queue(stage, 'R_far', 'far', a.workers)
    picks = audit_ids(main) if synth else {}
    plan['audit'] = picks
    audits = set()
    new_audit = step == 'audits' and not alt.exists()
    if new_audit or alt.exists():
        check(synth, 'unexpected U audit ledger')
        if new_audit:
            check((out / 'main.done.json').is_file(), 'main required before audits')
            check(audit.select(stage, root) == picks, 'audit selection mismatch')
            audit.render(stage, a.workers)
        for t, ids in picks.items():
            check((root / 'private' / 'audit' / stage / f'{t}_qids.txt').read_text().split() == ids, 'audit IDs')
            for q in ids:
                key = t, audit.ALT[t], q
                audits.add(key)
                m = maps[t, 'main', q]
                maps[key] = {'B1': m['B2'], 'B2': m['B1']} if t == 'R' else rd.cycle_map(m)
    expected, rows, smoke = images(root, stage, main | audits, maps, a.structured, step != 'prepare')
    plan['images'] = [rows[k] for k in sorted(main)]
    seal(ledger, plan, step == 'prepare')
    if step == 'prepare':
        print('PREPARED', stage, len(main), 'pilot', len(pilot), 'ledger', C.sha_file(ledger))
        return
    if new_audit or alt.exists():
        seal(alt, [rows[k] for k in sorted(audits)], new_audit)
        for t, _, q in list(audits):
            key = t, 'audit_repeat', q
            audits.add(key)
            d, _ = ask.build(t, rows[t, 'main', q], dict(ask.SETTINGS, structured=a.structured))
            expected[key] = ask.cache_key(d, key[1]), expected[t, 'main', q][1]
    flows = attempts(out, stage, expected)
    groups = {}
    if dev:
        groups['pilot'] = pilot
        if not (out / 'pilot.done.json').exists():
            check(flows.keys() <= pilot | smoke, 'non-pilot attempts before pilot completion')
        receipt(out, 'smoke', smoke, flows, step == 'pilot')
    groups['main'] = main
    if synth:
        groups['audits'] = audits
    preceding = True
    for name, ids in groups.items():
        if name == step:
            preceding = False
        if preceding or (out / (name + '.done.json')).exists():
            if name == 'audits':
                check(alt.exists(), 'missing audit ledger')
            receipt(out, name, ids, flows)
    if step == 'verify':
        if not (out / 'verify.done.json').exists():
            check(P.write_index(stage, root) == len(expected), 'wrong index size')
        summary = receipt(out, 'verify', set(expected), flows, True)
        print('VERIFIED', stage, len(expected), P.canon(summary))
        return
    ids = groups[step]
    order = [('FR', 'main'), ('R', 'main'), ('R', 'far'), ('FP', 'main'), ('P', 'main')]
    if step == 'audits':
        order = [(t, v) for t in audit.TASKS for v in (audit.ALT[t], 'audit_repeat')]
    for t, v in order:
        batch = {k for k in ids if k[:2] == (t, v)}
        if all(P.primary(flows.get(k, [])) for k in batch):
            continue
        with tempfile.NamedTemporaryFile(mode='w', dir=out) as f:
            f.writelines(q + '\n' for _, _, q in sorted(batch))
            f.flush()
            check((root / 'GPU_OK').is_file(), 'NO_GPU_OK')
            ask.main(['--stage', stage, '--task', t, '--variant', v, '--qids', f.name,
                      '--workers', str(a.workers), '--structured', a.structured])
        check((root / 'GPU_OK').is_file(), 'GPU_OK removed')
        flows = attempts(out, stage, expected)
        check(all(P.primary(flows.get(k, [])) for k in batch), 'unfinished batch')
    if step == 'audits':
        audit.consistency(stage, root)
    print('COMPLETE', step, P.canon(receipt(out, step, ids, flows, True)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=('prepare', 'pilot', 'main', 'audits', 'verify'))
    ap.add_argument('--stage', required=True, choices=('dev', 'confirm', 'U'))
    ap.add_argument('--tasks', metavar='R|P|R,P', choices=('R', 'P', 'R,P'))
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--structured', default=ask.SETTINGS['structured'],
                    choices=(ask.SETTINGS['structured'], 'structured_outputs.json', 'guided_json'))
    a = ap.parse_args(argv)
    check(a.workers > 0, 'workers must be positive')
    check(a.tasks if a.stage == 'U' else a.tasks in (None, 'R,P'), '--tasks required for U; both tasks for synthetic')
    root = Path(os.environ['VWORK'])
    out = root / 'private' / 'answers' / a.stage
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.call_stage.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a, root, out, (a.tasks or 'R,P').split(','))


if __name__ == '__main__':
    main()
