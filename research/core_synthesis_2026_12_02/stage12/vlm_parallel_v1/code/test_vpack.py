"""CPU-only packaging tests (agent VK). Every writable path is inside a disposable fixture directory.

    set -a; . "$VWORK/env.sh"; set +a
    export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    nice -n 15 "$PY" -B test_vpack.py [-v]
    VPACK_E2E=0 skips the end-to-end fixture; VPACK_PROCS (default 4) sets the fixture scoring workers;
    VPACK_TMP sets the parent directory of the fixtures (default: $VWORK/private; removed afterwards unless VPACK_KEEP=1); VPACK_TESTS_CSV=path writes results.

The end-to-end fixture copies this code directory into a fresh fake $VWORK, runs the REAL generator for DEV and
CONFIRM at plan size into that temporary tree (values are never printed), fake N0 scores, the real propose/render-index/parse/audit/smoke/apply
chain with blank 1344x1008 images and scripted replies, the real VE seal/ksel/tech/fixed/synth/release/decide/export,
then vassemble.py, vcheck_bundle.py --pack-check and vpack.sh with the pinned NF driver. No model, GPU, real DEV
answers, truth, U data or CLIP results are touched; nothing is uploaded.
"""
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] in ('--build', '--build-u'):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
import pandas as pd
import vcheck_bundle as vc

BLAS = dict(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg', OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def tmp_parent():
    # BRIEF: never write outside $VWORK. Fixtures live under $VWORK/private and are removed after the tests
    # (vfreeze refuses a tree with leftover confirm/U-named paths, so do not keep them across a freeze).
    return os.environ.get('VPACK_TMP') or str(Path(os.environ['VWORK']).resolve() / 'private')


def tmp_root():
    return tempfile.mkdtemp(prefix='vpk-', dir=tmp_parent())


# ============================================================================ unit tests
class Redaction(unittest.TestCase):
    def test_reversible_on_real_sources(self):
        names = (vc.CODE | {p.name for p in HERE.iterdir()}) - {'BRIEF.md'}
        for name in sorted(names):
            p = HERE / name
            if not p.is_file() or name.startswith('.') or p.suffix not in ('.py', '.sh', '.md', '.json', '.diff', '.txt'):
                continue
            raw = p.read_bytes()
            pub = vc.publish(raw)
            self.assertEqual(vc.restore(pub), raw, name)
            text = pub.decode()
            self.assertFalse(vc.PATH.search(text) or vc.QUAD.search(text), name)
            self.assertFalse([w for w in vc.private_words() if w in text], name)

    def test_pinned_scan_published_sources(self):
        """The pinned nf_export.py scan (as run by vpack.sh) must find nothing in the published code copies."""
        names = (vc.CODE | {p.name for p in HERE.iterdir()}) - {'BRIEF.md'}
        with tempfile.TemporaryDirectory(dir=tmp_parent()) as d:
            out = Path(d) / 'code'
            out.mkdir()
            for name in sorted(names):
                p = HERE / name
                if p.is_file() and not name.startswith('.') and p.suffix in ('.py', '.sh', '.md', '.json', '.diff', '.txt'):
                    (out / name).write_bytes(vc.publish(p.read_bytes()))
            words = ','.join(vc.private_words())
            r = subprocess.run([sys.executable, '-B', str(vc.pinned()), 'scan', d], capture_output=True, text=True,
                               env=dict(os.environ, NF_PRIVATE_WORDS=words))
            hits = sorted({line.split()[0] for line in r.stdout.splitlines() if line.strip()})
            self.assertEqual((r.returncode, hits), (0, []))
        own = {'vassemble.py', 'vcheck_bundle.py', 'vpack.sh', 'test_vpack.py', 'PACKAGING.md'}
        for name in own:
            text = vc.publish((HERE / name).read_bytes()).decode()
            self.assertFalse(re.search(r'[\w.+-]+@[\w-]+\.[\w.]+', text), name)

    def test_marker_and_examples(self):
        b = ('x/' + 'private/' + 'a ' + '.'.join(['127', '0', '0', '1']) + ' v' + '.'.join('1234')).encode()
        self.assertNotEqual(vc.publish(b), b)
        self.assertEqual(vc.restore(vc.publish(b)), b)
        with self.assertRaises(ValueError):
            vc.publish(('a ' + vc.MARK + 's').encode())


class Privacy(unittest.TestCase):
    LEAKS = [b'\x89PNGtest', b'\x93NUMPYdata', b'x\n[1,2,3,4,5,6,7,8]\n', b'add_t\n18',
             b'x\n"{""choice"":""none"",""recovery"":""no""}"', b'x\n"{""b1"":""match""}"', b'x\nR/u0001/34',
             b'x\nP/T-dev-0a1b2c3d/2', b'x\n' + b'iVBORw0KGgo' + b'A' * 12, b'raw_text\nyes', b'anchor\n3', b'j\n8',
             b'start\n3', b'event_start\n3', b'x\n' + b'.'.join([b'10', b'0', b'0', b'7']), b'x\n' + b','.join([b'10'] * 64),
             b'x\nsee /' + b'home/someone/x', b'x\n/' + b'tmp/x/y', b'x\nmail ' + b'a@' + b'b.org', b'path\nz', b'cands\n1',
             b'id_map\n{}', b'x\n' + b'gh' + b'p_' + b'a' * 20, b'x\n[::1]', b'coords\n1']

    def scan(self, rel, data):
        with tempfile.TemporaryDirectory(dir=tmp_parent()) as d:
            p = Path(d) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(gzip.compress(data, mtime=0) if rel.endswith('.gz') else data)
            errs = []
            vc.privacy(Path(d), errs)
            return errs

    def test_leaks_fail(self):
        for sample in self.LEAKS:
            self.assertTrue(self.scan('test.csv', sample), sample[:24])
        self.assertTrue(self.scan('t.csv.gz', b'raw_text\nyes'))
        for w in vc.private_words():
            self.assertTrue(self.scan('t.csv', b'x\n' + w.encode()), 'private word')
        self.assertTrue(self.scan('a.json', b'{"x":"' + b'/' + b'home/a/b"}'))
        self.assertTrue(self.scan('a.json', b'{"anchor": 3}'))
        self.assertTrue(self.scan('img.png', b'\x89PNG'))
        self.assertTrue(self.scan('code/x.py', b'p="/' + b'private/x"\n'))
        self.assertTrue(self.scan('bad name.csv', b'x\n1'))

    def test_clean_passes(self):
        ok = [('m.csv', b'key,method,value\nT-dev-0a1b2c3d,R,0.5\n'),
              ('ceiling.csv', b'stage,bin,any_position,covered\ndev,one,1,2\n'),
              ('synth/strata.csv', b'stage,table,any_position\ndev,P_ceiling_by_variant,3.0\n'),
              ('README.md', b'# x\nNo raw data.\n'),
              ('code/a.py', b'x = 1\n')]
        for rel, data in ok:
            self.assertEqual(self.scan(rel, data), [], rel)

    def test_link_and_hardlink(self):
        with tempfile.TemporaryDirectory(dir=tmp_parent()) as d:
            (Path(d) / 'a.csv').write_bytes(b'x\n1\n')
            os.symlink('a.csv', Path(d) / 'b.csv')
            errs = []
            vc.privacy(Path(d), errs)
            self.assertTrue(errs)
        with tempfile.TemporaryDirectory(dir=tmp_parent()) as d:
            (Path(d) / 'a.csv').write_bytes(b'x\n1\n')
            os.link(Path(d) / 'a.csv', Path(d) / 'b.csv')
            errs = []
            vc.privacy(Path(d), errs)
            self.assertTrue(errs)


def decision(tasks):
    gates = {t: dict(status='PASS' if t in tasks else 'STOP_' + t, failed=[] if t in tasks else ['gate'],
                     passed=t in tasks, conditions={'gate': dict(ok=t in tasks, value=1)}) for t in 'RP'}
    rel = {t + '_released': t in tasks for t in 'RP'}
    rel.update(V_released='R' in tasks, **{t + '_status': gates[t]['status'] for t in 'RP'})
    final = {t: 'HOLD_' + t if t in tasks else 'STOP_' + t for t in 'RP'}
    final['V'] = 'NO_ACTION' if 'R' in tasks else 'NOT_RUN'
    u = {t: dict(status=final[t] if t in tasks or t == 'V' else 'NOT_RUN') for t in 'RPV'} if tasks else None
    return dict(synthetic_dev=gates, confirm=gates, release=rel, decision=final, U=u, missing=[])


class Release(unittest.TestCase):
    def test_matrix(self):
        for tasks in ('', 'R', 'P', 'R,P'):
            want = set(tasks.split(',')) - {''}
            dec = decision(want)
            self.assertEqual(vc.release_tasks(dec, tasks or None), want)
            self.assertEqual(vc.release_tasks(dec), want)
            files = vc.official(want)
            if not want:
                self.assertEqual(files, set())
            else:
                arms = vc.R if 'R' in want else ('N0',)
                self.assertEqual(files, {'u/overlap.csv', 'u/n0_replay.csv'} |
                                 {f'u/official/Uni_{m}_{d}.csv' for m in arms for d in vc.DIRS})
            for other in {'R', 'P', 'R,P'} - {tasks}:
                with self.assertRaises(ValueError):
                    vc.release_tasks(dec, other)

    def test_inconsistent(self):
        def bad(fn, tasks=set()):
            dec = decision(tasks)
            fn(dec)
            with self.assertRaises((ValueError, KeyError, TypeError)):
                vc.release_tasks(dec)
        bad(lambda d: d['release'].update(V_released=True))
        bad(lambda d: d['release'].update(V_released=False), {'R'})
        bad(lambda d: d.update(U={t: dict(status='HOLD_' + t) for t in 'RPV'}))
        bad(lambda d: d['U'].update(P=dict(status='HOLD_P')), {'R'})
        bad(lambda d: d['U'].update(V=dict(status='SAFE')), {'P'})
        bad(lambda d: d.update(missing=['U R scoring']), {'R'})
        bad(lambda d: d['confirm']['R'].update(failed=[]))
        bad(lambda d: d['decision'].update(R='KEEP_R'))
        bad(lambda d: d['release'].update(R_released=True))
        bad(lambda d: d['U'].update(R=dict(status='KEEP_R')), {'R'})
        bad(lambda d: d['decision'].update(V='SAFE'), {'P'})
        dec = decision(set())
        for t in 'RP':
            dec['confirm'][t].update(status='INCOMPLETE', passed=False)
            dec['release'][t + '_status'] = 'INCOMPLETE'
            dec['decision'][t] = 'INCOMPLETE'
        self.assertEqual(vc.release_tasks(dec), set())

    def test_pinned_driver(self):
        self.assertTrue(vc.pinned().is_file())
        with tempfile.TemporaryDirectory(dir=tmp_parent()) as d:
            for k in vc.PINS:
                shutil.copyfile(Path(os.environ['NF_DRIVER']) / k, Path(d) / k)
            with open(Path(d) / 'nf_export.py', 'a') as f:
                f.write('\n')
            with mock.patch.dict(os.environ, NF_DRIVER=d), self.assertRaises(ValueError):
                vc.pinned()


# ============================================================================ fixture world (runs in a subprocess)
BLANK = None


def blank_png():
    global BLANK
    if BLANK is None:
        from PIL import Image
        buf = io.BytesIO()
        Image.new('RGB', (1344, 1008), 'white').save(buf, format='PNG')
        BLANK = buf.getvalue()
    return BLANK


R_REPLIES = ('{"b1":"match","b2":"match","extra":"no"}', '{"b1":"mismatch","b2":"mismatch","extra":"yes"}',
             '{"b1":"unsure","b2":"match","extra":"no"}', '{"b1":"match","b2":"mismatch","extra":"no"}')


def p_reply(i, ids):
    if ids and i % 3 == 0:
        return json.dumps(dict(choice=ids[i % len(ids)], recovery='yes'), separators=(',', ':'))
    return ('{"choice":"none","recovery":"no"}', '{"choice":"unsure","recovery":"unsure"}', '{"choice":"none","recovery":"no"}')[i % 3]


class World:
    """Fake $VWORK built from the code copy in $VWORK/code. Only synthetic fixture data."""

    def __init__(self, W):
        import gen_synth as G
        self.W = Path(W)
        self.G = G
        import vp_common as C
        import veval as ev
        import vaggregate as ag
        import render as RD
        import ask_local as vm
        import parse as P
        self.C, self.ev, self.ag, self.RD, self.vm, self.P = C, ev, ag, RD, vm, P
        assert C.WORK == self.W and ev.work() == self.W
        RD.render_r = lambda *a, **k: blank_png()
        RD.render_p = lambda *a, **k: blank_png()
        self.nf = C.load_nf()
        self.logs = self.W / 'logs'
        self.counter = 0

    def serving(self):
        import vfreeze as vf
        args = [vf.IMAGE_ID, vf.IMAGE, vf.MODEL_REV, 'UTIL=0.80', 'SPEC_DEC=0', 'MAX_SEQS=8', 'MAX_BATCHED=16384',
                vf.MODEL_REPO, '--revision', vf.MODEL_REV, '--served-model-name', 'qwen4-35b-a3b-fp8',
                '--trust-remote-code', '--enable-prefix-caching', '--tensor-parallel-size', '1', '--max-model-len',
                '16384', '--disable-flashinfer-autotune', '--kv-cache-dtype', 'fp8', '--attention-config.indexer_kv_dtype',
                'fp8', '--gpu-memory-utilization', '0.80', '--max-num-seqs', '8', '--max-num-batched-tokens', '16384',
                '--reasoning-parser', 'qwen4', '--limit-mm-per-prompt', '{"image":1}', '--seed', '26011']
        (self.logs / 'serve_args.txt').write_text('\n'.join(args) + '\n')
        (self.logs / 'vllm_version.json').write_text(json.dumps(dict(version=vf.VLLM_VERSION)) + '\n')
        (self.logs / 'structured_check.json').write_text(json.dumps([dict(form='response_format.json_schema.strict',
                                                                         http=200, enforced=True)]) + '\n')
        (self.logs / 'commands_fixture.txt').write_text('# fixture commands (environment variables only)\n'
                                                       '$PY -B gen_synth.py --split dev --out $VWORK\n'
                                                       '$PY -B veval.py synth --stage dev\n')
        rows = [dict(utc='2026-12-22T00:00:00Z', file='test_x.py', test='t_one', status='FAIL', seconds=1.0),
                dict(utc='2026-12-22T00:01:00Z', file='test_x.py', test='t_one', status='PASS', seconds=1.0),
                dict(utc='2026-12-22T00:01:00Z', file='test_x.py', test='t_two', status='PASS', seconds=0.5)]
        (self.logs / 'tests_fixture.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return args

    # ---------------------------------------------------------------- one synthetic stage
    def stage(self, s):
        import numpy as np
        import propose
        import apply
        import audit
        W, C, ev = self.W, self.C, self.ev
        sd = self.G.build_split(s)
        dedup = self.G.cross_split_dedup(sd)
        assert dedup['ok']
        self.G.write_split(sd, str(W), dedup)
        p = ev.stage_dirs(s)
        keys = ev.t_keys(s)
        n0 = p['n0']
        n0.mkdir(parents=True)
        files, inputs, log = {}, {}, []
        for i, k in enumerate(keys):
            x = np.load(p['inp'] / 'T' / (k + '.npy'))
            inputs[k] = C.sha(x.tobytes())
            a = np.random.default_rng(1000 * len(s) + i).random(len(x)) * .1
            a[35::180] += 3
            a[39::180] += 2
            a[1000 + 7 * i:1003 + 7 * i] += 4
            if i == 3:
                a[:] = 0
            path = n0 / (k + '.npz')
            C.atomic_npz(path, C.curves(self.nf, a))
            files[f'n0/{s}/{k}.npz'] = C.sha_file(path)
            log.append(dict(event='series', key=k, status='ok', sha256=files[f'n0/{s}/{k}.npz'], seconds=0.25,
                            rss_peak_kb=1, encode_s=0.2, windows=1, input_sha256=inputs[k]))
        for f in files:
            os.chmod(W / 'private' / f, 0o400)
        seal = dict(utc=C.utc(), stage=s, plan='b88c0550', config=dict(stage=s, plan='b88c0550', fixture=True),
                    counts=dict(keys=len(keys), inputs=inputs), history=None, files=dict(sorted(files.items())))
        C.atomic_bytes(n0 / 'SEAL.json', C.dump(seal))
        os.chmod(n0 / 'SEAL.json', 0o400)
        with open(self.logs / f'n0_{s}.jsonl', 'w') as f:
            f.write(json.dumps(dict(event='start', stage=s, n=len(keys))) + '\n')
            f.writelines(json.dumps(r) + '\n' for r in log)
        R, Pq, far, rows = propose.build(s, keys, n0, lambda k: (f'inputs/synth/{s}/T/{k}.npy', p['inp'] / 'T' / (k + '.npy')),
                                         None, True)
        propose.write_queue(s, p['queue'], R, Pq, far, rows, dict(keys=len(keys), n0_seal_sha256=C.sha_file(n0 / 'SEAL.json')))
        RD = self.RD
        RD.render_queue(s, 'R', 'main', 1)
        RD.render_queue(s, 'P', 'main', 1)
        RD.render_queue(s, 'R_far', 'far', 1)
        RD.render_fixed(s, s, 1)
        retry = {'R': True, 'FR': s == 'dev'}
        for task, variant in (('R', 'main'), ('P', 'main'), ('R', 'far'), ('FR', 'main'), ('FP', 'main')):
            self.ask(s, task, variant, retry=retry.get(task, False) and variant == 'main', invalid=s == 'dev' and task == 'FP')
        audit.select(s, W)
        audit.render(s, 1)
        aq = {t: set((W / 'private/audit' / s / f'{t}_qids.txt').read_text().split()) for t in 'RP'}
        for task, variant in (('R', 'audit_swap'), ('R', 'audit_repeat'), ('P', 'audit_cycle'), ('P', 'audit_repeat')):
            self.ask(s, task, variant, qids=aq[task])
        audit.consistency(s, W)
        if s == 'dev':
            import smoke
            smoke.build(s, s)
            self.ask(s, 'smokeR', 'smoke')
            self.ask(s, 'smokeP', 'smoke')
            smoke.report(s)
        self.P.write_index(s, W)
        apply.run_stage(s, keys, n0, p['queue'], p['answers'] / 'answers_index.csv', p['pred'], True)
        ev._seal_cmd(s)
        ev._ksel_cmd(s)
        ev._tech_cmd(s)
        ev._fixed_cmd(s)
        with mock.patch('tsb_score_vlm.window_for', lambda x: 5):
            ev._synth_cmd(s, int(os.environ.get('VPACK_PROCS', '4')))
        self.ag.synth(s)

    def ask(self, s, task, variant, qids=None, retry=False, invalid=False):
        vm, P = self.vm, self.P
        rows = vm.load_rows(self.W, s, task, variant, qids)
        assert rows, (task, variant)
        out = self.W / 'private/answers' / s
        out.mkdir(parents=True, exist_ok=True)
        recs = []
        for i, row in enumerate(rows):
            digest, body = vm.build(task, row)
            ck = vm.cache_key(digest, variant)
            png = (self.W / row['path']).read_bytes()
            data = vm.body_bytes(body, png)
            ids = digest['ids']
            self.counter += 1
            if task.endswith('R'):
                text = R_REPLIES[(i + self.counter) % len(R_REPLIES)]
            else:
                text = p_reply(i + self.counter, ids)
            if row['question_id'] in ('S-R-06', 'S-P-07'):
                text = '{"b1":"unsure","b2":"unsure","extra":"unsure"}' if task == 'smokeR' else '{"choice":"unsure","recovery":"unsure"}'
            if invalid and i == 0:
                text = text + ' trailing'
            base = dict(question_id=row['question_id'], task=task, variant=variant, cache_key=ck, request=digest,
                        body_sha256=P.sha(data), finish_reason='stop', detail='', error='', latency_s=0.5 + i % 3,
                        prompt_tokens=2000, completion_tokens=20, image_tokens=1344, reasoning_chars=0,
                        response_model=vm.MODEL, stage=s, utc=vm.utc())
            if retry and i == 0:
                recs.append(dict(base, attempt=1, http_status=None, raw_text=None, parsed=None, status='no_http',
                                 error='ConnectionRefused', finish_reason=None, prompt_tokens=None, completion_tokens=None,
                                 image_tokens=None, reasoning_chars=None, response_model=None, latency_s=0.01))
                attempt = 2
            else:
                attempt = 1
            obj, st, det = P.parse_text(text, task, ids)
            recs.append(dict(base, attempt=attempt, http_status=200, raw_text=text, parsed=obj, status=st, detail=det))
        with open(out / f'{task}.jsonl', 'a', encoding='utf-8') as f:
            for r in recs:
                f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n')
        with open(out / 'runs.jsonl', 'a') as f:
            f.write(json.dumps(dict(utc=vm.utc(), stage=s, task=task, variant=variant, workers=1, attempts=len(recs),
                                    wall_s=1.5 * len(recs), status={}), sort_keys=True) + '\n')

    # ---------------------------------------------------------------- freeze / release
    def freeze(self, serve_args):
        import types
        import vfreeze as vf
        W, C = self.W, self.C
        cats = vf.sec_code(types.SimpleNamespace(W=W))
        dev_seal = W / 'private/pred/dev/SEAL.json'
        tl = {p.name: vf.entry(None, p) for p in sorted(self.logs.glob('tests_*')) if p.suffix in ('.jsonl', '.csv')}
        lg = {n: C.sha_file(self.logs / n) for n in ('serve_args.txt', 'vllm_version.json', 'structured_check.json')}
        fz = dict(schema=vf.SCHEMA, id='vlm-parallel-v1', stage='pre_confirm', plan_commit=vf.PLAN_COMMIT,
                  protocol_sha256=C.sha_file(Path(os.environ['VPLAN']) / 'protocol.json'),
                  code=cats['code'], tests=cats['tests'], prompts=cats['prompts'], other_code_files=cats['other'],
                  docs=cats['docs'], test_logs=tl,
                  model=dict(repo=vf.MODEL_REPO, revision=vf.MODEL_REV,
                             files={'model.safetensors.index.json': dict(sha256='0' * 64, bytes=1)},
                             chat_template=dict(file='tokenizer-compat/chat_template.jinja', sha256='1' * 64, override=None)),
                  serving=dict(image=vf.IMAGE, image_id=vf.IMAGE_ID, vllm_version=vf.VLLM_VERSION, serve_args=serve_args,
                               serve_args_sha256=lg['serve_args.txt'], vllm_version_sha256=lg['vllm_version.json'],
                               structured_check_sha256=lg['structured_check.json']),
                  dev=dict(seals=dict(pred=dict(sha256=C.sha_file(dev_seal),
                                                utc=json.loads(dev_seal.read_bytes())['utc']))),
                  overlap=dict(frozen_list=71), freeze_utc=vf.utc(), reason_sha256='2' * 64)
        blob = vf.dumps(fz)
        (W / 'public/freeze.json').write_bytes(blob)
        os.chmod(W / 'public/freeze.json', 0o444)
        (W / 'private/freeze.sha256').write_text(sha(blob) + '  freeze.json\n')
        os.chmod(W / 'private/freeze.sha256', 0o400)

    def release(self):
        with mock.patch('subprocess.run'):
            self.ag.release()
        self.ag.decide()
        self.ag.export()

    # ---------------------------------------------------------------- single-task / both-task U on fake data
    def to_u(self, tasks, root):
        """Force the confirm gate of `tasks` to PASS (fixture only), release, then run the whole U chain on a
        FAKE previous-round tree (random series and labels; structure as in VE's dry run). No real U is read."""
        import numpy as np
        import propose
        import apply
        import veval_u as eu
        W, C, ev = self.W, self.C, self.ev
        E = W / 'private/eval'
        aggp = E / 'confirm/agg.json'
        a = json.loads(aggp.read_bytes())
        for t in tasks:
            a[t].update(status='PASS', passed=True, failed=[], missing_denominator=[], note='fixture: forced PASS',
                        conditions={k: dict(v, ok=True) for k, v in a[t]['conditions'].items()})
        ev.dump_json(a, aggp)
        (E / 'release.json').unlink()
        self.release()
        prev, keys = fake_prev(root)
        n0 = W / 'private/n0/U'
        n0.mkdir(parents=True)
        files, inputs, log, hist = {}, {}, [], []
        for i, k in enumerate(keys):
            x = np.load(prev / 'private/inputs' / (k + '.npy'))
            inputs[k] = C.sha(x.tobytes())
            av = np.random.default_rng(7000 + i).random(len(x)) * .1
            av[35::120] += 3
            av[39::120] += 2
            path = n0 / (k + '.npz')
            C.atomic_npz(path, C.curves(self.nf, av))
            files[f'n0/U/{k}.npz'] = C.sha_file(path)
            log.append(dict(event='series', key=k, status='ok', sha256=files[f'n0/U/{k}.npz'], seconds=0.01, windows=1))
            hist.append(dict(key=k, T=len(x), windows=1, input_ok=1, receipt_ok=1, H_F=1, H_Bi=1,
                             **{f'S_{d}_{al}': 1 for d in ev.DIRS for al in ev.ALPHAS}))
        ev.write_csv(pd.DataFrame(hist), n0 / 'n0_history.csv')
        files['n0/U/n0_history.csv'] = C.sha_file(n0 / 'n0_history.csv')
        for f in files:
            os.chmod(W / 'private' / f, 0o400)
        seal = dict(utc=C.utc(), stage='U', plan='b88c0550', config=dict(stage='U', fixture=True),
                    counts=dict(keys=len(keys), inputs=inputs), history=dict(keys=len(keys), all_identical=True),
                    files=dict(sorted(files.items())))
        C.atomic_bytes(n0 / 'SEAL.json', C.dump(seal))
        os.chmod(n0 / 'SEAL.json', 0o400)
        with open(self.logs / 'n0_U.jsonl', 'w') as f:
            f.writelines(json.dumps(r) + '\n' for r in log)
        q = W / 'private/queue/U'
        R, Pq, far, rows = propose.build('U', keys, n0, lambda k: (f'U_PREV~V1~sprivate/inputs/{k}.npy', prev / 'private/inputs' / f'{k}.npy'),
                                         None, False, tasks)
        propose.write_queue('U', q, R, Pq, far, rows, dict(keys=len(keys), n0_seal_sha256=C.sha_file(n0 / 'SEAL.json')), tasks)
        for t in tasks:
            self.RD.render_queue('U', t, 'main', 1, series_dir=str(prev / 'private/inputs'))
            self.ask('U', t, 'main', retry=t == 'R')
        self.P.write_index('U', W)
        apply.run_stage('U', keys, n0, q, W / 'private/answers/U/answers_index.csv', W / 'private/pred/U', False, tasks)
        ev._seal_cmd('U')
        ev._ksel_cmd('U')
        ev._tech_cmd('U')
        src = Path(os.environ['TSB_SRC'])
        real = subprocess.check_output

        def fake_git(cmd, *a, **k):
            if cmd[:2] == ['git', 'rev-parse']:
                return '2d7471eb05d94061bdb5ffbbc38741201124e9e9\n'
            if cmd[:2] == ['git', 'show']:
                return (src / 'Datasets/File_List/TSB-AD-U-Eva.csv').read_bytes()
            return real(cmd, *a, **k)
        with mock.patch('subprocess.check_output', fake_git):
            eu.bundles()
        subprocess.run(['bash', str(W / 'code/start_scoring_vlm.sh'), '--tasks', ','.join(tasks)], check=True,
                       env=dict(os.environ, PROCS_ORIG=os.environ.get('VPACK_PROCS', '4'), PY=sys.executable),
                       stdout=subprocess.DEVNULL)
        eu.events(int(os.environ.get('VPACK_PROCS', '4')))
        replay = eu.n0_replay

        def fake_history(risk, metrics, dest):
            # Fixture-only reference: the same N0 cells (VE dry-run pattern), so the history check is exercised.
            h = []
            for r in risk[(risk.level == 'ALL') & (risk.method == 'N0') & (risk.scope != 'U281')].to_dict('records'):
                row = dict(scope=r['scope'], direction=r['direction'], alpha=r['alpha'], dataset='ALL', method='N0', seed=0)
                row.update({qq: r[c] for qq, c in eu.HIST_COUNTS.items()})
                m = metrics[(metrics.scope == r['scope']) & (metrics.group == 'ALL') & (metrics.direction == r['direction']) &
                            (metrics.method == 'N0')]
                for qq, (mode, al, met) in eu.HIST_MAP.items():
                    row[qq] = m[(m.metric == met) & (m['mode'] == mode) & (m.alpha == (r['alpha'] if al == 'A' else al))].value.iloc[0]
                h.append(row)
            out = Path(os.environ['UFINAL']) / 'review/evidence'
            out.mkdir(parents=True, exist_ok=True)
            ev.write_csv(pd.DataFrame(h), out / 'methods.csv')
            return replay(risk, metrics, dest)
        with mock.patch.object(eu, 'n0_replay', fake_history):
            eu.aggregate_u()
        self.ag.decide()
        self.ag.export()


def fake_prev(root):
    """Fake previous-round tree with the registered structure (350 keys, 23 groups, 71 frozen incl. u0044/u0047).
    Random series and labels only; adapted from VE's dry-run fixture."""
    import numpy as np
    import veval as ev
    from tsb_score_vlm import window_for
    rng = np.random.default_rng(11)
    prev = Path(root) / 'prev'
    for p in (prev / 'private/inputs', prev / 'private/truth', prev / 'public/tsb_u_detector_v1'):
        p.mkdir(parents=True, exist_ok=True)
    keys = [f'u{i:04d}' for i in range(1, 351)]
    others = [f'D{i:02d}' for i in range(1, 20)]
    sizes = [14] * 17 + [9, 19]
    ds = ['YAHOO'] * 30 + ['SMAP'] * 16 + ['NAB'] * 28 + ['MSL'] * 10 + sum([[o] * s for o, s in zip(others, sizes)], [])
    ds = [str(v) for v in rng.permutation(ds)]
    for k in ('u0044', 'u0047'):
        i = keys.index(k)
        if ds[i] != 'MSL':
            j = next(j for j, v in enumerate(ds) if v == 'MSL' and keys[j] not in ('u0044', 'u0047'))
            ds[i], ds[j] = ds[j], ds[i]
    frozen = [k for k, d in zip(keys, ds) if d in ('YAHOO', 'SMAP')]
    frozen += [k for k, d in zip(keys, ds) if d == 'NAB'][:18]
    msl = [k for k, d in zip(keys, ds) if d == 'MSL']
    frozen += ['u0044', 'u0047'] + [k for k in msl if k not in ('u0044', 'u0047')][:5]
    rows, inputs = [], []
    for i, (k, d) in enumerate(zip(keys, ds)):
        T = 660 + 7 * (i % 5)
        x = np.sin(np.arange(T) * (2 * np.pi / 6)) + 0.1 * rng.standard_normal(T)
        y = np.zeros(T, np.int8)
        if i % 5 == 1:
            for s, w in ((40 + i % 50, 1), (150, 1 + i % 9), (220, 70 if i % 3 == 0 else 3)):
                y[s:s + w] = 1
                x[s:s + w] += .01
        np.save(prev / 'private/inputs' / f'{k}.npy', x)
        np.save(prev / 'private/truth' / f'{k}.npy', y)
        inputs.append(dict(key=k, T=T, windows=1, input_sha256=ev.array_sha(x)))
        rows.append(dict(order=i + 1, key=k, dataset=d, overlap=int(k in frozen),
                         overlap_verified=int(k in frozen and k not in ('u0044', 'u0047')), T=T, dropped=0,
                         w=window_for(x), status='OK'))
    pd.DataFrame(rows).to_csv(prev / 'public/tsb_u_detector_v1/roster.csv', index=False)
    pd.DataFrame(inputs).to_csv(prev / 'private/inputs.csv', index=False)
    pd.DataFrame(dict(key=sorted(frozen), dataset=[ds[keys.index(k)] for k in sorted(frozen)])).to_csv(
        prev / 'public/tsb_u_detector_v1/overlap.csv', index=False)
    ev.dump_json(dict(overlap=dict(frozen_list=71, constant_run_only=['u0044', 'u0047'], verified_whole_or_subsegment=69,
                                   classes={'identical': 30, 'partial': 2, 'u_subsegment_of_p11': 39}, note='fixture',
                                   frozen_by_dataset={'MSL': 7, 'NAB': 18, 'SMAP': 16, 'YAHOO': 30})),
                 prev / 'private/freeze.json')
    return prev, keys


def u_env(parent):
    """Fake U_PREV / UFINAL / TSB_SRC / TSB_SPEC for the U fixture (the scorer imports TSB_AD from the venv)."""
    parent = Path(parent)
    src, spec = parent / 'fake_src', parent / 'fake_spec'
    lst = src / 'Datasets/File_List/TSB-AD-U-Eva.csv'
    lst.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text('file\nfixture_only.csv\n')
    spec.mkdir(exist_ok=True)
    (spec / 'upstream.sha256').write_text(sha(lst.read_bytes()) + '  Datasets/File_List/TSB-AD-U-Eva.csv\n')
    return dict(U_PREV=str(parent / 'prev'), UFINAL=str(parent / 'history'), TSB_SRC=str(src), TSB_SPEC=str(spec))


def build_world(W):
    w = World(W)
    args = w.serving()
    w.stage('dev')
    time.sleep(0.01)
    w.freeze(args)
    time.sleep(0.01)
    w.stage('confirm')
    w.release()


# ============================================================================ end-to-end fixture tests
def make_world(parent):
    # Distinctive basename: both scanners treat the $VWORK basename as a private word.
    W = Path(parent) / ('vpkw-' + Path(parent).name.rsplit('-', 1)[-1].lower())
    for d in ('code/prompts', 'inputs', 'private', 'public', 'logs', 'out'):
        (W / d).mkdir(parents=True)
    os.chmod(W, 0o700)
    for p in HERE.iterdir():
        if p.is_file() and not p.name.endswith(('.pyc', '.tmp')):
            shutil.copy2(p, W / 'code' / p.name)
    for p in (HERE / 'prompts').iterdir():
        shutil.copy2(p, W / 'code/prompts' / p.name)
    return W


def env_for(W):
    e = dict(os.environ, **BLAS)
    e['VWORK'] = str(W)
    e.pop('PYTHONPATH', None)
    e.pop('PYTHONOPTIMIZE', None)
    return e


def run(cmd, W, check=True, env=None, **kw):
    r = subprocess.run(cmd, env=dict(env_for(W), **(env or {})), cwd=W / 'code', capture_output=True, text=True, **kw)
    if check and r.returncode:
        raise AssertionError(f'{cmd[:3]} rc={r.returncode}\n' + (r.stdout[-3000:] + r.stderr[-6000:]))
    return r


def py(W, *args, **kw):
    return run([sys.executable, '-B', *map(str, args)], W, **kw)


def tool(W, script, *args, **kw):
    return py(W, W / 'code' / script, *args, **kw)


def resign(pub):
    """Recompute checks.json members after a deliberate mutation (privacy checks must then still fail)."""
    c = json.loads((pub / 'checks.json').read_bytes())
    files = {p.relative_to(pub).as_posix() for p in pub.rglob('*') if p.is_file()} - {'SHA256SUMS', 'checks.json'}
    c['members'] = {k: vc.sha(pub / k) for k in files}
    (pub / 'checks.json').write_text(json.dumps(c, indent=1, sort_keys=True) + '\n')


@unittest.skipIf(os.environ.get('VPACK_E2E', '1') == '0', 'end-to-end fixture disabled')
class EndToEnd(unittest.TestCase):
    """STOP / no-U path end to end (both confirm gates fail on the fixture's scripted replies)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tmp_root()
        cls.W = W = make_world(cls.tmp)
        t0 = time.time()
        py(W, W / 'code/test_vpack.py', '--build', W, timeout=3600)
        cls.build_s = time.time() - t0
        t0 = time.time()
        cls.asm = tool(W, 'vassemble.py', check=False, timeout=1800)
        cls.asm_s = time.time() - t0

    @classmethod
    def tearDownClass(cls):
        if os.environ.get('VPACK_KEEP') != '1':
            for p in Path(cls.tmp).rglob('*'):
                if not p.is_symlink():
                    os.chmod(p, 0o700 if p.is_dir() else 0o600)
            shutil.rmtree(cls.tmp)

    def setUp(self):
        self.assertEqual(self.asm.returncode, 0, self.asm.stdout[-2000:] + self.asm.stderr[-6000:])

    def test_1_bundle(self):
        W = self.W
        pub = W / 'release'
        dec = json.loads((pub / 'decision.json').read_bytes())
        self.assertEqual(vc.release_tasks(dec), set())
        self.assertFalse((pub / 'u').exists())
        for t in 'RP':
            self.assertNotEqual(dec['confirm'][t]['status'], 'PASS')
        self.assertEqual(dec['decision']['V'], 'NOT_RUN')
        r = tool(W, 'vcheck_bundle.py', pub, '--pack-check', check=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        for bad in (['--tasks', 'R'], ['--tasks', 'P'], ['--tasks', 'R,P']):
            self.assertEqual(tool(W, 'vcheck_bundle.py', pub, '--pack-check', *bad, check=False).returncode, 1)
        stages = set(pd.read_csv(pub / 'roster.csv', dtype=str).stage)
        self.assertEqual(stages, {'dev', 'confirm'})
        cols = set(pd.read_csv(pub / 'actions.csv.gz', dtype=str, nrows=1).columns)
        self.assertFalse(cols & {'add_t', 'id_map', 'raw_text', 'parsed', 'cache_key', 'image_sha256'})
        readme = (pub / 'README.md').read_text()
        self.assertIn('not run', readme)
        self.assertFalse((pub / 'synth/fixed_summary.csv').exists())
        self.assertTrue((pub / 'tech.csv').exists())

    def test_2_sources_restore(self):
        pub = self.W / 'release'
        man = pd.read_csv(pub / 'code/MANIFEST.txt', dtype=str, keep_default_na=False)
        fz = json.loads(vc.restore((pub / 'freeze.json').read_bytes()))
        self.assertEqual(vc.sha(self.W / 'public/freeze.json'), sha(vc.restore((pub / 'freeze.json').read_bytes())))
        self.assertTrue(fz['code'])
        subst = 0
        for r in man.itertuples():
            data = (pub / r.file).read_bytes()
            raw = vc.restore(data)
            src = self.W / 'code' / (r.file.split('/', 1)[1] if r.file.startswith('code/') else r.file)
            self.assertEqual(raw, src.read_bytes(), r.file)
            self.assertEqual(sha(raw), r.original_sha256)
            self.assertEqual(sha(data), r.published_sha256)
            subst += int(r.substituted)
        self.assertGreater(subst, 0)
        self.assertNotIn('code/BRIEF.md', set(man.file))
        self.assertFalse(any(Path(f).name.startswith('.') for f in man.file))

    def test_3_pack(self):
        W = self.W
        sh = W / 'code/vpack.sh'
        for bad in (['--tasks', 'R'], ['--tasks', 'P'], [str(W / 'private/pred/dev')]):
            r = run(['bash', str(sh), *bad], W, check=False)
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse((W / 'out/vlm_parallel_v1.zip').exists())
        r = run(['bash', str(sh), str(W / 'private/pred/confirm'), str(W / 'private/pred/dev')], W, check=False)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-3000:])
        z = W / 'out/vlm_parallel_v1.zip'
        self.assertTrue(z.is_file() and (W / 'out/vlm_parallel_v1.zip.sha256').is_file())
        self.assertIn('CHECK_BUNDLE OK', r.stdout)
        self.assertEqual(tool(W, 'vcheck_bundle.py', W / 'release', '--archive', z, check=False).returncode, 0)
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
        self.assertIn('SHA256SUMS', names)
        self.assertFalse([n for n in names if n.startswith('u/') or n.endswith(('.png', '.npz', '.npy', '.jsonl'))])
        # refuse to overwrite an existing package
        before = z.read_bytes()
        self.assertNotEqual(run(['bash', str(sh)], W, check=False).returncode, 0)
        self.assertEqual(z.read_bytes(), before)
        # tampered archive fails verification
        bad = Path(self.tmp) / 'bad'
        bad.mkdir()
        shutil.copy(z, bad / z.name)
        with zipfile.ZipFile(bad / z.name, 'a') as zf:
            zf.writestr('extra.txt', 'x')
        (bad / (z.name + '.sha256')).write_text(vc.sha(bad / z.name) + '  ' + z.name + '\n')
        with self.assertRaises(ValueError):
            vc.verify_archive(W / 'release', bad / z.name)
        # unzip into a fresh directory: identical member bytes and inner sums
        ex = Path(self.tmp) / 'unz'
        with zipfile.ZipFile(z) as zf:
            zf.extractall(ex)
        for line in (ex / 'SHA256SUMS').read_text().splitlines():
            h, rel = line.split('  ', 1)
            self.assertEqual(vc.sha(ex / rel), h)

    def mutate(self, rel, fn):
        dst = Path(tempfile.mkdtemp(dir=self.tmp)) / 'pub'
        shutil.copytree(self.W / 'release', dst)
        p = dst / rel
        fn(p)
        resign(dst)
        return dst

    def test_4_fail_closed(self):
        W = self.W
        with mock.patch.dict(os.environ, VWORK=str(W)):
            vc.validate(W / 'release')
            def csv_add(col, val):
                def f(p):
                    df = pd.read_csv(p, dtype=str, keep_default_na=False)
                    df[col] = val
                    df.to_csv(p, index=False, compression='gzip' if p.name.endswith('.gz') else None)
                return f
            cases = [('roster.csv', csv_add('start', '12')), ('actions.csv.gz', csv_add('raw_text', 'x')),
                     ('actions.csv.gz', csv_add('note', '{"choice":"none","recovery":"no"}')),
                     ('metrics.csv', csv_add('note', '.'.join(['192', '168', '0', '9']))),
                     ('metrics.csv', csv_add('note', '/' + 'home/x/y')),
                     ('metrics.csv', csv_add('note', vc.private_words()[0])),
                     ('proposals.csv.gz', csv_add('question_id', 'R/T-dev-0a1b2c3d/4')),
                     ('README.md', lambda p: p.write_text(p.read_text() + '\n[' + ','.join(['1'] * 40) + ']\n')),
                     ('code/apply.py', lambda p: p.write_bytes(p.read_bytes() + b'\n# ' + b'/' + b'home/x\n')),
                     ('cost.csv', lambda p: p.write_text(p.read_text() + p.read_text().splitlines()[-1] + '\n')),
                     ('u/official/Uni_N0_Bi.csv', lambda p: (p.parent.mkdir(parents=True), p.write_text('file\n'))),
                     ('decision.json', lambda p: p.write_text(p.read_text().replace('"STOP_R"', '"PASS"', 1))),
                     ('protocol.json', lambda p: p.write_bytes(p.read_bytes() + b' ')),
                     ('extra.png', lambda p: p.write_bytes(b'\x89PNG')),
                     ('series.csv.gz', lambda p: p.write_bytes(gzip.compress(gzip.decompress(p.read_bytes())[:-200]))),
                     ('code/MANIFEST.txt', lambda p: p.write_text(p.read_text().replace('code/apply.py,', 'code/apply2.py,')))]
            for rel, fn in cases:
                with self.assertRaises(Exception, msg=rel):
                    vc.validate(self.mutate(rel, fn))
            # checks.json digest is enforced too (no resign)
            dst = Path(tempfile.mkdtemp(dir=self.tmp)) / 'pub'
            shutil.copytree(W / 'release', dst)
            vc.validate(dst)
            with open(dst / 'metrics.csv', 'a') as f:
                f.write('\n')
            with self.assertRaises(ValueError):
                vc.validate(dst)

    def test_5_seal_tamper_and_assembly_refusals(self):
        W = self.W
        p = W / 'private/pred/confirm/actions_P.csv'
        orig = p.read_bytes()
        os.chmod(p, 0o600)
        try:
            p.write_bytes(orig + b'\n')
            r = tool(W, 'vcheck_bundle.py', W / 'release', '--pack-check', check=False)
            self.assertEqual(r.returncode, 1)
        finally:
            p.write_bytes(orig)
            os.chmod(p, 0o400)
        # assembling again refuses an existing release/
        self.assertNotEqual(tool(W, 'vassemble.py', check=False).returncode, 0)
        # explicit task list that differs from the release receipt
        rel = W / 'release'
        rel.rename(W / 'release.keep')
        try:
            for t in ('R', 'P', 'R,P'):
                self.assertNotEqual(tool(W, 'vassemble.py', '--tasks', t, check=False).returncode, 0)
                self.assertFalse(rel.exists())
            u = W / 'private/answers/U'
            u.mkdir()
            self.assertNotEqual(tool(W, 'vassemble.py', check=False).returncode, 0)
            u.rmdir()
            q = W / 'private/answers/confirm/quarantine.jsonl'
            q.write_text('{}\n')
            self.assertNotEqual(tool(W, 'vassemble.py', check=False).returncode, 0)
            q.unlink()
        finally:
            (W / 'release.keep').rename(rel)
        self.assertFalse([p for p in W.iterdir() if p.name.startswith('.assembling-')])

    def test_6_released_u(self):
        """Convert the same fixture to a U release (VPACK_U=P default, or R, or R,P; 0 skips)."""
        tasks = os.environ.get('VPACK_U', 'P')
        if tasks == '0':
            self.skipTest('VPACK_U=0')
        W = self.W
        shutil.rmtree(W / 'release')
        for p in (W / 'out').iterdir():
            p.unlink()
        t0 = time.time()
        r = py(W, W / 'code/test_vpack.py', '--build-u', W, tasks, env=u_env(self.tmp), check=False, timeout=7200)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-6000:])
        build_s = time.time() - t0
        want = set(tasks.split(','))
        for other in {'R', 'P', 'R,P'} - {tasks}:
            self.assertNotEqual(tool(W, 'vassemble.py', '--tasks', other, check=False).returncode, 0, other)
            self.assertFalse((W / 'release').exists())
        r = tool(W, 'vassemble.py', '--tasks', tasks, check=False, timeout=3600)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-6000:])
        pub = W / 'release'
        dec = json.loads((pub / 'decision.json').read_bytes())
        self.assertEqual(vc.release_tasks(dec), want)
        for t in 'RP':
            st = dec['decision'][t]
            if t in want:
                self.assertIn(st, ('KEEP_' + t, 'HOLD_' + t, 'INCOMPLETE', 'INSUFFICIENT'))
                self.assertEqual(dec['U'][t]['status'], st)
            else:
                self.assertEqual(dec['U'][t], dict(status='NOT_RUN'))
        self.assertEqual(dec['release']['V_released'], 'R' in want)
        if 'R' not in want:
            self.assertEqual((dec['decision']['V'], dec['U']['V']), ('NOT_RUN', dict(status='NOT_RUN')))
        arms = vc.R if 'R' in want else ('N0',)
        names = {p.relative_to(pub).as_posix() for p in pub.rglob('*') if p.is_file()}
        self.assertEqual({n for n in names if n.startswith('u/')}, vc.official(want))
        self.assertEqual(len([n for n in names if n.startswith('u/official/')]), 2 * len(arms))
        for name, released in (('peaks.csv', 'P'), ('veto.csv', 'R'), ('rank_effects.csv', 'R'), ('matched_k.csv', 'R')):
            st = set(pd.read_csv(pub / name, dtype=str, usecols=['stage']).stage)
            self.assertEqual('U' in st, released in want, name)
        ro = pd.read_csv(pub / 'roster.csv', dtype=str, keep_default_na=False)
        u = ro[ro.stage == 'U']
        self.assertEqual(len(u), 350)
        self.assertEqual(int(pd.to_numeric(u['R_sent'] if 'R' in want else u['P_sent']).sum()) > 0, True)
        if 'R' not in want:
            self.assertTrue((u.get('R_sent', pd.Series(['']*len(u))).isin(['', '0'])).all())
        act = pd.read_csv(pub / 'actions.csv.gz', dtype=str, keep_default_na=False)
        self.assertEqual(set(act[act.stage == 'U'].task), want)
        self.assertEqual(set(act[act.stage == 'U'].variant), {'main'})
        self.assertEqual(tool(W, 'vcheck_bundle.py', pub, '--pack-check', check=False).returncode, 0)
        self.assertEqual(tool(W, 'vcheck_bundle.py', pub, '--pack-check', '--tasks', tasks, check=False).returncode, 0)
        seals = [str(W / 'private/pred' / s) for s in ('dev', 'confirm', 'U')]
        sh = str(W / 'code/vpack.sh')
        self.assertNotEqual(run(['bash', sh, *seals[:2]], W, check=False).returncode, 0)
        r = run(['bash', sh, '--tasks', tasks, *seals], W, check=False)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-3000:])
        with zipfile.ZipFile(W / 'out/vlm_parallel_v1.zip') as zf:
            self.assertEqual({n for n in zf.namelist() if n.startswith('u/')}, vc.official(want))
        # extra unreleased official table, U rows of an unreleased task, or a missing official table fail
        with mock.patch.dict(os.environ, VWORK=str(W)):
            vc.validate(pub, tasks)
            other = 'Uni_R_F.csv' if 'R' not in want else None
            if other:
                bad = self.mutate('u/official/' + other, lambda p: shutil.copy(p.parent / 'Uni_N0_F.csv', p))
                with self.assertRaises(ValueError):
                    vc.validate(bad)
            bad = self.mutate('u/official/Uni_N0_Bi.csv', lambda p: p.unlink())
            with self.assertRaises(Exception):
                vc.validate(bad)
            bad = self.mutate('u/official/Uni_N0_F.csv', lambda p: p.write_text(p.read_text().replace('u0350', 'u0351')))
            with self.assertRaises(Exception):
                vc.validate(bad)
        print(f'U fixture {tasks}: build {build_s:.0f}s', file=sys.stderr)


class Result(unittest.TextTestResult):
    rows = []
    t0 = None

    def startTest(self, test):
        Result.t0 = time.time()
        super().startTest(test)

    def _add(self, test, status):
        Result.rows.append(dict(status=status, test=test.id(), file='test_vpack.py',
                                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                seconds=round(time.time() - (Result.t0 or time.time()), 3)))

    def addSuccess(self, test):
        super().addSuccess(test)
        self._add(test, 'PASS')

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._add(test, 'FAIL')

    def addError(self, test, err):
        super().addError(test, err)
        self._add(test, 'ERROR')

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._add(test, 'SKIP')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('run without -O')
    if len(sys.argv) > 1 and sys.argv[1] == '--build':
        W = Path(sys.argv[2]).resolve()
        if W != HERE.parent or Path(os.environ['VWORK']).resolve() != W or not (W / 'code/test_vpack.py').is_file():
            sys.exit('fixture builder must run from the fixture code copy')
        build_world(W)
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == '--build-u':
        W = Path(sys.argv[2]).resolve()
        if W != HERE.parent or Path(os.environ['VWORK']).resolve() != W or Path(os.environ['U_PREV']).parent != W.parent:
            sys.exit('U fixture builder must run from the fixture code copy with fake U_PREV')
        World(W).to_u(tuple(sorted(sys.argv[3].split(','))), W.parent)
        sys.exit(0)
    prog = unittest.main(exit=False, testRunner=unittest.TextTestRunner(resultclass=Result, verbosity=2))
    if os.environ.get('VPACK_TESTS_CSV'):
        pd.DataFrame(Result.rows).to_csv(os.environ['VPACK_TESTS_CSV'], index=False)
    sys.exit(0 if prog.result.wasSuccessful() else 1)
