"""CPU-only: temporary rosters, tiny fake PNGs, real CLI/cache/parser, no network."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import ask_local as ask
import parse as P
import render as rd
import call_stage as runner


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def lines(items):
    return ''.join(json.dumps(r) + '\n' for r in items)


class Stages(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pr = self.root / 'private'
        self.enterContext(patch.dict(os.environ, VWORK=str(self.root), U_PREV=str(self.root), CUDA_VISIBLE_DEVICES=''))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(rd, 'render_r', side_effect=lambda *a: b'R' + a[1].tobytes()))
        self.enterContext(patch.object(rd, 'render_p', side_effect=lambda x, seg, anchor, m: P.canon(m).encode()))
        self.post = self.enterContext(patch.object(ask, 'post', side_effect=self.fake_post))
        self.calls = []
        self.gpu = self.root / 'GPU_OK'
        self.opts = ['--workers', '1', '--structured', 'guided_json']

    def fake_post(self, url, data, timeout):
        if url.endswith('/tokenize'):
            return 200, {'count': 10}, '', 'ok'
        self.assertEqual(timeout, 600)
        fields = json.loads(data)['guided_json']['properties']
        self.calls.append('P' if 'choice' in fields else 'R')
        content = json.dumps({k: v['enum'][0] for k, v in fields.items()})
        return 200, dict(model=ask.MODEL, choices=[dict(message=dict(content=content))]), '', 'ok'

    def fixture(self, stage='dev', tasks='R,P'):
        self.opts += ['--stage', stage, '--tasks', tasks]
        self.ans = self.pr / 'answers' / stage
        self.queue = self.pr / 'queue' / stage
        synth = self.root / 'inputs' / 'synth' / stage
        x = np.arange(1200, dtype=float) % 67
        if stage == 'U':
            keys = [f'u{i:04}' for i in range(1, 351)]
            src = self.pr / 'inputs'
        else:
            src = synth / 'T'
            for t, n, pilot in zip(('T', 'FR', 'FP'), (128, 72, 44) if stage == 'dev' else (512, 256, 128), (32, 24, 20)):
                ids = [f'{t}-{stage}-{i:08x}' for i in range(n)]
                write(synth / f'keys_{t}.txt', '\n'.join(ids))
                if stage == 'dev':
                    write(self.pr / 'pilot' / f'first_{t}.txt', '\n'.join(ids[-pilot:]))
                if t == 'T':
                    keys = ids
                    continue
                (synth / t).mkdir()
                for q in ids:
                    np.savez(synth / t / f'{q}.npz', q=x[:180], b1=x[1:181], b2=x[2:182],
                             x=x[:300], seg=[115, 196], anchor=132, cands=[143, 186])
        src.mkdir(parents=True)
        n0 = self.pr / 'n0' / stage / 'SEAL.json'
        write(n0, dict(stage=stage, counts=dict(keys=len(keys), inputs={k: P.sha(x.tobytes()) for k in keys}),
                       files={f'n0/{stage}/{k}.npz': P.sha(k) for k in keys}))
        queues = {t: [] for t in tasks.split(',')}
        if 'R' in tasks:
            queues['R_far'] = []
        for k in (keys[0], keys[-1]):
            np.save(src / f'{k}.npy', x)
            base = dict(key=k, stage=stage, input_sha256=P.sha(x.tobytes()), n0_sha256=P.sha(k), variant='main')
            if 'R' in tasks:
                swap = rd.order_swap(k, 1)
                refs, spares = [[180, 360], [360, 540]], [[540, 720], [720, 900]]
                r = dict(base, task='R', question_id=f'R/{k}/1', j=1, view=[0, 180], middle=[60, 120],
                         order_swap=swap, refs=refs, spares=spares, B1=refs[int(swap)], B2=refs[int(not swap)])
                queues['R'].append(r)
                if stage != 'U':
                    queues['R_far'].append(dict(r, variant='far', B1=spares[int(swap)], B2=spares[int(not swap)]))
            if 'P' in tasks:
                cands = [12] if k == keys[0] else [12, 17]
                queues['P'].append(dict(base, task='P', question_id=f'P/{k}/0', alarm_id=0, seg=[1, 20],
                                        anchor=3, cands=cands, id_map=rd.id_map(k, 0, cands)))
        files = {'pool.csv': ''} | {t + '.jsonl': lines(q) for t, q in queues.items()}
        for name, data in files.items():
            write(self.queue / name, data)
        write(self.queue / 'QUEUE_SEAL.json', dict(stage=stage, tasks=sorted(tasks.split(',')),
              files={name: P.sha(data) for name, data in files.items()}, n0_seal_sha256=P.sha(n0.read_bytes()),
              counts=dict(keys=len(keys), **{t: len(q) for t, q in queues.items()})))

    def smoke_fixture(self, count=9):
        rows = []
        for t in 'RP':
            for i in range(1, count + 1):
                q = f'S-{t}-{i:02}'
                path, h = rd.write_png(self.root, 'dev', 'smoke', q, 'smoke', q.encode())
                m = {} if t == 'R' else {'b1': 10}
                row = rd._row('dev', 'smoke' + t, q, 'smoke', path, h, sorted(m), m, None, h)
                rows.append(row)
        rd.merge_index(self.root, 'dev', rows)
        # Seed already-completed smoke attempts locally, without invoking smoke or ask.
        for t in ('smokeR', 'smokeP'):
            recs = []
            for row in ask.load_rows(self.root, 'dev', t, 'smoke', None):
                d, b = ask.build(t, row, dict(ask.SETTINGS, structured='guided_json'))
                body = ask.body_bytes(b, (self.root / row['path']).read_bytes())
                recs.append(dict(task=t, stage='dev', question_id=row['question_id'], variant='smoke',
                                 request=d, cache_key=ask.cache_key(d, 'smoke'), body_sha256=P.sha(body),
                                 attempt=1, http_status=200, status='invalid', parsed=None, raw_text='', response_model=ask.MODEL))
            write(self.ans / (t + '.jsonl'), lines(recs))

    def go(self, step):
        runner.main([step, *self.opts])

    def refused(self, step):
        before = self.post.call_count
        with self.assertRaises((ValueError, RuntimeError, SystemExit, OSError)):
            self.go(step)
        self.assertEqual(before, self.post.call_count)

    def test_dev(self):
        self.fixture()
        self.go('prepare')
        self.go('prepare')
        self.post.assert_not_called()
        self.smoke_fixture()
        self.refused('pilot')
        self.gpu.touch()
        self.refused('main')
        self.go('pilot')
        self.assertEqual(self.calls, ['R'] * 25 + ['P'] * 21)
        self.assertEqual(P.load_jsonl(self.ans / 'R.jsonl')[0]['question_id'], 'R/T-dev-0000007f/1')
        self.go('pilot')
        self.refused('audits')
        self.go('main')
        self.assertEqual(self.calls[46:], ['R'] * 51 + ['P'] * 25)
        self.refused('verify')
        self.go('audits')
        self.go('main')
        self.go('audits')
        self.assertEqual(len(self.calls), 130)
        self.gpu.unlink()
        self.go('verify')
        rows = ask.csv_rows(self.ans / 'answers_index.csv')
        self.assertEqual(len(rows), 148)
        self.assertFalse(any(r['variant'] == 'near' for r in rows))
        self.assertEqual(len(ask.csv_rows(self.pr / 'audit' / 'dev' / 'consistency.csv')), 8)

    def test_confirm_and_index(self):
        self.fixture('confirm')
        self.go('prepare')
        self.gpu.touch()
        self.refused('pilot')
        self.go('main')
        self.go('audits')
        self.go('verify')
        self.assertEqual(len(self.calls), 398)
        p = self.ans / 'answers_index.csv'
        write(p, 'corrupt')
        self.refused('verify')
        self.assertEqual(p.read_text(), 'corrupt')

    def test_stop_resume(self):
        self.fixture('U', 'R,P')
        self.go('prepare')
        self.gpu.touch()

        def stop_after_one(url, data, timeout):
            if not url.endswith('/tokenize'):
                self.gpu.unlink()
            return self.fake_post(url, data, timeout)

        self.post.side_effect = stop_after_one
        with self.assertRaises((ValueError, SystemExit)):
            self.go('main')
        self.assertEqual(self.calls, ['R'])
        self.gpu.touch()
        self.post.side_effect = self.fake_post
        self.opts[3] = 'structured_outputs.json'
        self.refused('main')
        self.opts[3] = 'guided_json'
        self.go('main')
        self.assertEqual(self.calls, ['R', 'R', 'P', 'P'])
        self.go('verify')

    def test_http_timeout_no_retry(self):
        self.fixture('U', 'P')
        self.go('prepare')
        self.gpu.touch()
        self.post.side_effect = lambda *args: (200, None, '', 'timeout')
        self.go('main')
        self.go('verify')
        rows = P.load_jsonl(self.ans / 'P.jsonl')
        self.assertEqual([r['attempt'] for r in rows], [1, 1])
        self.assertEqual(json.loads((self.ans / 'verify.done.json').read_text())['counts']['P/main']['technical_failures'], 2)

    def test_limited(self):
        self.fixture('U', 'P')
        self.go('prepare')
        self.gpu.touch()
        self.refused('pilot')
        self.refused('audits')
        self.go('main')
        self.go('verify')
        self.assertEqual(self.calls, ['P', 'P'])
        self.opts[-1] = 'R,P'
        self.refused('main')

    def test_attempts(self):
        self.fixture('U', 'R')
        self.go('prepare')
        self.gpu.touch()
        self.go('main')
        p = self.ans / 'R.jsonl'
        first, second = P.load_jsonl(p)
        for bad in ([], [first], [first, first, second], [first, dict(first, attempt=2), second],
                    [dict(first, variant='near'), second], [dict(first, body_sha256='bad'), second],
                    [dict(first, cache_key='bad'), second], [dict(first, request=dict(first['request'], image_sha256='bad')), second]):
            write(p, lines(bad))
            self.refused('verify')
            self.refused('main')
        write(p, lines([first, second]))
        self.go('verify')
        self.assertEqual(len(self.calls), 2)

    def test_retry(self):
        self.fixture('U', 'R')
        self.go('prepare')
        self.gpu.touch()
        self.post.side_effect = lambda url, data, timeout: (None, None, '', 'timeout')
        self.go('main')
        self.go('main')
        self.go('verify')
        self.assertEqual([r['attempt'] for r in P.load_jsonl(self.ans / 'R.jsonl')], [1, 2, 1, 2])

    def test_smoke_cap_and_seal(self):
        self.fixture()
        self.go('prepare')
        self.gpu.touch()
        self.smoke_fixture(21)
        with self.assertRaisesRegex(ValueError, 'smoke .* cap'):
            self.go('pilot')
        self.post.assert_not_called()
        write(self.queue / 'R.jsonl', '')
        self.refused('prepare')

    def test_fixed_change(self):
        self.fixture()
        self.go('prepare')
        p = next((self.root / 'inputs' / 'synth' / 'dev' / 'FP').glob('*.npz'))
        p.write_bytes(b'changed')
        self.refused('prepare')

    def test_image_change(self):
        self.fixture('U', 'R')
        self.go('prepare')
        self.gpu.touch()
        p = next((self.pr / 'render' / 'U' / 'R').glob('*.png'))
        p.write_bytes(b'changed')
        self.refused('main')
        self.refused('prepare')
        self.assertEqual(p.read_bytes(), b'changed')


if __name__ == '__main__':
    unittest.main()
