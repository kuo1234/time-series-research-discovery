"""CPU-only, from B after sourcing env.sh. All data and output go to a temporary tree."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import b_run as B
import sensitivity as S


class Resume(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.r = dict(id='series', train_end=500, T=1200, P0=120)
        self.key = B.L.key(self.r['id'])
        self.out = root/'B/out_v2'/self.key
        self.out.mkdir(parents=True)
        for module, attr, value in [(B, 'OUT', self.out.parent), (B.L, 'X', root)]:
            p = patch.object(module, attr, value)
            p.start()
            self.addCleanup(p.stop)

    def test_cache(self):
        rep = 'W240-L6'
        source = self.out/f'{rep}.npz'
        source.write_bytes(b'first')
        path = self.out/'cache.json'
        def fake(r, name):
            return [dict(id=r['id'], rep=name, arm=f'SOFT{l:g}') for l in B.LAMBDAS]
        path.write_text(json.dumps(fake(self.r, rep)))  # legacy list
        with patch.object(S, 'one', side_effect=fake) as compute:
            def check(n):
                S.cached(path, self.r, rep)
                self.assertEqual(compute.call_count, n)
            check(1)
            check(1)
            source.write_bytes(b'second')
            check(2)
            with patch.object(S, 'VERSION', 'changed'):
                check(3)
                with patch.object(B, 'LAMBDAS', (0., .125)):
                    check(4)
                    obj = json.loads(path.read_text())
                    self.assertEqual(obj['inputs']['lambdas'], [0., .125])
                    obj['rows'].pop()
                    path.write_text(json.dumps(obj))
                    check(5)

    def test_stale_files_do_not_satisfy_missing_plan(self):
        plan = B.L.X/'A/out'/self.key
        plan.mkdir(parents=True)
        (plan/'plan.json').write_text('{"arms":{}}')
        for rep in B.REPS:
            (self.out/f'{rep}.npz').write_bytes(b'stale')
        self.assertFalse(B.run(self.r))
        with self.assertRaisesRegex(ValueError, 'incomplete v2'):
            B.verified_inputs(self.r)
        with patch.object(B, 'run', return_value=True):
            with self.assertRaisesRegex(ValueError, 'incomplete v2'):
                B.verified_inputs(self.r)


if __name__ == '__main__':
    unittest.main()
