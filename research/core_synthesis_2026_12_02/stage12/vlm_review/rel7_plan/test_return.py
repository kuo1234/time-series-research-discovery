import csv
from hashlib import sha256
from pathlib import Path
from subprocess import run
import sys
import tempfile
import unittest
from zipfile import ZipFile
from gate7 import schedule
from pack_return import COMMON, EXTRA, content

HERE = Path(__file__).resolve().parent


class TestPackaging(unittest.TestCase):
    def test_budget(self):
        with (HERE/'jobs.csv').open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows),len({r['job'] for r in rows}))
        self.assertEqual(dict(schedule()),{r["job"]:int(r["max_new_calls"]) for r in rows
                                            if r["hardware"]=="GPU"})

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)/'staging'
            out = Path(tmp)/'out'
            d.mkdir()
            for name in ('README.md','environment.txt','tests.txt','commands.md','decision.md',
                         'verify_public.py'):
                (d/name).write_text('# packaging fixture only')
            for k in COMMON+EXTRA['rel7']:
                (d/(k+'.csv')).write_text('version,panel,arm,scope,units,missing,status\n'
                                         'test,test,test,test,test,1,NOT_RUN\n')
            (d/'manifest.json').write_text('{"line":"rel7","deployment":false,"privacy_reviewed":true}')
            (d/'locks.json').write_text('{"test":true}')
            args = [sys.executable,'-IB',str(HERE/'pack_return.py'),'rel7',str(d),str(out)]
            run(args,check=True)
            archive = out/'vlm_rel7_review_v1.zip'
            with ZipFile(archive) as z:
                self.assertEqual(len(z.namelist()),29)
                self.assertIsNone(z.testzip())
            self.assertEqual(sha256(archive.read_bytes()).hexdigest(),
                             archive.with_suffix('.zip.sha256').read_text().split()[0])
            self.assertNotEqual(run(args,capture_output=True).returncode,0)
            bad = d/'unlisted.txt'
            bad.write_text('sensitive')
            with self.assertRaises(ValueError):
                content('rel7',d)
            bad.unlink()
            with (d/'jobs.csv').open('w') as f:
                f.write('version,panel,arm,scope,units,missing,status,position\n'
                        'test,test,test,test,test,1,NOT_RUN,0\n')
            with self.assertRaises(ValueError):
                content('rel7',d)


if __name__ == '__main__':
    unittest.main()
