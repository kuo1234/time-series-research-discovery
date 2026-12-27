"""Run only after reviewing these public files. Explicit allowlist; never recurse."""
import hashlib
import json
from pathlib import Path
import zipfile

from verify_d13 import verify


FILES = ('README.md', 'd13_gate.py', 'd13_views.py', 'finalize.py', 'pack_d13.py',
         'run.sh', 'test_gate.py', 'test_views.py', 'verify_d13.py', 'tests.log',
         'prelock.py', 'prelock.json', 'run_receipt.json', 'cf13.py',
         'receipt.json', 'gpu_controls.csv', 'gpu_cost.csv', 'phase.csv')


def line(name):
    p = Path(name)
    if not p.is_file() or p.is_symlink():
        raise ValueError(name)
    return hashlib.sha256(p.read_bytes()).hexdigest()+'  '+name+'\n'


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    print('VERIFIED', verify(Path.cwd()))
    assert line('prelock.json').split()[0] == '4db5fc1325f7efaf67c719d347dec41b30a850e1a4c03e6e1eedace412985fe5'
    lock = json.loads(Path('prelock.json').read_bytes())
    assert line('run_receipt.json').split()[0] == lock['original_receipt_sha256']
    for name, digest in lock['code'].items():
        assert line(name).split()[0] == digest
    with open('SHA256SUMS', 'x') as f:
        f.writelines(line(name) for name in sorted(FILES))
    archive = 'night13_d_preflight_v1.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(FILES + ('SHA256SUMS',)):
            z.write(name, 'gpu/'+name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name in FILES:
            assert z.read('gpu/'+name) == Path(name).read_bytes()
    with open(archive+'.sha256', 'x') as f:
        f.write(line(archive))
    print(line(archive).strip())
