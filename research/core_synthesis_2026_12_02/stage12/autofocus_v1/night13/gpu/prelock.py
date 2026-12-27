"""One-time, anonymous D prelock. Only CPU input: the externally pinned blind seal."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

from finalize import CPU_PIN


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


root = Path(__file__).resolve().parent
os.umask(0o077)
os.chdir(root)
sys.path.insert(0, str(Path.home()/'night13_plan'))
from d13_gate import PINS, signals
from d13_views import blind_batch, validate

raw = Path('../cpu/sealed.json').read_bytes()
smoke = blind_batch(raw, CPU_PIN)
files = json.loads(raw)['files']
targets = {k: files[k]['meta']['targets'] for k in sorted(files)}
for item in targets.values():
    validate(item)
    if not all(type(v) is int for k in ('short', 'long', 'outside') for v in item[k]):
        raise ValueError('non-integer target')
    if not all(len(ab) == 2 and all(type(v) is int for v in ab) for ab in item['bands']):
        raise ValueError('invalid bands')
code = ('d13_gate.py', 'run.sh', 'd13_views.py', 'test_gate.py', 'test_views.py',
        'verify_d13.py', 'finalize.py', 'prelock.py')
snapshot = {name: Path(name).read_bytes() for name in code}
snapshot['cf13.py'] = (Path.home()/'night13_plan/cf13.py').read_bytes()
assert sha(snapshot['cf13.py']) == PINS['cf13.py']
assert sha(snapshot['d13_gate.py']) == 'a40ac6fcec8a872194691b36157edc405cf81f6a6b4863aa88d0b7a230639199'
cases = [[name, w, sha(z.astype('<f8').tobytes()), p, band] for name, w, z, p, band in signals()]
result = sha(Path('synthetic02/receipt.json').read_bytes())
assert result == 'fb203f8f6263de144b9aafcac42d51199045997e8214dd0e5b8f2873fae332ef'
lock = dict(protocol='NIGHT13 D CPU synthetic02 prelock v1', utc=datetime.datetime.now(
    datetime.timezone.utc).isoformat(), stage='after synthetic failure; before CPU opening; not a prediction seal',
    original_receipt_sha256=result, synthetic_status='FAIL_DISCRIMINATION',
    cpu_sealed_sha256=CPU_PIN, n_files=len(files), n_smoke=len(smoke),
    key_list_sha256=sha(canonical(sorted(files))), all_targets_sha256=sha(canonical(targets)),
    smoke_keys_sha256=sha(canonical(sorted(smoke))), smoke_targets_sha256=sha(canonical(smoke)),
    order='ascending opaque keys; first four only; no outcome selection',
    canonical='sorted compact ASCII JSON, no LF; targets = {opaque key: meta.targets}',
    synthetic_case_list_sha256=sha(canonical(cases)), synthetic_cases=18, controls_added=4,
    code={name: sha(data) for name, data in snapshot.items()}, pins=PINS,
    run='bash run.sh cpu synthetic02', seed=13, batch=8, precision='FP32 TF32 off',
    gate='min(single,double) > max(regular,seam) on two-donor acceptance rates; ties fail',
    rules=['cf13.accept: W60 L4; W240 L8 and L12; both donors; both directions',
           'no_event, self, same_patch: reject every layer, max real u,v <= 1e-6',
           'reverse case and donor order; decisions equal; column token and effect errors <= 1e-6',
           'column geometry and all-off/all-on restoration exact; any error stops',
           'fail: stop, no blind run; pass: report before expansion; no CPU scoring access'],
    cpu_scores_accessed=False, full_seal=False)
dest = Path('prelock_v1')
dest.mkdir(mode=0o700)
for name, data in {**snapshot, 'prelock.json': canonical(lock)+b'\n'}.items():
    with (dest/name).open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    (dest/name).chmod(0o400)
dest.chmod(0o500)
print('PRELOCK', sha((dest/'prelock.json').read_bytes()))
