"""GUARD01: integrity, frozen exchanges and geometry shared by both processes."""
import hashlib, io, json, os, sys
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('assertions required')
os.umask(0o077)
ROOT = Path(__file__).resolve().parent
NIGHT = ROOT.parent
assert Path.cwd() == NIGHT and ROOT.stat().st_mode & 0o077 == 0
assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ['JOBS'] == '1'
assert all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
SOURCES = ['PLAN.json','gu_core.py','gu_predict.py','gu_open.py']


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, pin):
    raw = Path(path).read_bytes()
    assert digest(raw) == pin
    return raw


def get(path, pin):
    return json.loads(read(path, pin))


def store(name, obj):
    path = ROOT / name
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    with path.open('xb') as f:
        f.write(raw)
    path.chmod(0o400)
    return digest(raw)


def source_hashes():
    return {name: digest((ROOT / name).read_bytes()) for name in SOURCES}


def arrays(path, pin, fields):
    with np.load(io.BytesIO(read(path, pin)), allow_pickle=False) as data:
        return {k:data[k] for k in fields if k in data}


def index(sources):
    assert source_hashes() == sources
    plan = get(ROOT/'PLAN.json', sources['PLAN.json'])
    pins = plan['pins']
    read('job.sh', pins['job'])
    seal = get('seal.json', pins['seal'])
    assert seal['freeze'] == pins['freeze']
    freeze = get('freeze.json', pins['freeze'])
    assert freeze['inputs'] == pins['inputs'] and freeze['groups'] == pins['groups']
    manifest = get('inputs.json', pins['inputs'])
    assert manifest['roster'] == pins['roster']
    roster = get('private.json', pins['roster'])
    assert len(roster) == 20 and roster.keys() == manifest['files'].keys() == seal['files'].keys()
    assert all(len(row) == 4 for row in roster.values())
    assert all(len({row[i] for row in roster.values()}) == 20 for i in (1,3))
    return plan, roster, manifest['files'], seal['files']


def frozen(k, allow, inputs, outputs):
    x = arrays(Path('in')/(k+'.npz'), inputs[k], allow['night'])
    d, t = get(Path('output')/(k+'.json'), outputs[k])['arms']['GAIN']
    st = x['starts']
    n = int(st[-1])+60
    assert np.array_equal(st, np.unique(np.r_[np.arange(0,n-59,60),n-60]))
    old, p0 = set(x['pts'].tolist()), set(x['p0'].tolist())
    assert len(old) == len(x['pts']) and p0 <= old and all(0 <= p < n for p in old)
    assert len(d) == len(t) == len(set(d)) == len({p//60 for p in t}) <= 4
    assert set(d) <= old-p0 and not old.intersection(t)
    assert all(2 <= p < n-2 and 2 <= p%60 <= 57 and
               all(p+2 < a or p-2 >= b for a,b in x['boxes']) for p in t)
    return n, st, old, p0, list(zip(d,t))


def windows(n, points):
    hit = np.zeros(n-60, dtype=bool)
    for p in points:
        hit[max(0,p-60):p+1] = True
    return hit


def validate(record, arms):
    n, _, old, p0, pairs = record
    covered = windows(n, old)
    assert set(arms) == {'OLD','GAIN','GUARD','CONV','RANDOM'}
    assert arms['OLD'] == [[]] and arms['GAIN'] == [list(range(len(pairs)))]
    assert all(len(v)==1 for a,v in arms.items() if a!='RANDOM') and arms['RANDOM']
    assert all(len(row) == len(arms['GUARD'][0]) for row in arms['RANDOM'])
    results = {}
    for arm, sets in arms.items():
        results[arm] = []
        for ids in sets:
            assert ids == sorted(set(ids)) and set(ids) <= set(range(len(pairs)))
            key = tuple(ids)
            if key not in results:
                anchor = old - {pairs[i][0] for i in ids}
                final = anchor | {pairs[i][1] for i in ids}
                assert p0 <= anchor and len(final) == len(old)
                assert not (covered & ~windows(n,anchor)).any()
                assert not (covered & ~windows(n,final)).any()
                results[key] = final
            results[arm].append(results[key])
    return {arm:results[arm] for arm in arms}
