"""Trusted staging of existing, sealed visual evidence. No scoring inputs."""
import secrets
import sys
from pathlib import Path as P
import numpy as np

sys.path.insert(0, str(P('../night09').resolve()))
from base import get, put, array, file

n = P('../night09')
v = P('../vit_parallel4')
m = get(n/'manifest.json', '134eeeded6702dc009ad18c39674f57485eb03a380c12804437ff8c6153cb114')
links = get(n/'match.json', m['match'])
assert len(links) == 46 and set(links) == set(m['files'])
pins = {'REAL': '46b8cb1692bfb3ee303fdccb640c0ca85e42718ba8a524b9e414011476108334',
        'NORMAL4': '402bcbecb8573eee9a9b05784009f561dd038895fd88e22679505c17d57469e6'}
vp = {s: get(v/'out'/f'{s}_pred.json', h)['files'] for s, h in pins.items()}
P('blind').mkdir()
files, reverse = {}, {}
for k, (group, key) in links.items():
    stage = 'NORMAL4' if group == 'CLEAN' else 'REAL'
    q = v/'private'/stage/'pred'/key
    seal = get(q/'seal.json', vp[stage][key])
    x = array(n/'blind'/f'{k}.npz', m['files'][k])
    assert file(q/'scores.npz') == seal['files']['scores.npz']
    with np.load(q/'scores.npz', allow_pickle=False) as a:
        assert np.array_equal(x['d'], a['M2'])
        x['w2'] = a['W2_L4']
    token = secrets.token_hex(16)
    target = P('blind')/f'{token}.npz'
    with target.open('xb') as fd:
        np.savez(fd, **x)
    target.chmod(0o400)
    files[token] = file(target)
    reverse[token] = k
P('blind').chmod(0o500)
print(put('manifest.json', dict(files=files, reverse=put('reverse.json', reverse))))
