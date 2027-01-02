"""Rekey sealed visual inputs only; preserve the 30 duplicate files for a blind replay."""
from pathlib import Path as P
import secrets
import sys
import numpy as np

sys.path.insert(0, str(P('../night09').resolve()))
from base import get, put, file, array

SOURCES = [
    ('night10u', 'd2399079b74faba7a6cd8cdcaa34f254d4a18ba70ae483281f41fbc31b0cb33a',
     '8ffaaf81fa1ce20beb90709d221adb24bc827d9ca132c62e434b6ade07f22813'),
    ('night10', '95285104f063e7c92fa1cbfc1da13fd2d121acb7084ec4b19506ecd52515f9ea',
     '2803ff2a7ea0a762a44f7c5d102e1f5817b50a965b1b09b200ca0d6623c20905')]


def main():
    P('blind').mkdir()
    links, files = {}, {}
    for folder, manifest, seal in SOURCES:
        p = P('..')/folder
        m = get(p/'manifest.json',manifest)['files']
        s = get(p/'sealed.json',seal)['files']
        assert s.keys() == m.keys()
        for k,h in m.items():
            x = array(p/'blind'/f'{k}.npz',h)
            c = array(p/'pred'/f'{k}.npz',s[k].get('sha',s[k].get('scores')))
            assert np.array_equal(c['R0'],x['d']) and np.array_equal(c['R1'],x['w2'])
            x.update(R6=c['R6'], R7=c['R7'])
            j = secrets.token_hex(16)
            path = P('blind')/f'{j}.npz'
            with path.open('xb') as fd:
                np.savez(fd,**x)
            path.chmod(0o400)
            links[j] = [folder,k]
            files[j] = file(path)
    assert len(files) == 396
    P('blind').chmod(0o500)
    print('STAGED',put('manifest.json',dict(files=files,links=put('links.json',links),script=file(__file__))))


if __name__ == '__main__':
    main()
