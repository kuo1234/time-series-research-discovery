"""Run once in a private empty directory. Arguments: slot map, VP4 and VP3
input receipts, VP4 and VP3 anonymous maps, prior map, prior map SHA-256.
Only the anonymous request, never a source filename, goes to the worker.
"""
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys


def read(path, pin):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError('input digest')
    return json.loads(data)


def main(slot, receipt4, receipt3, map4, map3, prior, prior_sha):
    os.umask(0o077)
    slots = read(slot, '4d4c9b2a564d2fd3b0ec00d4f43d3aa6d3caf2fb4869dd5233194253cd9b0c24')
    r4 = read(receipt4, 'ba66788e2be5a9b40c0c43b60abf764065791d93771d58d8dc5cd114719bf87f')
    r3 = read(receipt3, '391f9371c8cfcfd38c5b2401d558d93451256ceaecc730328a6ccfacb915c2ed')
    vp4, vp3 = read(map4, r4['mapping']), read(map3, r3['mapping'])
    old = read(prior, prior_sha)
    universe = set(slots.values())
    used = [vp3[vp4[u]] for panel, u in old.values() if panel != 'CLEAN']
    if not (len(slots) == len(universe) == 350 and len(old) == 46
            and len(used) == len(set(used)) == 30 and set(used) <= universe
            and len(set(vp3.values())) == len(vp3) == len(set(vp4.values())) == len(vp4)
            and set(vp4.values()) == vp3.keys() and universe <= set(vp3.values())):
        raise ValueError('roster mismatch')
    target = universe.difference(used)
    path = Path('request.json')
    if not path.exists():
        tasks = {secrets.token_hex(16): key for key in target}
        if len(tasks) != 320:
            raise ValueError('code collision')
        with open('request.tmp', 'xb') as f:
            f.write(json.dumps(tasks, sort_keys=True).encode())
            f.flush()
            os.fsync(f.fileno())
        os.link('request.tmp', path)
        os.unlink('request.tmp')
        path.chmod(0o400)
    raw = path.read_bytes()
    tasks = json.loads(raw)
    if len(tasks) != 320 or set(tasks.values()) != target:
        raise ValueError('existing request mismatch')
    print('missing', len(tasks), 'request', hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    main(*sys.argv[1:])
