from pathlib import Path as P
import json,hashlib
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
assert json.loads(P('received/report.json').read_bytes())['bill']['max_error']==0
files='base.py compact.py motif.py method.py make_side.py SIDE.md side_predict.py side_run.py'.split()
code={f:sha(f) for f in files};assert code['compact.py']==json.loads(P('freeze.json').read_bytes())['code']['compact.py']
cfg=dict(code=code,links='a8a7d9f316ac70e9b9d514578dc38c8ab97988883bc561ce7cffdb8f1585ee0a',pool='fffcf5058cd13ce5079b9a1576aca57e18f583576f0bab4e9fe3b46ee564ae6e',gpu='d00fe2f3f92d2d8ef29df852b0642384a99cd5c48a37b076fe1b96a29bed9d7a',previous=sha('freeze.json'),arm='NET/EDGE',ref='AGREE/EDGE')
with open('side_freeze.json','x') as f:json.dump(cfg,f,sort_keys=True)
print(sha('side_freeze.json'))
