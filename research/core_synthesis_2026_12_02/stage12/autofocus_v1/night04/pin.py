from pathlib import Path as P
import hashlib,json
files='prep.py base.py gate.py run.py method.py memory.py decide.py PLAN.md GATE.md MEMORY.md'.split()
code={i:hashlib.sha256(P(i).read_bytes()).hexdigest() for i in files}
cfg=dict(code=code,manifest='db3a165f08b29d93f371778c65a64c2fa936fbcb445cccacfa1f1d93bbd058ee',gpu='55f81b30d0d0de019bf10a440616cd7cd13920f97f3286c185a3ce9677fadf17',links='aaac9b242fd85b276eda81312875d6ef5f818f1198d75a2a853bd629f4cc8107',proposal='MEM/ALL/2',veto='EDGE/BOTH/2',control='EDGE/ALL/2')
with open('freeze.json','x') as f:json.dump(cfg,f,sort_keys=True)
print(hashlib.sha256(P('freeze.json').read_bytes()).hexdigest())
