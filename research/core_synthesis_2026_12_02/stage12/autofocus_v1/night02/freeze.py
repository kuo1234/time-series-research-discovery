from pathlib import Path as P
import json,hashlib
files='PLAN.md CTX.md DONOR.md SYNTH.md NOTE.md run.py stream.py surgery.py context.py method.py donor.py test_cert.py synth.py make_synth.py base.py prepare.py decide.py score_synth.py'.split()
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
config=dict(code={s:sha(s) for s in files},gpu='e3a468f5e4ee503ad3e427b3b3e2cdb7911f8120589bdb73605e2e47a6be5dde',mapping='745e8c258e435e26f9a61faa42b054da98c4837db1ee20a07531da358d15b897',blind='b73d4778ed604be40f942648941d0e30103c3be0a60ccf8a99d7e9a1ab6cd4a2',synthetic='567d96c5bbe7e18de941bfa523450a8030d3da97f594c8a29a8d7d317198ee4e',inputs='92ec7de1b8d42c3b6bfc8f84d7d00a9926e475205d9edf0830b1be04eca3e24e')
json.dump(config,open('freeze.json','x'),sort_keys=True);print(sha('freeze.json'))
