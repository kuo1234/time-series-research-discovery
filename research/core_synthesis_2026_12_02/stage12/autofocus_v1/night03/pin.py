from pathlib import Path as P
import json,hashlib
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
files='PLAN.md explore.md base.py choose.py prepare.py offer.py method.py selective.py compact.py stream.py context.py surgery.py donor.py quota.py cheap.py cost_model.py run.py extra.py decide.py'.split()
code={f:sha(f) for f in files};assert code['donor.py']=='26b329f92749c98ff732bd00a338662c494b7241fb2117e4b680566be630eb34' and code['stream.py']=='e241b929791054adde715fe4bd6f49836b6209123480837ba748b9afc9958883'
cfg=dict(code=code,inputs='839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b',gpu='3d2a89cae4f21cfce4d2ae5bce6801f6940f4f3b8ae094eb39dff1d710a1f54f',offers='b920ccd546447497ff83e74ae3f1ae29f586eca2d8e4e987daedc0e21818d3e3',groups='7318671547280cedae6035b02aea2ec1008438ac95104c8d0f5e379ebc35c118',primary='CONSENSUS',paired='MATCH_PIX')
with open('freeze.json','x') as f:json.dump(cfg,f,sort_keys=True)
print(sha('freeze.json'))
