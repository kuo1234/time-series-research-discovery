import json,time,hashlib,pathlib
f=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
conf=dict(time=time.time(),gpu='44d51fdab6e10fc75c1251c3f1c38da41b7d3d5f9efe70de422aed3a5ab0ef07',parent='fc92e57a7ff2442e5d3d62dd8fbeb65d5d2bc412843add7c6a2b90de6df499ec',gpu_code={'run.py':f('run.py')},cpu_code={p:f(p) for p in ('base.py','geom.py','prepare.py','PLAN.md','decide.py','score.py')})
with open('freeze.json','x') as h:json.dump(conf,h,sort_keys=True)
print(f('freeze.json'))
