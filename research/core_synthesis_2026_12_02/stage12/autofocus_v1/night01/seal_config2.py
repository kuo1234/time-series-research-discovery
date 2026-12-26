from base import *
cfg=get('config2.json',sys.argv[1]);assert all(file(p)==h for p,h in cfg['code'].items());inputs=file('inputs.json');groups=file('groups.json');idx=get('inputs.json',inputs);mp=get('private.json',idx['roster']);g=get('groups.json',groups)['panels']
assert len(mp)==20 and all(len(l)==10 for l in g.values()) and set(sum(g.values(),[]))==mp.keys()==idx['files'].keys()
assert len(set(x[-1] for x in mp.values()))==20 and not set(x[-1] for x in mp.values()).intersection(x[-1] for x in get('../mix10/private.json','ee664ac5bfb10cf15b41b844b32cebe91eb323f5419ad4a4ff2febeca4e72f48').values())
print(put('freeze2.json',dict(config=cfg,inputs=inputs,groups=groups,time=time.time())))
