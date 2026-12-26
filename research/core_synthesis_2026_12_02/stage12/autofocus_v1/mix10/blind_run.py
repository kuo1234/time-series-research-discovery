from base import *
from method import predict
pin=sys.argv[1];cfg=get('freeze.json',pin);assert all(file(p)==h for p,h in cfg['code'].items());manifest=get('inputs.json',cfg['inputs'])['files'];assert len(manifest)==10
out=P('output');out.mkdir();start=time.time();archive={}
for j,k in enumerate(sorted(manifest)):
    a=array(P('in')/(k+'.npz'),manifest[k]);assert set(a)=={'d','fine','local','dual','starts','p0','boxes','pts'}
    z=predict(**a,ordinal=j);assert set(z['Q'])==set(cfg['arms']);archive[k]=put(out/(k+'.json'),z)
assert len(archive)==10 and all(file(p)==h for p,h in cfg['code'].items());print('SEALED',put('sealed.json',dict(freeze=pin,start=start,time=time.time(),files=archive)))
