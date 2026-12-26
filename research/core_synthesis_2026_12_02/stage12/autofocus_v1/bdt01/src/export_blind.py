"""Trusted E6 exporter. No score inputs. Uses only original hash-bound local E6 pickle."""
from pathlib import Path as P
import csv,sys,os,hashlib,gzip,pickle,io,json,secrets,resource,time
import numpy as np
sys.path.insert(0,str(P(__file__).resolve().parent))
from geometry import geometry,KEYS
os.umask(0o077)
sha=lambda b:hashlib.sha256(b).hexdigest()
def check(p,h):
    b=p.read_bytes();assert sha(b)==h;return b

def checked(p,h):return json.loads(check(p,h))

def views(v,k,pred):
    d=v/'private/REAL/pred'/k;z=checked(d/'seal.json',pred['files'][k]);assert k==z['key']
    payload=check(d/'views.pkl.gz',z['files']['views.pkl.gz'])
    check(d/'scores.npz',z['files']['scores.npz'])
    obj=pickle.loads(gzip.decompress(payload))
    return z,obj['grids']['Bi','0.1'],obj['detail']['Bi','0.1','K']

def registry(v):
    pred=checked(v/'out/REAL_pred.json','a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519')
    assert pred['freeze']=='d474324e7164d4867f143dba5f064a328a1db6a120c01d58ca72429c00d81b6a';check(v/'out/freeze.json',pred['freeze'])
    for f in ['localize.py','maps3.py','gpu3.py']:check(v/'code'/f,pred['code'][f])
    rows=csv.DictReader(io.StringIO(check(v.parent/'vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))
    keys=[r['key'] for r in rows if r['scope']=='old'];assert len(keys)==len(set(keys))==350
    cats={}
    for s,h in [('OLD','59c25eb00067a3d84ed29a05e369c6dce6adb98547967f45b461c650ff9d4145'),('OVER','f32821b3f6bd25a930aa94a242c9776360ac04717c0a2242bfcd3617d58a882d'),('REST','22d68183e666162ff9f0d1e50482dd55c2bfbcbf91beeda86d022e7c5693b581')]:
        batch=checked(v/'out'/(s+'_maps.json'),h);assert batch['code']==pred['code']['maps3.py'];check(v/'out'/(s+'_input.json'),batch['input'])
        for k,rec in batch['files'].items():
            assert k not in cats;cats[k]=(v/'private'/s/'maps'/(k+'.npz'),rec['sha'])
    assert set(keys)==cats.keys()<=pred['files'].keys();return pred,cats

if __name__=='__main__':
    start=time.time();base=P.cwd();v=base.parent/'vit_parallel2';pred,cats=registry(v);out=base/sys.argv[1];out.mkdir();blind=out/'blind';blind.mkdir()
    names={};sign={};n=m=diff=size=0
    for k,(path,h) in cats.items():
        z,grid,arms=views(v,k,pred);assert z['cache']==h
        with np.load(io.BytesIO(check(path,h)),allow_pickle=False) as a:
            assert len(a.files)==len(set(a.files));g={f:a[f] for f in sorted(KEYS)}
        slots=geometry(grid,arms,g,z['T']);n+=len(slots);m+=len(grid);diff+=int(sum(slots[:,2]!=slots[:,3]))
        name=secrets.token_hex(16);assert name not in names;names[name]=k
        p=blind/(name+'.npz');np.savez(p,slots=slots,**g);p.chmod(0o400);sign[name]=sha(p.read_bytes());size+=p.stat().st_size
        if len(names)%100==0:print('exported',len(names))
    assert (m,n,diff)==(1902,5551,2581);blind.chmod(0o500)
    for name,obj in [('map',names),('inputs',sign)]:
        f=out/(name+'.json');f.write_text(json.dumps(obj,sort_keys=True));f.chmod(0o400)
    log=dict(start=start,end=time.time(),cpu=time.process_time(),rss=resource.getrusage(0).ru_maxrss,bytes=size,files=len(names),slots=n,boxes=m,diff=diff,inputs=sha((out/'inputs.json').read_bytes()),mapping=sha((out/'map.json').read_bytes()),io=open('/proc/self/io').read())
    (out/'inventory.json').write_text(json.dumps(log));print('VERIFIED',m,n,diff,sha((out/'inventory.json').read_bytes()))
