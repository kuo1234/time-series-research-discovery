from base import *
import secrets
r=P('../night03');c=get(r/'freeze.json','4595e020d5c65ff433bed7cb613b17a0293e444a6594c137d577d7e9eb4983aa');idx=get(r/'inputs.json',c['inputs']);panels=get(r/'groups.json',c['groups'])['panels'];g=get(r/'gpu.json',c['gpu']);outside=P('../outside01');vm=P('../vit_parallel4');f=vm/'private/NORMAL4'
z=get(f/'truth.json','9feb18c90e4ca3bc1d5dc27b4cd979d2ef4d455b1a16f92bbc6cdcab6f5d34f3');maps=get(vm/'out/NORMAL4_maps.json','d55076d40e0f844a6eb96af23d0b346fe1767643551408b2efeb77407471894d')['files'];mapping=get(outside/'mapping.json','276b1b501ff7a4b07f1c5f5e6d24ff3b1699ad3c7fc23e5081943747695043cb');o={v[1]:k for k,v in mapping.items() if v[0]=='NORMAL4'};seal=get(outside/'seal.json','5574c8d2b05190158a5de276bce4ab5ffe2bfb7ff11707b1765a199537d7b551')
blind=P('in');blind.mkdir();jobs={};links={};manifest={}
def save(panel,k,x,task,pair):
    code=secrets.token_hex(16);path=blind/(code+'.npz');np.savez(path,**{a:x[a] for a in ['d','fine','local','starts','dual','boxes']});path.chmod(0o400);manifest[code]=file(path);links[code]=[panel,k,pair];jobs[code]={**task,'boxes':x['boxes'].tolist()}
for name,keys in panels.items():
    for k in keys:save(name,k,array(r/'in'/(k+'.npz'),idx['files'][k]),{i:g[k][i] for i in ('stage','hash','image','key')},None)
for family in range(4):
    for base in range(4):
        j=(family+base)%4
        for width in (0,1):
            key,=[k for k,v in z.items() if v['family']==family and v['base']==base and v['variant']==f'N{j}_{width}'];row=maps[key];p=get(outside/'pred'/(o[key]+'.json'),seal['files'][o[key]]);x=array(f/'maps'/(key+'.npz'),row['sha']);assert row['T']==len(x['d'])
            save('CLEAN' if not width else 'PULSE',key,dict(d=x['d'],fine=x['w60'],local=x['layer4'],dual=x['dual'],starts=x['s60'],boxes=np.array(p['boxes'],int).reshape(-1,2)),dict(stage='NORMAL4',hash=row['cost']['input'],image=row['image'],key=key),[family,base])
assert len(jobs)==52
print('READY',put('gpu.json',jobs),put('links.json',links),put('manifest.json',manifest))
