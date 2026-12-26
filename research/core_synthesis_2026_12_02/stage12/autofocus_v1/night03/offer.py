from base import *
import selective
assert file('selective.py')=='540b6ca18fe7afb1d33992124e4c3ad951056e08192f6115a0d05a3436b797d3' and file('donor.py')=='26b329f92749c98ff732bd00a338662c494b7241fb2117e4b680566be630eb34'
seals={'OLD':'dd4992069df133c10b06b5156325b05dc45815c15bd86eb1f91c7d2201d6f375','OVER':'b81ef9552967fb4cd5c3105451615cdea9579b26e3f442f76479265bcdbaa260','REST':'8eb3825fefa890643e99405bdb3b8b65c6591be6311fba43d3a1570106ab1ad4'}
ref={k:(s,r) for s,h in seals.items() for k,r in get('../ink01/'+s+'.json',h)['records'].items()};idx=get('inputs.json',sys.argv[1]);mp=get('private.json',idx['roster']);offers={};gpu={}
for j,k in enumerate(sorted(mp)):
    x=array(P('in')/(k+'.npz'),idx['files'][k]);n=len(x['d']);d,t=selective.run(x,j)['arms']['GAIN'];ask=sorted({u for p in d+t for u in range(max(0,p-2),min(p+3,n))})
    offers[k]=dict(drop=d,take=t,ask=ask);v=mp[k][-1];stage,r=ref[v];assert r['views']==len(x['starts'])
    gpu[k]=dict(stage=stage,key=v,hash=r['input'],image=r['image'],ask=ask)
assert len(offers)==20
print('OFFERS',put('offers.json',offers),put('gpu.json',gpu),sum(len(row['drop']) for row in offers.values()),sum(len(row['ask']) for row in offers.values()))
