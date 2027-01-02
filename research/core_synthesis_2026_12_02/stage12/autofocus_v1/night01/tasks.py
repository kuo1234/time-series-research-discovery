from base import *
from collections import defaultdict
import secrets
seals={'OLD':'dd4992069df133c10b06b5156325b05dc45815c15bd86eb1f91c7d2201d6f375','OVER':'b81ef9552967fb4cd5c3105451615cdea9579b26e3f442f76479265bcdbaa260','REST':'8eb3825fefa890643e99405bdb3b8b65c6591be6311fba43d3a1570106ab1ad4'}
ref={k:(s,r) for s,h in seals.items() for k,r in get('../ink01/'+s+'.json',h)['records'].items()};fr=get('freeze.json','ef70f42aa7e7ca7ac78421426c1ef779aa36d7f080dacb982a72e82e4ad285c4');idx=get('inputs.json',fr['inputs']);mp=get('private.json',idx['roster']);out=get('seal.json','f417b51fc10ff6e417ccc57f212a2c20c69424abb42e6e154291b1ac3f0df72e');mapping={};tasks={};blind={}
for k,(_,_,_,v) in mp.items():
    x=array(P('in')/(k+'.npz'),idx['files'][k]);q=get(P('output')/(k+'.json'),out['files'][k])['arms'];st=x['starts'];n=len(x['d']);ok=np.ones(n,bool);ok[:2]=ok[-2:]=False
    for a,b in x['boxes']:ok[max(0,a-2):b+2]=False
    s,r=ref[v];assert len(st)==r['views'];options={};ask=set()
    for name in ('GAIN','ADD_AGREE'):
        drops,centers=q[name];opts=[[p for p in range(t-2,t+3) if ok[p] and (p-2)//60==(p+2)//60==t//60] for t in centers];options[name]=[drops,centers,opts]
        for points in opts:ask.update(points)
    key=secrets.token_hex(16);mapping[key]=k;tasks[key]=dict(stage=s,key=v,hash=r['input'],image=r['image'],ask=sorted(ask));blind[key]=options
assert len(tasks)==20
print('TASKS',put('tasks.json',tasks),put('link.json',mapping),put('options.json',blind),sum(len(t['ask']) for t in tasks.values()))
