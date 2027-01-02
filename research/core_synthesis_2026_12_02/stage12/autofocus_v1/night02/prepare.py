from base import *
import secrets
r=P('../night01')
t=get(r/'tasks.json','ad9c3679f614a85ec1f10696b69c14d18da92023b3d333d037d5dcb661341ffa');link=get(r/'link.json','9f48d9f296b7839a85a0a96fbafa45cc08a78f45311688ac3b9f11c09bc50031');options=get(r/'options.json','99f96762cf75732c83724c6afa8d1196765387bd68b1b91291fb5f86b90b13cc');idx=get(r/'inputs.json','92ec7de1b8d42c3b6bfc8f84d7d00a9926e475205d9edf0830b1be04eca3e24e')['files'];assert t.keys()==options.keys()==link.keys() and len(t)==20
mapping={};gpu={};blind={}
for k,v in link.items():
    new=secrets.token_hex(16);x=array(r/'in'/(v+'.npz'),idx[v]);n=len(x['d']);ask=set(t[k]['ask']);d,c,_=options[k]['GAIN']
    for p in d+c:ask.update(range(max(p-2,0),min(p+3,n)))
    mapping[new]=v;gpu[new]=dict(t[k],ask=sorted(ask));blind[new]=dict(ask=sorted(ask),options=options[k],n=n)
print('PREP',put('gpu.json',gpu),put('mapping.json',mapping),put('blind.json',blind),sum(len(x['ask']) for x in gpu.values()))
