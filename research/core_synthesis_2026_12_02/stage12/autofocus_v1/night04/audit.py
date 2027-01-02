from base import *
from collections import Counter
from exact import verify
pin='30b5f51387052ba259a2264766d3860a51f9a7d80b07a50771f0ccbefb3f9f9d';s=get('seal.json',pin);cfg=get('freeze.json',s['config']);m=get('manifest.json',cfg['manifest']);links=get('links.json',cfg['links']);u=get('receipt.json','1bb57a39ab0e8c7b100f4b32c0283a9d696913acd9953e962bd597da638ebc13');raw=get('rows.json',u['rows']);r=P('../night03');idx=get(r/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');mp=get(r/'private.json',idx['roster']);truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];prior=get(r/'prefix.json','1ab6899e23c11dba6c12a63268e1afe97cc0142b377c08ad926b89c853cbe9dd')
result={}
for panel in ('MIX10-C','SINGLE10-B'):
    total=Counter();compare={};pre=[Counter(),Counter()]
    for k,(name,j,_) in links.items():
        if name!=panel:continue
        x=array(r/'in'/(j+'.npz'),idx['files'][j]);p0=x['p0'].tolist();old=x['pts'].tolist();u=mp[j][1];y=array(P('../vit_parallel4/private/REAL/labels')/(u+'.npz'),truth[u])['y'];pred=get(P('pred')/(k+'.json'),s['files'][k]);total.update(files=1,old_K=len(old),p0=len(p0));assert set(p0)<=set(old) and all(any(a<=p<b for a,b in x['boxes']) for p in old)
        for arm,(w,t) in pred.items():
            ans=verify(y,old,p0,[],t,True);row=raw[k][arm];assert not ans['lost_s'] and not ans['lost_l'];total['checks']+=1
            assert ans['gain_s']>=row['short'] and ans['gain_i']>=row['single'] and ans['gain_l']>=row['long'];z=compare.setdefault(arm,Counter());z.update(K=ans['K'],vs_D_s=ans['gain_s'],vs_D_l=ans['gain_l'],vs_D_i=ans['gain_i'],outside_s=row['short'],outside_l=row['long'],outside_i=row['single'],normal=ans['normal'],added_normal=row['normal'])
            if arm in ('EDGE/ALL/1','EDGE/ALL/2'):
                pre[int(arm[-1])-1].update(short=ans['gain_s'],single=ans['gain_i'],long=ans['gain_l'],normal=row['normal'],normal5=row['normal5'],empty=row['empty'],windows=len(t))
    assert all(pre[j]==prior[panel]['prefix'][str(j+1)]['EDGE/EDGE'] for j in range(2));result[panel]=dict(totals=total,contrasts=compare)
print('AUDIT',put('audit.json',result))
