from base import *
from collections import Counter,defaultdict
from itertools import combinations
import accounting
pin='831c56a25f2d4bc10625339b36470f246472e4580a93b1fea6495057076e29eb';seal=get('union_seal.json',pin);fr=get('union_freeze.json',seal['freeze']);assert file('union_predict.py')==fr['code'] and fr['time']<=seal['time']<=time.time();pred={k:get(P('union')/(k+'.json'),h) for k,h in seal['files'].items()};root=P('../vit_parallel4');cfg=get('freeze.json',get('seal.json',fr['parent'])['config']);m=get('manifest.json',cfg['manifest']);links=get('links.json',cfg['links']);assert m.keys()==pred.keys() and len(m)==52 and all(len(v)==27 for v in pred.values())
op=put('union_opened.json',dict(seal=pin,code=file(__file__),time=time.time()));truth={stage:get(root/'out'/(stage+'_opened.json'),h)['truth'] for stage,h in [('REAL','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11'),('NORMAL4','7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269')]};r=P('../night03');idx=get(r/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');roster=get(r/'private.json',idx['roster']);prior=get('report.json','4e19d9a6757784d5554fda6cbf66604ad91431abe86f208e808ff7a646e0223b')['panels'];out={};records={}
for panel in prior:
    real=panel in ['MIX10-C','SINGLE10-B'];tot=defaultdict(Counter);oracle=Counter();compare=defaultdict(Counter)
    for k,(p,j,pair) in links.items():
        if p!=panel:continue
        stage='REAL' if real else 'NORMAL4';u=roster[j][1] if real else j;y=array(root/'private'/stage/'labels'/(u+'.npz'),truth[stage][u])['y'];boxes=array(P('in')/(k+'.npz'),m[k])['boxes'];a,b=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2).T;ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);missing={i for i,(lo,hi) in enumerate(zip(a,b)) if not any(l<hi and h>lo for l,h in boxes)};S=missing&set(np.flatnonzero(b-a<=60));I=missing&set(np.flatnonzero(b-a==1));L=missing-S
        result=pred[k];pool={pair for name in ['E_ONLY','M_ONLY'] for pair in zip(*result[name])};hits=lambda v:set(ids[v])&missing;e=hits(result['E_ONLY'][1]);h=hits(result['M_ONLY'][1]);both=e|h;oracle.update(union_s=len(both&S),union_i=len(both&I),common_s=len(e&h&S),common_i=len(e&h&I));options=[];rows={}
        for name,(w,t) in result.items():
            assert len(w)==2 and set(zip(w,t))<=pool;row=accounting.score(y,boxes,w,t);rows[name]=row;tot[name].update(row);new=hits(t);z=compare[name];z.update(gain_s=len((new-e)&S),lost_s=len((e-new)&S),gain_i=len((new-e)&I),lost_i=len((e-new)&I),lost_l=len((e-new)&L),norm_up=int(row['normal']>int(sum(y[q]==0 for q in result['E_ONLY'][1]))))
        for (w1,t1),(w2,t2) in combinations(sorted(pool),2):
            if w1//60==w2//60:continue
            val=hits([t1,t2]);valid=not((e-val)&L) and int(y[t1]==0)+int(y[t2]==0)<=rows['E_ONLY']['normal'];options.append((len(val&S),valid,not((e-val)&S),len(val&I)))
        oracle.update(two_s=max(q[0] for q in options),two_i=max(q[3] for q in options),cost_long_s=max(q[0] for q in options if q[1]),keep_e_s=max(q[0] for q in options if q[1] and q[2]));records[k]=rows
    for key,source in [('E_ONLY','EDGE'),('M_ONLY','MEM')]:assert tot[key]==prior[panel]['arms'][source+'/ALL/2']
    out[panel]=dict(arms=tot,vs_edge=compare,oracle=oracle,random_mean={k:sum(tot['R'+str(i)][k] for i in range(20))/20 for k in tot['E_ONLY']})
rep=put('union_report.json',out);print('REPORT',rep);print('DONE',put('union_receipt.json',dict(report=rep,opened=op,records=put('union_rows.json',records))))
