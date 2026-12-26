from base import *
from collections import Counter,defaultdict
from itertools import combinations
pin='4aa472388c6d4c3782108c52a93b7988f9c8e62cc061e7ae9b9685c54b828263';s=get('budget_seal.json',pin);fr=get('budget_freeze.json',s['freeze']);assert file('budget_pred.py')==fr['code'] and file('BUDGET.md')==fr['plan'] and fr['start']<=s['time']<=time.time();seal=get('seal.json',fr['parent']);cfg=get('freeze.json',seal['config']);m=get('manifest.json',cfg['manifest']);links=get('links.json',cfg['links']);pred=get('allocations.json',s['pred']);assert pred.keys()==links.keys()==m.keys() and len(m)==52
op=put('budget_open.json',dict(seal=pin,at=time.time(),code=file(__file__)));root=P('../vit_parallel4');truth={stage:get(root/'out'/(stage+'_opened.json'),h)['truth'] for stage,h in [('REAL','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11'),('NORMAL4','7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269')]};r=P('../night03');idx=get(r/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');roster=get(r/'private.json',idx['roster']);union=get('union_report.json','3c988012bfd31b3f17be464663419ccd2bc49dbf3b870b9633081107ce04f55a');agg={};private={}
for panel,ctrl in union.items():
    real=panel in ['MIX10-C','SINGLE10-B'];tot=defaultdict(Counter);cap=20 if real else 32;dp={k:{0:0} for k in ('fixed','free','cost','keep','single')}
    for k,(p,j,pair) in links.items():
        if p!=panel:continue
        stage='REAL' if real else 'NORMAL4';u=roster[j][1] if real else j;y=array(root/'private'/stage/'labels'/(u+'.npz'),truth[stage][u])['y'];boxes=array(P('in')/(k+'.npz'),m[k])['boxes'];a,b=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2).T;ids=np.where(y>0,((y>0)&np.r_[True,y[:-1]==0]).cumsum()-1,-1);skip=set().union(*(set(ids[lo:hi]) for lo,hi in boxes))|{-1};S=set(np.where(b-a<=60)[0]);I=set(np.where(b-a==1)[0]);L=set(np.where(b-a>60)[0]);z=get(P('pred')/(k+'.json'),seal['files'][k]);e,memory=[list(zip(*z[name+'/ALL/2'])) for name in ('EDGE','MEM')];pool=sorted(set(e+memory))
        def cost(P):
            t=[c for w,c in P];return set(ids[t])-skip,int((y[t]==0).sum())
        before,c0=cost(e);options=[]
        for count in range(5):
            for w in combinations(pool,count):
                if len(set(seed//60 for seed,c in w))!=count:continue
                h,cc=cost(w);options.append((count,len(h&S),len(h&I),cc<=c0,before<=h))
        for mode,state in dp.items():
            nxt={}
            for count,s0,i0,c,keep in options:
                if mode=='fixed' and count!=2 or mode in ('cost','keep') and not c or mode=='keep' and not keep:continue
                for q,v in state.items():
                    if count+q<=cap:nxt[count+q]=max(nxt.get(count+q,0),v+(i0 if mode=='single' else s0))
            dp[mode]=nxt
        private[k]={}
        for mode,picks in dict(pred[k],BASE=e).items():
            assert len(picks)==len({seed//60 for seed,c in picks})<=4 and set(map(tuple,picks))<=set(pool)
            h,c=cost(picks);row=Counter(sent=len(picks),short=len(h&S),single=len(h&I),long=len(h&L),normal=c,normal5=sum(int((y[w-2:w+3]==0).sum()) for w,_ in picks),empty=sum(not y[w-2:w+3].any() for w,_ in picks),up=int(c>c0),lost_s=len((before-h)&S),gain_s=len((h-before)&S),lost_i=len((before-h)&I),gain_i=len((h-before)&I),lost_l=len((before-h)&L),files_s=int(bool(h&S)));row['quota'+str(len(picks))]=1;tot[mode].update(row);private[k][mode]=row
    oracle={mode:state[cap] for mode,state in dp.items()};assert oracle['fixed']==ctrl['oracle']['two_s'] and len(tot)==27
    for mode,t in tot.items():
        assert t['sent']==cap and t['short']<=oracle['free'] and t['single']<=oracle['single'] and t['short']-tot['BASE']['short']==t['gain_s']-t['lost_s']
        for i in range(5):t['quota'+str(i)]+=0
    agg[panel]=dict(arms=tot,oracle=oracle,random_mean={key:sum(tot['R'+str(i)][key] for i in range(20))/20 for key in tot['BASE']})
summary=put('budget_report.json',agg);print('REPORT',summary);print('DONE',put('budget_receipt.json',dict(report=summary,rows=put('budget_rows.json',private),opened=op,at=time.time())))
