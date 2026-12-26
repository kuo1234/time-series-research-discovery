from base import *
from collections import Counter,defaultdict
pin='a22f3b87584c8265c5894e153f48cf5d2fa2da28a9c0f0a771eecdc29a70da4c';s=get('batch_seal.json',pin);fr=get('batch_freeze.json',s['freeze']);assert fr['time']<=s['time']<=time.time() and file('batch_pred.py')==fr['code'] and file('BATCH.md')==fr['plan'];pred=get('batch_pred.json',s['data']);assert len(pred)==20 and all(len(z)==305 for z in pred.values());op=put('batch_open.json',dict(pin=pin,code=file(__file__),time=time.time()))
cfg=get('freeze.json','5c7f1ccd3ef5553a68efb1e3b270187451130fe2ad2da0f824ae5a3ab06826bd');m=get('manifest.json',cfg['manifest']);links=get('links.json',cfg['links']);r=P('../night03');idx=get(r/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');roster=get(r/'private.json',idx['roster']);truth=get('../vit_parallel4/out/REAL_opened.json','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11')['truth'];source={x['key']:x['source'] for x in csv.DictReader(io.StringIO(read('../vec870/private/list.csv','438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe').decode('utf-8-sig')))};prior=get('budget_report.json','de24191a392901dc1dcced4172e7d053f0e77d76dd4f116fe74f56d3207087c5');report={}
for panel in ['MIX10-C','SINGLE10-B']:
    src=defaultdict(Counter);vs=defaultdict(Counter);tot=defaultdict(Counter)
    for k,arms in pred.items():
        name,j,pair=links[k]
        if name!=panel:continue
        assert pair is None;u=roster[j][1];family=source[roster[j][3]];y=array(P('../vit_parallel4/private/REAL/labels')/(u+'.npz'),truth[u])['y'];n=len(y);boxes=array(P('in')/(k+'.npz'),m[k])['boxes'];a,b=np.flatnonzero(np.diff(np.r_[0,y.astype(int),0])).reshape(-1,2).T;S=set(np.flatnonzero(b-a<=60));I=set(np.flatnonzero(b-a==1));L=set(np.flatnonzero(b-a>60));miss={j for j,(l,h) in enumerate(zip(a,b)) if not any(u<h and v>l for u,v in boxes)}
        def score(P):
            assert len(P)<=4 and len(set(p//60 for p,c in P))==len(P) and all(2<=p<n-2 and (p-2)//60==(p+2)//60 and abs(c-p)<=2 and not any(u<p+3 and v>p-2 for u,v in boxes) for p,c in P)
            return {j for j in miss if any(a[j]<=c<b[j] for p,c in P)},int(sum(y[c]==0 for p,c in P))
        base,c0=score(arms['BASE']);net,_=score(arms['NEURAL0']);memo={}
        for method,points in arms.items():
            key=tuple(map(tuple,points))
            if key not in memo:memo[key]=score(points)
            h,c=memo[key];tot[method].update(sent=len(points),short=len(h&S),single=len(h&I),long=len(h&L),normal=c,normal5=sum(int((y[p-2:p+3]==0).sum()) for p,t in points),gain_s=len((h-base)&S),lost_s=len((base-h)&S),up=int(c>c0),lost_l=len((base-h)&L),zero=int(not points));src[method][family]+=len(h&S)-len(base&S);vs[method][family]+=len(net&S)-len(h&S)
    report[panel]=tot
p,q=report.values();total={name:p[name]+q[name] for name in p};results={}
for tag in ['NEURAL','FOUR','RAW']:
    vals=[total[tag+str(j)] for j in range(101)];assert all(v['sent']==40 for v in vals)
    keys='sent short single long normal normal5 gain_s lost_s up zero lost_l'.split();stats={}
    for k in keys:
        a=[v[k] for v in vals[1:]];stats[k]=dict(mean=sum(a)/len(a),min=min(a),max=max(a))
    results[tag]=dict(one_batch={k:vals[0][k] for k in keys},splits=stats,zero_loss=sum(not v['lost_s'] and not v['lost_l'] for v in vals[1:]),no_harm=sum(not v['lost_s'] and not v['lost_l'] and not v['up'] for v in vals[1:]))
print('REPORT',put('batch_report.json',dict(original=total['BASE'],results=results)))
