from base import *
from collections import Counter,defaultdict
pin='3cd0af91486983af36f685ec2fd128b39ed3d781b662efb6ab8fc646b48bd4b5';s=get('att_seal.json',pin);fr=get('att_freeze.json',s['freeze']);assert fr['time']<=s['time']<=time.time() and file('attributes.py')==fr['code'] and file('ATTRIBUTION.md')==fr['plan'];pred=get('att_preds.json',s['data']);assert len(pred)==20 and all(len(z)==8 for z in pred.values());op=put('att_open.json',dict(pin=pin,code=file(__file__),time=time.time()))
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
        base,c0=score(arms['BASE']);net,_=score(arms['NEURAL']);assert len(arms['FIX_QUOTA'])==len(arms['NEURAL'])
        for method,points in arms.items():
            h,c=score(points);tot[method].update(sent=len(points),short=len(h&S),single=len(h&I),long=len(h&L),normal=c,normal5=sum(int((y[p-2:p+3]==0).sum()) for p,t in points),gain_s=len((h-base)&S),lost_s=len((base-h)&S),up=int(c>c0),lost_l=len((base-h)&L),zero=int(not points));src[method][family]+=len(h&S)-len(base&S);vs[method][family]+=len(net&S)-len(h&S)
    for key,t in tot.items():
        assert t['sent']==20;t['min_vs_base']=sum(src[key].values())-max(src[key].values());t['min_neural_over_arm']=sum(vs[key].values())-max(vs[key].values())
    assert all(tot['NEURAL'][k]==prior[panel]['arms']['ROBUST'][k] for k in ('sent','short','single','long','normal','normal5','gain_s','lost_s','up','lost_l'));report[panel]=tot
print('RESULT',put('attr_report.json',report))
