from base import *
from collections import Counter
import alarms,events,pandas as pd
s=get('sealed.json','6b64609612cf823fd82152274fb950ea448765fd4a065c43aee8463be4ec7ab3');cfg=get('freeze.json',s['config']);m=get('manifest.json',cfg['manifest']);links=get('match.json',m['match']);v=P('../vit_parallel4')
r=get('receipt.json','d581ece1f6278d968703747c63ef4683da6f901599ae0cebf2741e748b42fbf4');prior=get('rows.json',r['rows']);assert all(file(k)==h for k,h in cfg['code'].items())
truth={t:get(v/'out'/(t+'_opened.json'),h)['truth'] for t,h in [('REAL','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11'),('NORMAL4','7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269')]}
def record(y,q,b):
    lo,hi=alarms._runs(y.astype(bool));old=alarms._hits(b,(lo,hi));new=alarms._hits(q,(lo,hi));ranges=alarms._runs(q)
    t=Counter(points=int(q.sum()),normal=int(q[y==0].sum()),empty=int((~alarms._hits(y.astype(bool),ranges)).sum()),alarms=len(ranges[0]),active=int(q.any()))
    for g,ok in [('long',hi-lo>60),('short',hi-lo<=60),('single',hi-lo==1)]:
        t['covered_'+g]=int((ok&new).sum());t['gain_'+g]=int((ok&new&~old).sum());t['lost_'+g]=int((ok&~new&old).sum())
    return t

def run(keys):
    total={k:Counter() for k in ('M2','C3','PTS','FP','A2','A4')};diff={'vus':[],'ap':[]}
    for k in keys:
        group,u=links[k];stage='NORMAL4' if group=='CLEAN' else 'REAL';y=array(v/'private'/stage/'labels'/(u+'.npz'),truth[stage][u])['y'].astype(int);x=array(P('blind')/(k+'.npz'),m['files'][k]);p=P('pred')/k;loc=get(p/'loc.json',s['files'][k]['loc']);c=array(p/'rank.npz',s['files'][k]['rank'])['C3'];b=alarms._mask(x['d']);h=alarms._mask(c)
        def ew(z):return pd.Series(z,dtype=float).ewm(span=max(1,len(z)//100),adjust=True).mean().to_numpy()
        bi=(ew(c)+ew(c[::-1])[::-1])/2;idx=np.argsort(-bi,kind='stable');pts=np.zeros(len(y),bool);pts[idx[:int(b.sum())]]=True
        fp=np.zeros_like(pts);fp[idx]=(y[idx]==0).cumsum()<=int(b[y==0].sum());assert fp[y==0].sum()==b[y==0].sum() and pts.sum()==b.sum()
        for mode,q in [('M2',b),('C3',h),('PTS',pts),('FP',fp)]:
            row=record(y,q,b)
            if mode in ('M2','C3'):assert all(val==prior[k]['rank'][mode][f] for f,val in row.items() if f!='points')
            total[mode].update(row)
        a=sum(loc['A2'],[]);d=sum(loc['A4'],[]);n=min(len(a),len(d));assert loc['A2'][0]==loc['A4'][0] and n>=len(loc['A4'][0]);
        for name,q in [('A2',a),('A4',d)]:total[name].update(events.score(y,x['boxes'],a[:n],q[:n]))
        if stage=='REAL':
            for f in diff:diff[f].append(prior[k]['rank']['C3'][f]-prior[k]['rank']['M2'][f])
    if diff['vus']:
        for f,z in diff.items():total[f]=dict(mean=float(np.mean(z)),median=float(np.median(z)),loo_min=(sum(z)-max(z))/(len(z)-1),loo_max=(sum(z)-min(z))/(len(z)-1))
    return total
out={g:run([k for k,(name,u) in links.items() if g==name or g=='REAL30' and name!='CLEAN']) for g in ('REAL30','CLEAN')};print(put('matched.json',out))
for k,x in out['REAL30'].items():print(k,{a:b for a,b in x.items() if k not in ('A2','A4') or a in ['sent','normal','all_short','all_long','all_lost_single','all_lost_long']})
