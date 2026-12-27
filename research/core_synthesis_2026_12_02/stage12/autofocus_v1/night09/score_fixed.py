from base import *
from collections import Counter,defaultdict
import events,alarms,fastvus
from sklearn.metrics import average_precision_score
pin=sys.argv[1];s=get('sealed.json',pin);cfg=get('freeze.json',s['config']);assert all(file(f)==h for f,h in {**cfg['code'],**cfg['spec']}.items());m=get('manifest.json',cfg['manifest']);assert s['files'].keys()==m['files'].keys() and s['reverse']==46 and cfg['time']<=s['time']<=time.time()
assert file(fastvus.__file__)=='73898e1ccace3e8c12109b8f59ff87dff1d6fc35d2a69f89ff201dd0c39eee4d'
old='ce827928d210a3cab334928c8325a4b40cb13a667418bd7fda380e8ef7b8a8db';first=get('opened.json',old);assert first['seal']==pin and first['scorer']==file('score.py')
op=put('reopen.json',dict(seal=pin,first=old,at=time.time(),scorer=file(__file__)))
r8=P('../night08');s8=get(r8/'sealed.json','9d471997c1430fec525d27345f667869c5e83b284218a6de5bdfa1a1ebe01eb4');m8=get(r8/'manifest.json','ab52c2514c4468975a504d28fd26552774ee9311d165ecd5ec1b512f0fb5178c');m8links=get(r8/'mapping.json',m8['mapping']);oldplans=get(r8/'plans.json',s8['data']);seeded={tuple(m8links[t]):[i['pair'] for i in m8['records'][t][:2]]+q for tag in ('REAL30','CLEAN') for t,q in oldplans[tag][0][1]['L_RAW'].items()}
links=get('match.json',m['match']);ctrl=get('control.json',m['control']);v=P('../vit_parallel4');fast=get(v/'elastic/REAL_fast.json','0ffaab8b1606f9c83a6f84714425f05d1ebd33bd2962b5fe86035c88a3a3b5aa')
truth={t:get(v/'out'/(t+'_opened.json'),h)['truth'] for t,h in [('REAL','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11'),('NORMAL4','7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269')]}
results={};details={};errors=[]
for k,(panel,u) in links.items():
    stage='NORMAL4' if panel=='CLEAN' else 'REAL';lab=array(v/'private'/stage/'labels'/(u+'.npz'),truth[stage][u]);y=lab['y'].astype(int);w=int(lab['w']);assert np.isin(y,[0,1]).all() and w>0
    x=array(P('blind')/(k+'.npz'),m['files'][k]);boxes=x['boxes'];n=len(y);assert n==len(x['d']);p=P('pred')/k;loc=get(p/'loc.json',s['files'][k]['loc']);curves=array(p/'rank.npz',s['files'][k]['rank']);curves['M2']=x['d']
    assert set(loc)=={'A2','A3','A4','B1','B2','B3','B4'} and set(curves)=={'C1','C2','C3','M2'} and loc['A2'][0]==loc['A3'][0]==loc['A4'][0]
    alertmask=np.zeros(n,bool)
    for a,b in boxes:alertmask[a:b]=True
    D=ctrl[k]['D'];A1=ctrl[k]['A1'];pairs=seeded[panel,u];assert [c for p,c in pairs]==A1 and all(alertmask[c] for c in D) and all(abs(p-c)<=2 and 2<=p<n-2 and not alertmask[p-2:p+3].any() for p,c in pairs)
    assert (stage=='REAL')==bool(y.any())
    rows={};rank={};choices={};local={}
    def eventrow(name,ref,points,longs=()):
        z=events.score(y,boxes,ref,points);z.update(active=int(bool(points)),long_slots=len(longs),files=1,max_sent=len(points));rows[name]=z
    eventrow('A0',D,D);eventrow('A1',A1,A1)
    ref=rows['A1'];ref['centered_normal5']=ref['normal5'];ref['centered_empty']=ref['empty'];ref['recenter_touch']=sum(int(alertmask[c-2:c+3].any()) for c in A1);ref['normal5']=sum(int((y[p-2:p+3]==0).sum()) for p,c in pairs);ref['empty']=sum(int(not y[p-2:p+3].any()) for p,c in pairs)
    for name,(longs,shorts) in loc.items():
        pts=longs+shorts;assert all(2<=c<n-2 for c in pts) and all(30<=c<n-30 for c in longs)
        add=[c for c in pts if not alertmask[c-2:c+3].any()];cap=add[:len(A1)]
        eventrow('full_'+name,D,pts,longs);eventrow('add_'+name,A1,add,set(longs)&set(add));eventrow('cap_'+name,A1,cap,set(longs)&set(cap));eventrow('merged_'+name,D,D+add)
        assert not rows['merged_'+name]['all_lost_long'] and not rows['merged_'+name]['all_lost_short']
        if name in ('A3','A4'):
            eventrow('mask_'+name,sum(loc['A2'],[]),pts,longs)
        local[name]=dict(pts=pts,add=add)
    for name,z in curves.items():
        assert np.isfinite(z).all() and len(z)==n
        row=alarms.evaluate(y,x['d'],z);row['active']=int(row['alarms']>0);row['files']=1;row['valid']=int(y.any())
        if y.any():
            zz=(z-z.min())/np.ptp(z) if np.ptp(z)>0 else np.zeros_like(z)
            row['vus']=float(fastvus.vus_pr(zz,y,w));row['ap']=float(average_precision_score(y,zz));assert np.isfinite([row['vus'],row['ap']]).all()
            if name=='M2':errors.append(max(abs(float(u0)-v0) for u0,v0 in zip(fast[u]['M2'],[row['vus'],row['ap']],strict=True)))
        rank[name]=row
    results[k]=dict(events=rows,rank=rank,chars=dict(files=1,length=n,positives=int(y.sum()),base_disagree=int((alertmask!=alarms._mask(x['d'])).sum())))
    for name,row in rank.items():
        if y.any():
            for f in ('vus','ap'):
                delta=row[f]-rank['M2'][f];row[f+'_win']=int(delta>1e-12);row[f+'_loss']=int(delta< -1e-12)
    if len(results)%10==0:print('scored',len(results),flush=True)
assert len(errors)==30 and max(errors)<=1e-9
out={}
for panel in ('MIX10-C','SINGLE10-B','LONG10','REAL30','CLEAN'):
    keys=[k for k,(g,_) in links.items() if g==panel or panel=='REAL30' and g!='CLEAN'];assert len(keys)=={'CLEAN':16,'REAL30':30}.get(panel,10)
    report={}
    for typ in ['events','rank']:
        totals={}
        for name in results[keys[0]][typ]:
            t=Counter();rr=[results[k][typ][name] for k in keys]
            for q in rr:t.update(q)
            if typ=='events':t['max_sent']=max(q['max_sent'] for q in rr)
            elif t['valid']:
                for f in ('vus','ap'):t[f]/=t['valid']
            totals[name]=t
        report[typ]=totals
    chars=Counter()
    for k in keys:chars.update(results[k]['chars'])
    report['chars']=chars;out[panel]=report
r=out['REAL30'];a=r['events'];z=out['CLEAN'];t=a['mask_A4'];b=a['add_B2'];c=r['rank']['C3'];y=r['rank']['M2'];assert [a['A1'][k] for k in ('sent','short','long','normal')]==[72,27,3,42] and a['A1']['normal5']==290
decisions=dict(A4=t['all_short']>a['full_A2']['all_short'] and not (t['all_lost_long'] or t['all_lost_single']) and t['normal']<=a['full_A2']['normal'],B2=b['short']>a['A1']['short'] and not(b['lost_long'] or b['lost_single'] or b['all_lost_single'] or b['all_lost_long']) and all(b[k]<=a['A1'][k] for k in ('sent','normal','normal5')) and not z['events']['add_B2']['sent'],C3=c['vus']>y['vus'] and c['ap']>y['ap'] and not c['lost_long'] and c['normal']<=y['normal'] and z['rank']['C3']['normal']<=z['rank']['M2']['normal'])
h=put('summary.json',dict(panels=out,decisions=decisions,baseline_error=max(errors)));print('RESULT',h,decisions,max(errors));print(put('receipt.json',dict(opened=op,report=h,rows=put('rows.json',results),at=time.time())))
