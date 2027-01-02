"""Independent audit for the specific NIGHT28 preview. No released code is imported.
Run python3 -IB audit.py /path/to/night28_preview_v1.zip   (NumPy 1.26.4).
The 20 anonymous blocks can reproduce sensitivity, not the 23-source inference.
"""
import csv
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

ZIP = '73d390dee44acd8813a37927233d4291b8d1b9c4f497168cdbe54c1e6da55361'
PLAN = 'f9144b060427de9386a061f6cb3585ec291081d92d4b183f95c3091aec94c036'
MAIN = ('R28_MAP','R28_LIFT','R28_LOCAL')
BINS = ('1','2-15','16-60','61-240','241-960','961+')
ALL, REF, LONG = 'All870','W_RX','All_longfile'
CODES = ('floor','ceil','late_floor','late_ceil','half','double')


def check(test, msg):
    if not test:
        raise ValueError(msg)


def same(a,b,tol=1e-9):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0)


def nums(r,fields):
    return np.array([float(r[k]) for k in fields.split()])


def key(r,fields):
    return tuple(r[k] for k in fields.split())


def select(d,t,**conditions):
    return [r for r in d[t] if all(r[k]==v for k,v in conditions.items())]


def one(d,t,**conditions):
    found = select(d,t,**conditions)
    check(len(found)==1,(t,conditions,len(found)))
    return found[0]


def read(path):
    check(sha256(path.read_bytes()).hexdigest()==ZIP,'not the pinned preview')
    with ZipFile(path) as z:
        check(len(set(z.namelist()))==len(z.namelist())==31 and not z.testzip(),'CRC')
        f = {k.split('/')[1]:z.read(k) for k in z.namelist()}
    check(f.pop('SHA256SUMS')==''.join(sha256(f[k]).hexdigest()+'  '+k+'\n'
                                       for k in sorted(f)).encode(),'inner hashes')
    m = json.loads(f['manifest.json'])
    check(m['preview'] and not m['final'] and m['exposed'] and not m['deployment'],'scope')
    check(m['locks']==sha256(f['locks.json']).hexdigest() and
          json.loads(f['locks.json'])['plan']==PLAN,'locks')
    d = {}
    for t,n in m['rows'].items():
        b = f[t+'.csv']
        rows = list(csv.DictReader(StringIO(b.decode())))
        check(sha256(b).hexdigest()==m['tables'][t] and n==len(rows),'table receipt')
        check(n==len({key(r,'job panel arm scope cell protocol') for r in rows}),t)
        for r in rows:
            check(int(r['units'])+int(r['missing'])==int(r['expected']),t)
        d[t] = [r for r in rows if r['status']=='OK']
    print('Pinned preview',ZIP,len(d),'CSVs',sum(m['rows'].values()),'rows incl. non-OK')
    print('Pending',*m['pending'])
    return d


def ranking(d):
    rows = {(r['panel'],r['arm']):r for r in d['ranking']}
    den = {(r['arm'],r['thresholds']):r for r in select(d,'density',scope='absolute')}
    pub = {(r['arm'],int(r['group'])):r for r in d['clusters']}
    members = np.array([int(pub[REF,i]['members']) for i in range(20)])
    same(members.sum(),870)
    sums = {}
    for (panel,a),r in rows.items():
        if panel!=ALL:
            continue
        g = [pub[a,i] for i in range(20)]
        same([int(x['members']) for x in g],members)
        data = np.stack([nums(x,'vus_sum ap_sum f1_sum') for x in g])
        same(data.sum(0)/870,nums(r,'vus ap std_f1'))
        sums[a] = data[:,0]
        for density in ('250','all'):
            x = den[a,density]
            same(nums(x,'band0 band1 band2 band3 band4').sum(),float(x['vus']))
        same(float(den[a,'250']['vus']),float(r['vus']))
        for cut in [(LONG,'Other735'),('All_long','All_mixed','All_short'),
                    ('All_960valid','All_960absent'),('U350','New472','Tuning48')]:
            if all((p,a) in rows for p in cut):
                same(sum(nums(rows[p,a],'vus ap std_f1')*int(rows[p,a]['units'])
                         for p in cut),data.sum(0))
    print('Rebuilt',len(sums),'x 3 means from 20 groups. Checked density sums & partitions.')
    w = np.random.Generator(np.random.PCG64(16)).multinomial(20,[.05]*20,10000)
    n = w@members
    ps, intervals = {}, {}
    for p in select(d,'paired',panel=ALL):
        a,b = p['arm'],p['base']
        if p['job']=='P28_Q':
            def score(k):
                if k.startswith('DIAG'):
                    return float(one(d,'ceilings',panel=ALL,arm=k)['vus'])
                return float(rows[ALL,k]['vus'])
            same(score(a)-score(b),float(p['delta']))
            continue
        v = sums[a]-sums[b]
        same(v.sum()/870,float(p['delta']))
        same(nums(p,'positive negative').sum(),v.sum())
        ci = np.quantile((w@v)/n,[.025,.975])
        same(ci,nums(p,'block_lo block_hi'))
        for j in (1,2):
            omission = min((v.sum()-v[list(c)].sum())/(870-members[list(c)].sum())
                           for c in combinations(range(20),j))
            same(omission,float(p['drop'+str(j)]))
        if a in MAIN and b==REF:
            ps[a]=(1+int(p['exceed']))/10001
            same(ps[a],float(p['p']))
            intervals[a]=ci
    holm = 0.
    for i,a in enumerate(sorted(ps,key=ps.get)):
        p = one(d,'paired',arm=a,base=REF,panel=ALL)
        holm=min(1.,max(holm,(3-i)*ps[a]))
        same(holm,float(p['holm3']))
        print(a,'20-block delta CI [%+.9f,%+.9f]'%tuple(intervals[a]),
              'Holm3 from 23-source counts %.9f'%holm)
    check(len(ps)==3,'family')
    calls = np.sum([nums(r,'historical shared new_calls fresh42') for r in d['cache']
                    if r['fresh42']=='42'],axis=0)
    same(calls[:3].sum()*42,calls[3]*870)
    print('Native history/shared/new/repeat:',*calls.astype(int))
    print('arm,protocol,vus,ap,std_f1,all_distinct')
    for a in sorted(sums):
        print(','.join([a,*key(rows[ALL,a],'protocol vus ap std_f1'),den[a,'all']['vus']]))
    def diff(a,b):
        return (sums[a].sum()-sums[b].sum())/870
    loss=diff('U_ONLY','R28_MAP')
    print('U_ONLY -> POINT %.9f -> MAP extra %.9f ; first fraction %.4f%%' %
          (diff('POINT','U_ONLY'),diff('R28_MAP','POINT'),100*diff('U_ONLY','POINT')/loss))
    print('LIFT vs POINT-only %.12f, share of W_RX-to-.71 gap %.4f%%'%
          (diff('R28_LIFT','LIFT_POINT'),100*diff('R28_LIFT',REF)/(.71-sums[REF].sum()/870)))
    for a in MAIN:
        for b in (LONG,'Other735'):
            r=one(d,'paired',panel=b,arm=a,base=REF)
            print(a,b,'delta %.9f contribution %.9f'%(float(r['delta']),float(r['net'])/870))


def mechanism(d):
    o=one(d,'objects')
    same(nums(o,'clean0 clean1 clean2 clean3').sum(),int(o['seeds']))
    same(nums(o,'accepted merged rejected').sum(),int(o['seeds']))
    same(nums(o,'accepted merged').sum(),int(o['multi']))
    print('Three clean => reliable %.4f%%; post-group normal anchors %.4f%%'%
          (100*int(o['reliable'])/int(o['clean3']),100*int(o['normal_anchor'])/int(o['accepted'])))
    span=[one(d,'span',scope=str(i),cell='all') for i in (60,240,960)]
    # All three leave-one-out residuals are multiples of the same curvature contrast.
    same([int(z['holdout']) for z in span],[int(o['clean3'])]*3)
    for name,ratio in [('bias',[1,-.8,4]),('mad_scaled',[1,.2,.25])]:
        v=np.array([float(z[name])/int(z['holdout']) for z in span])
        same(v,v[0]*np.array(ratio))
        print('Holdout',name,*(round(x,6) for x in v))
    print('bin: total, geometry, core, precise, supported, kept, paid_exact, MAP_hits, hit%')
    allrows=[]
    for b in BINS:
        f=one(d,'allocation',scope='funnel',cell=b)
        x=nums(f,'total geometry core precise supported kept paid_exact selected_any').astype(int)
        same(-np.diff(x[:7]),nums(f,'fail_0 fail_1 fail_2 fail_3 fail_4 fail_5'))
        same(x[-1],int(one(d,'events',base=REF,scope='floor',arm='R28_MAP',band=b)['hit']))
        for j,a in [(3,'proposal'),(7,'paid')]:
            same(x[j],int(one(d,'allocation',arm=a,scope='truth',cell=b)['touched']))
        allrows.append(x)
        print(b,*x,'%.4f%%'%(100*x[5]/x[0]))
    print('Long total',np.sum(allrows[3:],axis=0))
    truth=select(d,'allocation',scope='truth',arm='object')
    same(sum(int(r['touched']) for r in truth),34554-int(one(d,'allocation',scope='one_to_one',arm='main')['missed']))
    print('Long footprint full/partial/none',np.sum([nums(r,'full partial none')
          for r in truth if r['cell'] in BINS[3:]],0).astype(int))
    print('bin: n, true mean, raw mean, final mean, log2 error raw/finest/final, IoU raw/finest/final')
    for b in ('all',*BINS):
        raw,f,a = [one(d,'size_error',arm=t,panel=ALL,cell=b,scope='common')
                   for t in ('raw','finest','actual')]
        check(len({r['matched'] for r in (raw,f,a)})==1,'same cohort')
        print(b,raw['matched'],*(round(float(val),5) for val in
              [raw['actual_mean'],raw['length_mean'],a['length_mean'],
               *[r[k] for k in ('abs_mean','iou') for r in (raw,f,a)]]))
    tasks=select(d,'checks',scope='known_t',cell='0')
    print('Synthetic known center: all cases, fitted, reliable',
          np.sum([nums(t,'units fitted reliable') for t in tasks],axis=0).astype(int))
    for a in ('raw','finest'):
        cases=select(d,'size_error',panel='Synthetic',arm=a,cell='clean0')
        print('Synthetic width',a)
        for label,group in [('all',cases),('<=15',[z for z in cases if z['scope'] in
                         ('plus1','minus1','plus3','plus15')]),
                         ('>=61',[z for z in cases if int(z['scope'].replace('plus','').replace('minus',''))>=61])]:
            n=sum(int(r['matched']) for r in group)
            print(label,n,'weighted error %.6f'% (sum(int(r['matched'])*float(r['abs_mean']) for r in group)/n))
    maps=one(d,'checks',scope='truncation')
    print('MAP votes, unchanged by K, changed points',*key(maps,'requests uncapped k_changes'))
    for label in ('DIAG0','DIAG2','DIAG3','DIAG3shuffle','DIAG4','DIAG4L','DIAG5'):
        q=one(d,'ceilings',panel=ALL,arm=label)
        spans=one(d,'checks',panel=ALL,scope='widths',arm=label)
        same(float(q['vus'])*870,sum(float(one(d,'ceilings',panel=g,arm=label)['vus'])*n
                                   for g,n in [(LONG,135),('Other735',735)]))
        print(label,'%.9f'%float(q['vus']),'union/normal/positive',
              spans['points'],spans['normal'],int(spans['points'])-int(spans['normal']))
    v=[one(d,'checks',panel=ALL,scope='widths',arm=x) for x in ('DIAG4L','DIAG5')]
    same(*(nums(q,'points overlap').sum() for q in v))
    for g,n in [(LONG,135),('Other735',735)]:
        dif=float(one(d,'ceilings',panel=g,arm='DIAG5')['vus'])-float(one(d,'ceilings',panel=g,arm='DIAG4L')['vus'])
        print('5 - 4L',g,'delta %.9f contribution %.9f'%(dif,dif*n/870))


def protection(d):
    ev={key(r,'arm base scope band'):r for r in d['events']}
    for r in ev.values():
        total,old,lost,kept,gain,hit,miss=nums(r,'total old lost kept gain hit missed_both')
        same([old,hit,total],[kept+lost,kept+gain,hit+lost+miss])
        if r['band']!='61+':
            continue
        a,b,c=key(r,'arm base scope')
        ledger=[ev[a,b,c,t] for t in BINS]
        fields='total old kept gain lost hit'
        same(sum(nums(t,fields) for t in ledger[1:3]),nums(ev[a,b,c,'2-60'],fields))
        same(sum(nums(t,fields) for t in ledger[3:]),nums(r,fields))
        same(sum(int(t['hit']) for t in ledger),int(r['distinct']))
        same(nums(r,'distinct duplicate normal').sum(),int(r['k']))
        same(nums(r,'inner boundary').sum(),int(r['long_points']))
        ref=ev[b,b,c,'61+']
        for k,k1 in [('normal','normal_delta'),('normal_runs','runs_delta')]:
            same(int(r[k])-int(ref[k]),int(r[k1]))
        same(int(r['long_points'])-int(ref['long_points']),
             int(r['gained_points'])-int(r['drop_points']))
    print('Checked',len(ev),'event rows, 6 lists, 2 references.')
    print('arm budget | single + - | 2-60 + - | long + - decline long_points | dense + - | normal delta/runs delta')
    for a in (*MAIN,REF,'U_ONLY','DIAG5'):
        for c in CODES if a in MAIN else ['floor']:
            r=ev[a,REF,c,'61+']
            print(a,c,*[x for b in ('1','2-60','61+','dense') for x in key(ev[a,REF,c,b],
                  'gain lost' if b!='61+' else 'gain lost decline long_points')],*key(r,'normal_delta runs_delta'))
    u=ev['U_ONLY',REF,'floor','1']
    m=ev['R28_MAP',REF,'floor','1']
    # Outside the footprint MAP is exactly .5*u. MAP cannot add a non-footprint
    # point vs U_ONLY at the same k under the same deterministic tie breaker.
    footprint=int(one(d,'allocation',scope='truth',arm='object',cell='1')['touched'])
    print('MAP singles outside all footprints >=',int(m['hit'])-footprint)
    for s in ('1','2-60','61+','dense'):
        print('MAP_K vs MAP all equal hit counts',s,
              all(ev['MAP_K',REF,c,s]['hit']==ev['R28_MAP',REF,c,s]['hit'] for c in CODES))
    for a in ('R28_MAP',REF):
        print(a,'K held to union COUNT, not union identity',
              *key(one(d,'quota',arm=a,panel=ALL,scope='point',cell='union'),
                   'budget distinct normal hit_0 long_points'))
    for a in MAIN:
        s=ev[a,REF,'floor','61+']
        proof=select(d,'checks',scope='list_length',arm=a,cell='floor')
        for t in ('normal','normal_runs','k','long_points','decline','entered'):
            same(sum(int(r[t]) for r in proof),int(s[t]))
        for g in (LONG,'Other735'):
            t=one(d,'checks',arm=a,cell='floor',panel=g,scope='list_length')
            x=one(d,'checks',arm=REF,cell='floor',panel=g,scope='list_length')
            print(a,g,'long hits/edge/interior/normal delta',
                  *(nums(t,'hitlong left right inside normal')-nums(x,'hitlong left right inside normal')).astype(int))
    for r in d['exchange']:
        same(nums(r,'k entered lock_changes'),[int(r['final']),int(r['removed']),0])
        same(nums(r,'first_hit duplicate normal').sum(),int(r['k']))
    s=one(d,'checks',scope='supply_limit')
    print('D28 pool eligible/eligible true singles/donors/empty/upper',
          *key(s,'eligible eligible_singles supply empty_domain supply_upper'))
    same([int(r['mismatch']) for r in d['guard']],np.zeros(7))


def alarms(d):
    pooled={}
    for r in select(d,'alarm',base='pooled'):
        for out,inp in [('author','edges empty missed'),('point','tp_points normal fn_points'),
                        ('one','tp11 fp11 fn11')]:
            tp,fp,fn=nums(r,inp)
            same(float(r[out]),2*tp/(2*tp+fp+fn) if tp else 0.)
        pooled.setdefault((r['arm'],r['scope']),[]).append(r)
    for t in select(d,'alarm',base='M2'):
        r=pooled[t['arm'],t['scope']+'_group']
        check(len(r)==20,'alarm groups')
        for k in ['points','boxes','normal','empty','edges','missed','tp_points','fn_points']:
            same(sum(int(v[k]) for v in r),int(t[k]))
        ref=one(d,'alarm',base='M2',scope=t['scope'],arm='M2')
        for k in ['author','point','one']:
            same(float(t[k])-float(ref[k]),float(t[k+'_delta']))
        if t['scope'].endswith('points'):
            same(int(t['points']),int(ref['points']))
        if t['arm'] in MAIN and 'boxes_points' not in t['scope']:
            print(t['arm'],t['scope'],'author delta/normal delta/empty delta/harm files',
                  '%.7f'%float(t['author_delta']),int(t['normal'])-int(ref['normal']),
                  int(t['empty'])-int(ref['empty']),t['harm'])
    print('Checked',len(pooled),'alarm aggregates. Private source F1 cannot be rebuilt from pooled counts.')


if __name__=='__main__':
    d=read(Path(sys.argv[1]))
    ranking(d)
    mechanism(d)
    protection(d)
    alarms(d)
    print('PASS public aggregate checks only')
