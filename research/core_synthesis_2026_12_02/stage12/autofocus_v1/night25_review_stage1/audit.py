"""Independent checks for the PR #128 staged submission. No case-level inputs.
Usage: python -IB audit.py DIRECTORY_WITH_THREE_RELEASE_DIRECTORIES
"""
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np

OLD = 's12-vit-night24-dd9d5ccb'
NEW = 's12-vit-night24-6331c0d9'
Y = 's12-vit-night25-image-y-df67a006'
HASH = {OLD:'d60cd20f5ff1e74bc443908d2fede9e54d243f42ea900e6b15d949fb2c2eef7a',
        NEW:'89b595503010cd56bdf4efc54dc6ff5092929feb6b77e923dbe37a9175d43e07',
        Y:'66942e55fa4b0cb9cf7b8565a8099d0061ee8504194f76909f7d2f25bf9ecfc1'}
ARMS = ('PATH_SET','STATE_SET','JOINT_SET')
ALL = 'All870'
# Independent frozen J14 replication, for sensitivity only. See quadrature.py.
J14 = dict(opt125=.620278519242301, opt250=.6679071268373097, opt500=.6979714314354485,
           opt1000=.7146660052772202, optAll=.7258418750237693)


def near(x, y):
    assert abs(float(x)-float(y)) < 1e-10, (x,y)


def archive(root,tag):
    folder=root/tag
    name='night25_image_y_v1' if tag==Y else 'night24_results_v1'
    f=folder/(name+'.zip')
    h=hashlib.sha256(f.read_bytes()).hexdigest()
    assert h==HASH[tag]==Path(str(f)+'.sha256').read_text().split()[0]
    with zipfile.ZipFile(f) as z:
        assert not z.testzip() and len(z.namelist())==len(set(z.namelist()))
        assert all(len(p.split('/'))==2 and p.startswith(name+'/') for p in z.namelist())
        b={p.split('/')[1]:z.read(p) for p in z.namelist()}
    manifest=b.pop('SHA256SUMS').decode().splitlines()
    assert len(manifest)==len(b) and {p.split()[1] for p in manifest}==set(b)
    for line in manifest:
        digest,key=line.split()
        assert hashlib.sha256(b[key]).hexdigest()==digest
    print(tag,h)
    return b


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def one(t,**keys):
    vals=[x for x in t if all(x[k]==v for k,v in keys.items())]
    assert len(vals)==1,keys
    return vals[0]


def check24(root):
    old,new=archive(root,OLD),archive(root,NEW)
    changes={p for p in old if p.endswith('.csv') and old[p]!=new[p]}
    assert changes=={'cost.csv','gpu.csv','jobs.csv'}
    t={k[:-4]:rows(v) for k,v in new.items() if k.endswith('.csv')}
    assert len(t)==24 and sum(map(len,t.values()))==100399
    print('N24 shared 21 CSV byte-identical, changed',sorted(changes))
    groups=defaultdict(dict)
    for r in t['clusters']:
        g=groups[r['panel'],r['arm']]
        assert r['scope'] not in g
        g[r['scope']]=r
    ranks={(r['panel'],r['arm']):r for r in t['ranking'] if r['status']=='OK'}
    assert len(ranks)==37*41 and ranks.keys()==groups.keys()
    w=np.random.Generator(np.random.PCG64(16)).multinomial(20,[.05]*20,10000)
    for (panel,arm),row in ranks.items():
        g=groups[panel,arm]
        assert g.keys()==groups[panel,'J14'].keys()
        n,s=[],[]
        for k,x in sorted(g.items()):
            j=groups[panel,'J14'][k]
            m=int(x['units'])
            assert m==int(j['units'])==sum(int(x[b]) for b in ('wins','losses','ties'))
            near(float(x['score_sum'])-float(j['score_sum']),x['diff_sum'])
            n.append(m)
            s.append(float(x['diff_sum']))
        assert sum(n)==int(row['units'])
        near(sum(float(x['score_sum']) for x in g.values())/sum(n),row['VUS_PR'])
        if panel!=ALL or arm=='J14':
            continue
        z=one(t['paired'],panel=ALL,arm=arm,base='J14',scope='VUS-PR')
        assert len(n)==20
        boot=(w*np.array(s)).sum(1)/(w@np.array(n))
        lo,hi=np.quantile(boot,[.025,.975])
        near(lo,z['block_lo'])
        near(hi,z['block_hi'])
        near(sum(s)/870,z['mean'])
        near((1+int(z['exceed']))/10001,z['p'])
    print('Checked 1517 VUS means and 40 public 20-block paired intervals')
    audit=[r for r in t['replay'] if r['scope']=='native_receipts']
    assert len(audit)==41 and all(int(r['units'])==42 for r in audit)
    print('Uncached checks reported',sum(int(r['units']) for r in audit),
          'max',max(float(r['absolute_error']) for r in audit))
    family=[one(t['paired'],panel=ALL,arm=a,base='J14',scope='VUS-PR') for a in ARMS]
    maxp=0
    for i,r in enumerate(sorted(family,key=lambda v:float(v['p']))):
        maxp=max(maxp,min(1.,(3-i)*float(r['p'])))
        near(maxp,r['holm3'])
    def area(arm):
        g=np.array([float(one(t['thresholds'],panel=ALL,arm=arm,scope='area/'+k)['area'])
                    for k in ('head','shoulder','tail')])
        near(g.sum(),ranks[ALL,arm]['VUS_PR'])
        return g
    for a in ARMS:
        d=area(a)-area('J14')
        z=one(t['paired'],panel=ALL,arm=a,base='J14',scope='VUS-PR')
        print(a,'delta/head/middle/tail/Holm3',*[round(float(x),9) for x in (d.sum(),*d,z['holm3'])])
        for typ,cat in [('points','normal'),('points','long'),('events','long'),('events','single')]:
            r=one(t[typ],panel=ALL,arm=a,scope='ALL/double_early/'+cat)
            near(int(r['gain'])-int(r['loss']),int(r['new'])-int(r['old']))
            print('  2%',typ,cat,'gained/lost/net',r['gain'],r['loss'],int(r['gain'])-int(r['loss']))
        for x in t['locks']:
            if x['panel']==ALL and x['arm']==a:
                assert int(x['violations'])==int(x['different'])==0
    return t,ranks


def check_y(root,t,ranks):
    data=json.loads(archive(root,Y)['results.json'])
    p=data['panel']
    keys=('mean','AP','standard_f1')
    for name,n in ((ALL,870),('Full822',822),('U350',350)):
        for a,r in p[name].items():
            assert r['units']==n
            for k in keys:
                near(r[k],r[k+'_sum']/n)
        for k,k24 in zip(keys,('VUS_PR','AP','Standard-F1')):
            near(p[name]['J14'][k],ranks[name,'J14'][k24])
    for name,left,right,n in [('New472','Full822','U350',472),('Tuning48',ALL,'Full822',48),
                              ('All except U350',ALL,'U350',520)]:
        def diff(a):
            return np.array([(p[left][a][k+'_sum']-p[right][a][k+'_sum'])/n for k in keys])
        if name!='All except U350':
            near(diff('J14')[0],ranks[name,'J14']['VUS_PR'])
        for a in ('J14','VERT','VERT_COUNT'):
            print(name,a,'VUS/AP/StdF1',np.round(diff(a),9),'delta',np.round(diff(a)-diff('J14'),9))
    allrows=p[ALL]
    for a,r in data['arms'].items():
        row=allrows[a]
        print(a,'All870',*[round(row[k],9) for k in keys],'margin',round(row['mean']-.7,9))
        for k,m in zip(keys,('VUS-PR','AP','Standard-F1')):
            stats=r['vs_J14'][m]
            near(row[k]-allrows['J14'][k],stats['mean'])
            near((int(stats['exceed'])+1)/10001,stats['p'])
            assert sum(stats['source_sign'])==23
        density=r['density']
        near(row['mean'],density['opt250'])
        gain=np.array([density[k]-v for k,v in J14.items()])
        print('  gains vs J14 at 125/250/500/1000/all',np.round(gain,9),
              'difference-in-differences',round(gain[1]-gain[-1],9))
        for k,v in r['top'].items():
            scope=dict(ceil='ceil_early',floor='floor_early',late_ceil='ceil_late',
                       late_floor='floor_late',half='half_early',double='double_early')[k]
            pt=one(t['points'],panel=ALL,arm='J14',scope='ALL/'+scope+'/normal')
            near(v['positive']+v['normal'],v['budget'])
            near(v['entered'],v['left'])
            net=v['normal']-int(pt['new'])
            if k not in ('half','double'):
                assert not v['entered'] and not net
            else:
                print(' ',k,'replacements, net normal',v['entered'],net)
        for k,v in r['alarms'].items():
            m=one(t['alarms'],panel=ALL,arm='M2',scope=k,base='absolute')
            near(m['author'],v['m2_author'])
            near(m['points'],v['m2_points'])
            near(v['author']-v['m2_author'],v['author_delta'])
            print(' ',k,'author/normal/empty/points delta',round(v['author_delta'],9),
                  *(v[j]-int(m[j]) for j in ('normal','empty','points')))
        print('  loss file counts',r['loss_files'])
    assert data['arms']['VERT']['alarms']==data['arms']['VERT_COUNT']['alarms']
    print('All 6 reported aggregate alarm rows identical. Not proof of identical masks.')
    # Rounded progress values, issuecomments 8198326394, 8210875308 and 8207701405.
    print('From comments, not sealed tables:')
    print('  REVIEW5 empty recall, true suppression, precision',284/1515,247/1988,284/(284+247))
    print('  CACHE5 empty recall, true suppression, precision',55/1515,9/1988,55/64)
    print('  LINK arithmetic fraction of VERT gain',
          (.700331054-allrows['J14']['mean'])/(allrows['VERT']['mean']-allrows['J14']['mean']))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    path=Path(sys.argv[1])
    check_y(path,*check24(path))
