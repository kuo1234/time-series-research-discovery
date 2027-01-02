"""Independent read-only audit of NIGHT29 v1 anonymous tables. No archive code executed."""
import csv
from hashlib import sha256
from io import StringIO
import itertools
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog

PIN = '9757939ea557e64dbbaa694aec190db315817f86ad2141edae4e7c8393208273'
MAIN = dict(F29_DIRECT='W_RX', R29_FIELD='WIDE_RX', R29_EDGE='W_RX', R29_MICRO='S')
BASES = 'W_RX WIDE_RX RES_RX S U_ONLY J14'.split()
METRICS = ('vus','ap','std_f1','distinct')
SIZES = {'1':26763,'2-15':4302,'16-60':412,'61-240':2201,'241-960':739,'961+':137,
         '2-60':4714,'61+':3077,'near1':26763,'near2':26763,'dense':30010}
N = 33768217
K = 337340


def read(path):
    h = lambda b: sha256(b).hexdigest()
    assert h(path.read_bytes()) == PIN
    assert path.with_suffix('.zip.sha256').read_text().split() == [PIN, path.name]
    with ZipFile(path) as z:
        assert not z.testzip() and len(set(z.namelist())) == len(z.namelist()) == 29
        files = {Path(n).name: z.read(n) for n in z.namelist()}
    assert len(files) == 29
    assert {name:h(b) for name,b in files.items() if name!='SHA256SUMS'} == {
        name:d for d,name in (line.split() for line in files['SHA256SUMS'].decode().splitlines())}
    m = json.loads(files['manifest.json'])
    lock = json.loads(files['locks.json'])
    assert m['locks'] == h(files['locks.json']) and m['family'] == MAIN
    assert lock['plan_zip'] == '0dc12813fa566b317bc22217d3879bc82e218e36ce4e377516de78397afe5242'
    assert m['host_commit'] == '3efb7d30bac13bc28763bc9fce5f9b257308d337'
    t = {}
    for name, digest in m['tables'].items():
        content = files[name+'.csv']
        assert h(content)==digest
        rows = list(csv.DictReader(StringIO(content.decode())))
        assert len(rows)==m['sizes'][name]
        seen = set()
        for r in rows:
            key = tuple(r[k] for k in 'job panel arm scope cell protocol'.split())
            assert key not in seen and int(r['units'])+int(r['missing'])==int(r['expected'])
            seen.add(key)
        t[name]=rows
    assert len(t)==19 and sum(map(len,t.values()))==m['rows']==30069
    print('PASS SHA, CRC, 28 member hashes, 19 tables, 30069 rows, plan and host identity')
    return t


def eq(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-9,rel_tol=0), (a,b)


def key(rows, keys):
    z = {tuple(r[k] for k in keys.split()):r for r in rows}
    assert len(z)==len(rows)
    return z


def ints(r,keys):
    return [int(r[k]) for k in keys.split()]


def ranking(t):
    ranks={r['arm']:r for r in t['ranking'] if r['protocol']=='NATIVE' and r['panel']=='All870'}
    assert len(ranks)==49 and set(BASES)<=ranks.keys()
    groups=key(t['groups'],'arm group')
    d=key([r for r in t['density'] if r['scope']=='absolute'],'arm cell')
    means={}
    sizes=np.array([int(groups['W_RX',str(i)]['files']) for i in range(20)])
    assert sizes.sum()==870
    for arm,r in ranks.items():
        rows=[groups[arm,str(i)] for i in range(20)]
        assert np.array_equal(sizes,[int(z['files']) for z in rows])
        sums=np.array([[float(z[k.removeprefix('std_')+'_sum']) for z in rows] for k in METRICS])
        for k,total in zip(METRICS,sums.sum(axis=1)):
            eq(total/870,r[k])
        means[arm]=sums[0]
        for k,threshold in [('vus','250'),('distinct','all')]:
            row=d[arm,threshold]
            eq(row['vus'],r[k])
            eq(row['vus'],sum(float(row['band'+str(i)]) for i in range(5)))
    entry=[r for r in t['cache'] if r['scope']=='scores']
    assert len(entry)==59 and all(sum(ints(r,'history shared fresh'))==870 for r in entry)
    print('PASS 49 x 4 pooled means, density bands, score ledger history/shared/fresh, repeated')
    print([sum(int(r[k]) for r in entry) for k in ('history','shared','fresh')],sum(int(r['repeat']) for r in t['cache']))
    pairs=key([r for r in t['paired'] if r['panel']=='All870' and r['scope'] in
               ('primary','exploratory')],'arm base')
    p={}
    for (a,b),r in pairs.items():
        eq((means[a]-means[b]).sum()/870,r['delta'])
        eq(float(r['positive'])+float(r['negative']),float(r['delta'])*870)
        assert sum(ints(r,'wins9 ties9 losses9'))==870
        if r['scope']=='primary':
            assert b==MAIN[a]
            p[a]=(1+int(r['exceed']))/10001
            eq(r['p'],p[a])
    assert set(p)==set(MAIN)
    w=np.random.Generator(np.random.PCG64(16)).multinomial(20,[.05]*20,10000)
    h=0.
    for j,a in enumerate(sorted(p,key=p.get)):
        h=min(1.,max(h,(4-j)*p[a]))
        b=MAIN[a]
        eq(h,pairs[a,b]['holm4'])
        ci=np.quantile((w@(means[a]-means[b]))/(w@sizes),[.025,.975])
        print(f'{a} vs {b}: 20-pool paired CI [{ci[0]:+.9f},{ci[1]:+.9f}], Holm4 from 23-source counts {h:.9f}')
    print('a vs b | 20-pool wins | oracle mean (choose a or b by file) | gains/losses | delta net of jump')
    for a in ['F29_DIRECT','F_FREQ','G_TURN','G_E4','G_E8','G_E12','G_ENERGY','G_WIDE_ENERGY','R29_EDGE']:
        for b in (('W_RX','WIDE_RX') if a=='G_WIDE_ENERGY' else ('W_RX',)):
            r=pairs[a,b]
            jump=float(d[a,'250']['first_jump'])-float(d[b,'250']['first_jump'])
            plus,minus=float(r['positive']),float(r['negative'])
            print(a,b,int((means[a]-means[b]>1e-9).sum()),round((means[b].sum()+plus)/870,9),
                  round(plus,4),round(minus,4),round(float(r['delta'])-jump,9))


def positions(t):
    events=key([r for r in t['events'] if r['protocol']=='NATIVE'],'arm base scope band')
    for r in t['events']:
        n,o,k,g,l,h=ints(r,'total old kept gain lost hit')
        assert n==SIZES[r['band']] and o==k+l and k+g==h and h+l<=n
    budget=key(t['budget'],'arm base scope')
    print('PASS event ledgers',len(t['events']))
    for (a,b,s),r in budget.items():
        k,distinct,dup,normal=ints(r,'k distinct duplicate normal')
        assert k==distinct+dup+normal and (s!='floor' or k==K)
        for target,bands in [('2-60',['2-15','16-60']),('61+',['61-240','241-960','961+'])]:
            for field in ('old','hit','gain','lost','kept'):
                eq(events[a,b,s,target][field],sum(int(events[a,b,s,c][field]) for c in bands))
        assert distinct==sum(int(events[a,b,s,c]['hit']) for c in ('1','2-60','61+'))
        eq(r['dense_lost'],events[a,b,s,'dense']['lost'])
        eq(r['decline'],events[a,b,s,'61+']['decline'])
        assert sum(ints(r,'inner left right'))==int(r['long_points'])
        if (b,'W_RX',s) in budget:
            prev=budget[b,'W_RX',s]
            for field in ('normal','runs'):
                eq(int(r[field])-int(prev[field]),r[field+'_delta'])
            eq(int(r['long_points'])-int(prev['long_points']),int(r['increase'])-int(r['drop']))
    print('PASS budgets',len(budget))
    c=t['checks']
    disc={r['arm']:r for r in c if r['scope']=='discovery'}
    exclusive={r['arm']:int(r['result']) for r in c if r['scope']=='novel'}
    supply=key([r for r in t['supply'] if r['scope']=='discovery'],'arm cell')
    assert set(disc)==set(exclusive) and len(disc)==43
    print('arm | six-old misses by length | W_RX entrants true/total, displaced true, true% new vs out | dLong dNonlong')
    for a,z in disc.items():
        row=budget[a,'W_RX','floor']
        paid,norm,delta=ints(z,'entered normal_enter normal_delta')
        assert paid==int(row['entered']) and delta==int(row['normal_delta'])
        true=paid-norm
        old=true+delta
        change=int(row['increase'])-int(row['drop'])
        assert 0<=true<=paid and 0<=old<=paid
        for field in ('single','short','long'):
            eq(supply[a,'old'][field],sum(int(supply[a,'rank'+str(i)][field]) for i in range(1,5)))
        for band,field in zip(('1','2-60','61+'),('single','short','long')):
            eq(events[a,'W_RX','floor',band]['gain'],supply[a,'old'][field])
            eq(events[a,'W_RX','floor',band]['kept'],supply[a,'rank0'][field])
        for subset in ('strong','both','old','anchor'):
            sr=supply[a,subset]
            assert sum(ints(sr,'single short long'))==int(sr['hit'])
        eq(z['unique'],supply[a,'strong']['hit'])
        eq(z['gain'],supply[a,'old']['hit'])
        eq(int(z['lost'])+int(row['distinct'])-int(z['gain']),3165)
        if a.startswith(('F_','G_','R29','F29')) and paid:
            print(a,ints(supply[a,'strong'],'single short long'),true,paid,old,
                  f'{100*true/paid:.3f} {100*old/paid:.3f}',change,-delta-change)
    for r in c:
        if r['scope'] not in ('intersection_all','intersection_double','intersection_unseen'):
            continue
        i,x,y,n=ints(r,'result left_only right_only neither')
        assert i+x+y+n==int(r['available'])
        for a,count in ((r['arm'],i+x),(r['base'],i+y)):
            if r['scope']=='intersection_all':
                eq(count,budget[a,'W_RX','floor']['distinct'])
            else:
                eq(count,supply[a,'both' if r['scope']=='intersection_double' else 'strong']['hit'])
    for r in c:
        if r['scope']=='layer_cost':
            for side in ('a','b'):
                eq(int(r[side+'_only'])+int(r['tied']),r['common_'+side])
            eq(sum(ints(r,'single_gain short_gain long_gain')),r['gain'])
            eq(sum(ints(r,'single_lost short_lost long_lost')),r['lost'])
            eq(870*float(r['all_avg']),int(r['gain'])-int(r['lost']))
        if r['scope']=='joint_discovery':
            assert sum(exclusive.values())==int(r['exclusive'])
            assert sum(ints(r,'untouched result old_hit'))==34554
    null='G_SAME G_SHIFT G_WRONG G_WIDE_WRONG F_SHIFT F_SHUFFLE FIELD_SHIFT FIELD_SHUFFLE MICRO_RANDOM EDGE_COMMON_RANDOM EDGE_COMMON_SHIFT'.split()
    print('Exclusive to 11 negative/random controls',sum(exclusive[a] for a in null), 'of',sum(exclusive.values()))
    print('G negative controls alone',sum(exclusive[a] for a in null[:4]))
    print('W_RX missed. strong, no anchor, rank beyond 10%, all as [singleton,short,long]')
    for a in ['F29_DIRECT','F_FREQ','G_E4','G_E8','G_ENERGY','G_TURN','G_WIDE_ENERGY']:
        print(a,*[ints(supply[a,k],'single short long') for k in ('strong','both','rank4')])
    print('Overlap within old six misses. first only, shared, second only, union')
    for r in c:
        if r['scope']=='intersection_unseen' and {r['arm'],r['base']}<=set(
                'F29_DIRECT F_FREQ G_E4 G_E8 G_E12 G_ENERGY G_TURN'.split()):
            vals=ints(r,'left_only result right_only')
            print(r['arm'],r['base'],*vals,sum(vals))
    print('G_WIDE_ENERGY vs W_RX: scope, single/other short/long net, normal, runs, long decline')
    for (a,b,s),r in budget.items():
        if (a,b)==('G_WIDE_ENERGY','W_RX'):
            print(s,[int(events[a,b,s,f]['gain'])-int(events[a,b,s,f]['lost']) for f in ('1','2-60','61+')],ints(r,'normal_delta runs_delta decline'))
    return supply,exclusive

def bounds(t,supply,exclusive):
    """Conservative bounds only. Real-valued cells, no assumed independence, no inference of individual labels."""
    arms='G_E4 G_E8 G_E12 G_ENERGY F29_DIRECT F_FREQ F_SHUFFLE G_TURN'.split()
    p=len(arms)
    mask=np.arange(1,1<<p)
    bits=(mask[None,:]>>np.arange(p)[:,None])&1
    idx={a:i for i,a in enumerate(arms)}
    only={frozenset((r['arm'],r['base'])):int(r['result']) for r in t['checks']
          if r['scope']=='intersection_unseen'}
    # Each nonempty membership pattern may occur in three length strata.
    eqs=[]
    rhs=[]
    for k in ['single','short','long']:
        rhs.extend(int(supply[a,'strong'][k]) for a in arms)
    eqs.extend(np.kron(np.eye(3),bits))
    for a,b in itertools.combinations(arms,2):
        eqs.append(np.tile(bits[idx[a]]*bits[idx[b]],3))
        rhs.append(only[frozenset([a,b])])
    # At least the global exclusives for each of these eight arms must appear alone here.
    lower=[np.tile(mask==(1<<i),3) for i in range(p)]
    def interval(label,goal,band=None):
        c=np.tile(goal.astype(float),3)
        if band is not None:
            c*=np.repeat(np.arange(3)==band,len(mask))
        ans=[]
        for sign in (1,-1):
            result=linprog(sign*c,A_eq=np.array(eqs),b_eq=rhs,
                           A_ub=-np.array(lower,int),b_ub=[-exclusive[a] for a in arms],
                           bounds=(0,None),method='highs')
            assert result.success and np.max(abs(np.dot(eqs,result.x)-rhs))<1e-6
            ans.append(result.fun*sign)
        print(label,math.ceil(ans[0]-1e-6),math.floor(ans[1]+1e-6))
    print('Bounds conditional on 8-arm published margins, NOT a joint paid outcome or confidence interval')
    e4,e8,e12,avg,field,freq,shuffle,turn=bits.astype(bool)
    multi=e4|e8|e12
    interval('E4+E8 singletons',e4|e8,0)
    interval('E4+E8+E12',multi)
    interval('E4+E8+E12 singletons',multi,0)
    interval('E12 outside E4+E8',e12&~(e4|e8))
    interval('E4+E8+E12 outside ENERGY',multi&~avg)
    interval('ENERGY outside E4+E8+E12',avg&~multi)
    interval('FREQ outside E4+E8+E12+ENERGY',freq&~(multi|avg))
    interval('FREQ long outside E4+E8+E12+ENERGY',freq&~(multi|avg),2)
    interval('F29_DIRECT outside FREQ+SHUFFLE',field&~(freq|shuffle))
    interval('TURN outside E4+E8+E12+ENERGY',turn&~(multi|avg))


def probes(t):
    z=key([r for r in t['checks'] if r['scope']=='synthetic'],'arm cell')
    print('Synthetic: positive/negative singleton hits, dense touched, long touched, long points/available top slots')
    for a in ('G_E4','G_E8','G_E12','G_TURN','G_ENERGY','G_WRONG','F240','F240_FREQ','F240_SHUFFLE'):
        hits=[]
        for names in (['plus1','minus1'],['pair1','pair4','pair16'],
                      ['plus61','plus120','plus240','plus241','plus480','plus960','plus961']):
            rows=[z[a,k] for k in names]
            hits.append((sum(int(r['hit_events']) for r in rows),sum(int(r['events']) for r in rows)))
            for r in rows:
                assert sum(ints(r,'selected_target selected_other'))==int(r['units'])*153
                rev=z[a,r['cell']+'_counterlabel']
                eq(rev['center'],r['center'])
                assert int(rev['hit_events'])==0
        slots=sum(min(int(r['target_points']),153*int(r['units'])) for r in rows)
        print(a,hits,sum(int(r['selected_target']) for r in rows),slots)
    print('Layer | mean change across three backgrounds at probe (min,max), minus1 plus1 plus16 plus60 plus120 plus960')
    for a in ('G_E4','G_ENERGY','G_TURN','F240_FREQ'):
        values=[]
        for kind in ('minus1','plus1','plus16','plus60','plus120','plus960'):
            vals=[float(r['result']) for r in t['checks'] if r['scope']=='synthetic_background'
                  and r['arm']==a and r['kind']==kind]
            assert len(vals)==3
            eq(np.mean(vals),z[a,kind]['change'])
            values.append('%.3f..%.3f'%(min(vals),max(vals)))
        print(a,*values)
    for r in t['oracle']:
        x,y,z1,w=map(float,[r[k] for k in ('v00','v10','v01','v11')])
        eq(float(r['trim'])+float(r['fill']),w-x)
        eq(r['interaction'],w-y-z1+x)
        eq(float(r['trim'])-float(r['fill']),y-z1)
    for a in ['P_keep','PW_keep','PR_keep']:
        r={q['metric']:q for q in t['oracle'] if q['arm']==a and q['panel']=='All870'}
        print(a, '00 centered vs true-boundary 11: exact, other short, long, normal points, runs, duplicate')
        for k in ('v00','v11'):
            n=[sum(int(r['floor/hit_'+c][k]) for c in v) for v in
               [('1',),('2-15','16-60'),('61-240','241-960','961+')]]
            assert sum(n)+int(r['floor/normal'][k])+int(r['floor/duplicate'][k])==K
            print(k,n,[int(r['floor/'+c][k]) for c in ('normal','runs','duplicate')])
    for r in t['boundary']:
        a,b,c,d,e,f=ints(r,'offered accepted rejected truth matched missed')
        assert a==b+c and d==e+f and e<=b
        eq(float(r['iou'])*d,r['iou_sum'])
    print('Common anchors: band, count, centered IoU, directional IoU')
    for band in ('1','2-15','16-60','61-240','241-960','961+'):
        b=[r for r in t['boundary'] if r['band']==band and r['scope']=='anchor'
           and r['arm'] in ('common_edge','common_center')]
        first,second=sorted(b,key=lambda r:r['arm'])
        assert first['matched']==second['matched']
        print(band,first['matched'],*(round(float(v['conditional_iou']),6) for v in (first,second)))
    print('PASS oracle decomposition and boundary counts',len(t['oracle']),len(t['boundary']))


def alarms(t):
    from collections import defaultdict
    g=defaultdict(list)
    for r in t['alarm']:
        if not r['scope'].endswith('_group'):
            continue
        a,b=r['cell'].rsplit('/',1)
        assert b==r['group']
        g[r['scope'][:-6],r['arm'],a].append(r)
        for metric,fields in (('author','edges empty missed'),('one','tp11 fp11 fn11'),
                              ('point','tp_points normal fn_points')):
            p,q,s=ints(r,fields)
            eq(r[metric],2*p/(2*p+q+s) if p else 0.)
    for (s,a,c),rows in g.items():
        r,=[r for r in t['alarm'] if (r['scope'],r['arm'],r['cell'])==(s,a,c)]
        assert len(rows)==20
        for k in 'edges empty missed tp11 fp11 fn11 tp_points normal fn_points points boxes'.split():
            eq(sum(int(q[k]) for q in rows),r[k])
        assert int(r['points'])==int(r['normal'])+int(r['tp_points'])
        if s=='recut' and a=='G_WIDE_ENERGY' and 'boxes' not in c:
            print('G_WIDE_ENERGY',c,'20-group author',round(np.mean([float(q['author']) for q in rows]),7),
                  '23-source reported',round(float(r['author']),7))
    print('PASS pooled F1 and additive alarm reconciliation',len(g))
    for a in ['G_WIDE_ENERGY','RES_RX']:
        for r in t['alarm']:
            if r['scope']=='recut' and r['arm']==a and r['cell'].endswith(('/points','0.1')):
                base,=[z for z in t['alarm'] if z['scope']=='recut' and z['arm']=='M2' and z['cell']==r['cell']]
                print(a,r['cell'],'delta normal/empty, harm vs M2',
                      *[int(r[k])-int(base[k]) for k in ('normal','empty','harm')])
    for a in ['z15_image','z30_image','z60_image']:
        u,=[r for r in t['supply'] if r['scope']=='zoom' and r['arm']==a]
        ev={r['band']:r for r in t['events'] if r['scope']=='zoom' and r['base']=='z60_image' and r['arm']==a}
        for k,field in zip(('1','2-60','61+'),('exact','other_short','long')):
            eq(ev[k]['hit'],u[field])
        print(a,'exact near2, new/lost vs W60 by band',ints(u,'exact near2'),
              [ints(ev[k],'gain lost') for k in ('1','2-60','61+')])
    grid={w:sum(int(r['frames']) for r in t['field'] if r['scope']=='geometry' and
                int(r['width'])==w) for w in (60,240,960)}
    device=[r for r in t['cost'] if r['scope']=='device' and r['arm'] in ('probe','S1','S2b')]
    seconds=sum(float(r['seconds']) for r in device)
    assert sum(int(r['units']) for r in device)==2*grid[240]
    print('2 phases regular images per pass',grid,'W240 real device seconds incl probe, both orders',round(seconds,3))
    for w in (240,60,30,15):
        frames=grid.get(w,2*N/w)
        print('W',w,'images/pass (30,15 asymptotic)',round(frames),
              'ratio to W60',round(frames/grid[60],4),'illustrative hours both orders',round(seconds*frames/grid[240]/3600,3))
    print('W30 count range (phase0 floor n/30, phase1 15 later):',2*grid[60]+870,2*grid[60]+1740)
    print('3430 centers x two local views =',2*3430,'fraction of W60',round(6860/grid[60],6))


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit('Run python -IB audit.py night29_results_v1.zip with checks enabled')
    tables=read(Path(sys.argv[1]))
    ranking(tables)
    bounds(tables,*positions(tables))
    probes(tables)
    alarms(tables)
    print('PASS public checks only. No new detector, private event identity or native rerun.')
