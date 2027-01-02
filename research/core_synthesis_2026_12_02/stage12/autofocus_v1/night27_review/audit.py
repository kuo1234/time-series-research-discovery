"""NIGHT27 independent aggregate review. No network, private files or released code.
Usage: python3 -IB audit.py /path/to/night27_results_v1.zip (NumPy 1.26.4).
"""
import csv
import io
import json
import sys
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

PIN = '3ebe027a87ce32fc2619fa4ecf3d58a47e73bbe7a7104d9687b79d25905d12a2'
VERIFY = '0e28990bc401153ee1f149ceb6ab85ebeda090d499d01173d23dac9aa6018b4b'
PLAN = '5f9951b1a7e7b026c77fd1e10e55ff16acffa5db59d9fa3760ffbe0400837054'
ALL, REF, LONG = 'All870', 'W_RX', 'All_longfile'
MAIN = ('A27', 'B27', 'R27')
BANDS = ('1','2-15','16-60','61-240','241-960','961+')
CODES = ('floor','ceil','late_floor','late_ceil','half','double')


def check(ok, what):
    if not ok:
        raise ValueError(what)


def same(a, b, eps=1e-9):
    np.testing.assert_allclose(a,b,atol=eps,rtol=0)


def index(rows, names):
    keys = names.split()
    obj = {tuple(r[k] for k in keys):r for r in rows}
    check(len(obj)==len(rows), names)
    return obj


def nums(row, names):
    return np.array([float(row[k]) for k in names.split()])


def read(path):
    check(sha256(path.read_bytes()).hexdigest()==PIN,'unknown release')
    with ZipFile(path) as z:
        check(not z.testzip() and len(set(z.namelist()))==len(z.namelist())==28,'CRC or members')
        raw = {k.split('/')[1]:z.read(k) for k in z.namelist()}
    check(sha256(raw['verify_public.py']).hexdigest()==VERIFY,'reviewed verifier digest')
    check(json.loads(raw['locks.json'])['plan']==PLAN,'plan')
    for line in raw['SHA256SUMS'].decode().splitlines():
        h,name = line.split()
        check(sha256(raw[name]).hexdigest()==h,name)
    d = {}
    m = json.loads(raw['manifest.json'])
    for t,n in m['rows'].items():
        blob = raw[t+'.csv']
        check(sha256(blob).hexdigest()==m['tables'][t],t)
        records = list(csv.DictReader(io.StringIO(blob.decode())))
        check(n==len(records),t)
        index(records,'job panel arm scope cell protocol')
        for r in records:
            check(int(r['units'])+int(r['missing'])==int(r['expected']),t)
        d[t] = [r for r in records if r['status']=='OK']
    check(len(d)==18 and sum(m['rows'].values())==16951,'release table coverage')
    print('ZIP', PIN, '18 CSVs / 16951 rows including suppressed and NA')
    return d


def ranking(d):
    ranks = index(d['ranking'],'panel arm')
    pairs = index(d['paired'],'panel arm base')
    den = index([r for r in d['density'] if r['scope']=='absolute'],'arm thresholds')
    cache = index(d['cache'],'arm')
    pub = index(d['clusters'],'arm group')
    w = np.random.Generator(np.random.PCG64(16)).multinomial(20,[.05]*20,10000)
    sizes = np.array([int(pub[REF,str(i)]['units']) for i in range(20)])
    check(sizes.sum()==870 and min(sizes)>=3,'groups')
    amounts = {}
    def ci(t):
        return np.quantile((w@t)/(w@sizes),[.025,.975])
    for (a,),c in cache.items():
        r = ranks[ALL,a]
        groups = [pub[a,str(i)] for i in range(20)]
        same([int(g['units']) for g in groups],sizes)
        v = np.stack([nums(g,'vus_sum ap_sum f1_sum') for g in groups])
        same(v.sum(0)/870,nums(r,'vus ap std_f1'))
        amounts[a] = v[:,0]
        same(ci(v[:,0]),nums(r,'block_lo block_hi'))
        for key in ['250','all']:
            m = den[a,key]
            same(nums(m,'band0 band1 band2 band3 band4').sum(),float(m['vus']))
        same(float(den[a,'250']['vus']),float(r['vus']))
        if c['protocol']=='NATIVE':
            same(nums(c,'historical new_calls shared').sum(),870)
            for cut in [(LONG,'Other735'),('All_long','All_short','All_mixed'),
                        ('All_960valid','All_960absent'),('U350','New472','Tuning48')]:
                same(sum(nums(ranks[t,a],'vus ap std_f1')*int(ranks[t,a]['units'])
                         for t in cut),v.sum(0))
    nat = [r for r in d['cache'] if r['protocol']=='NATIVE']
    items = np.sum([nums(c,'historical new_calls shared fresh42') for c in nat],0)
    same(items,[29543,1282,495,1176])
    calls = sum(int(c['units']) for c in d['cost'] if c['scope']=='native')
    same(calls,1282+1176+27)
    host = next(r for r in d['checks'] if r['test']=='PCG64_16')
    same(nums(host,'history shared fresh repeat').sum()-int(host['repeat']),28*870+1376)
    same(calls,int(host['fresh'])+int(host['repeat']))
    print('60 means x 3; 36 native, 24 FAST_ONLY; native calls incl. subsets and fresh42',calls)
    for a,v in amounts.items():
        if a==REF:
            continue
        t = v-amounts[REF]
        p = pairs[ALL,a,REF]
        same(t.sum()/870,float(p['delta']))
        same(ci(t),nums(p,'block_lo block_hi'))
        same(float(p['block_equal']),(t/sizes).mean())
        for k in [1,2]:
            vals = [(t.sum()-t[list(i)].sum())/(870-sizes[list(i)].sum())
                    for i in permutations(range(20),k)]
            same(min(vals),float(p['block_drop'+str(k)]))
    ps = {}
    for a in MAIN:
        r = pairs[ALL,a,REF]
        ps[a] = (1+int(r['exceed']))/10001
        same(ps[a],float(r['p']))
    running = 0.
    for j,a in enumerate(sorted(ps,key=ps.get)):
        running = min(1.,max(running,(3-j)*ps[a]))
        same(running,float(pairs[ALL,a,REF]['holm3']))
    for a in MAIN:
        p = pairs[ALL,a,REF]
        diff = amounts[a]-amounts[REF]
        bands = 'band0 band1 band2 band3 band4'
        delta = nums(den[a,'250'],bands)-nums(den[REF,'250'],bands)
        same(delta.sum(),float(p['delta']))
        print('%s vus %.9f delta %+.9f public20 95%% [%.9f,%.9f] Holm3 %.6f' %
              (a,float(ranks[ALL,a]['vus']),diff.sum()/870,*ci(diff),float(p['holm3'])))
        print('  native bands', ' '.join('%+.9f'%v for v in delta),
              'all-distinct delta %+.9f'%float(p['distinct_delta']))
    nom = [r for r in d['checks'] if r['test']=='matched_actions' and r['panel']==ALL]
    suspect = 0
    for row in nom:
        for k in 'AB':
            a = k+'27_'+row['arm']+'_equal_joint'
            p = pairs[ALL,a,REF]
            suspect += int(int(p['wins'])+int(p['losses'])>int(row[k+'_files']))
    print('FAST_ONLY vs NATIVE cross-engine W+L > comparable files:',suspect,'of 12')
    return ranks


def routing(d,rank):
    rows = index([r for r in d['route'] if r['scope']=='choice'],'panel choice')
    agg = [rows[ALL,k] for k in ['RES','S','RX']]
    s = sum(float(r['positive']) for r in agg)
    baseline = float(rank[ALL,REF]['vus'])
    cost = (.71-baseline)*870
    predicted = float(rank[ALL,'R27']['vus'])
    same(sum(float(r['delta_sum']) for r in agg),(predicted-baseline)*870,.015001)
    print('R27 baseline gap in score-sum %.9f; positive %.2f (+/- .015 rounding)'%(cost,s))
    print('  perfect accept/revert %.9f ; conservative upper %.9f' %
          (baseline+s/870,baseline+(s+.015)/870))
    check(s+.015<cost,'ceiling')
    print('  revert RX only approx %.9f'%(predicted-float(rows[ALL,'RX']['delta_sum'])/870))
    print("  mixed in RX",rows["All_mixed","RX"]["files"],"/",rows[ALL,"RX"]["files"],"true mixed",rank["All_mixed",REF]["units"])
    # Permute assignment counts within the full supported group, without using outcomes.
    # Population expectation only; does not preserve the one individual without a visible peak.
    t = 'All_960valid'
    total = sum(int(rows[t,a]['files'])*nums(rank[t,a],'vus ap std_f1')
                for a in [REF,'RES','RX','S']) + 297*nums(rank['All_960absent',REF],'vus ap std_f1')
    print('  count-preserving 573/297 null mean VUS/AP/F1',*(f'{v:.9f}' for v in total/870))
    print('  observed minus this null %.9f'%(predicted-total[0]/870))
    # Forbid non-visible files from moving. There is 1 such file among 573.
    # Each arm-minus-baseline for that file is in [-1,1]. Use only the range.
    visible = sum(int(rows[t,a]['visible']) for a in [REF,'RES','S','RX'])
    check(visible==572,'visible support')
    shifted_lo = baseline + sum(int(r['files'])*(573*(float(rank[t,r['choice']]['vus'])
                                 -float(rank[t,REF]['vus']))-1) for r in agg)/572/870
    print('  visible-only random assignment: conservative mean lower bound %.9f'%shifted_lo)
    check(shifted_lo>predicted,'restricted null')
    for label in ['All_long','All_short','All_mixed']:
        print('  RX',label,'files',rows[label,'RX']['files'],'score delta sum',rows[label,'RX']['delta_sum'])
    for labels in [('RES','S','RX'),('RES','S','S'),('WIDE_RX','S','S')]:
        q = sum(int(rank[p,a]['units'])*nums(rank[p,a],'vus ap std_f1')
                for p,a in zip(['All_long','All_short','All_mixed'],labels))/870
        print('  label diagnostic',*labels,*(f'{x:.9f}' for x in q))


def retrieval(d):
    game = index([r for r in d['cause_by_axis'] if r['panel'] in [ALL,LONG,'Other735']],
                 'panel band factor')
    fields = 'vus ap std_f1'
    for b in BANDS:
        for p in (ALL,LONG,'Other735'):
            v = np.stack([nums(game[p,b,'mask'+str(i)],fields) for i in range(16)])
            ph = np.zeros((4,3))
            for order in permutations(range(4)):
                state = 0
                for k in order:
                    nxt = state | (1<<k)
                    ph[k] += (v[nxt]-v[state])/24
                    state = nxt
            same(ph.sum(0),v[15]-v[0])
            for i,k in enumerate('ABCD'):
                same(ph[i],nums(game[p,b,k],'phi phi_ap phi_f1'))
            if p==LONG:
                print('P27',b,'A %.7f B %.7f'%(ph[0,0],ph[1,0]))
        for i in range(16):
            row = lambda p: nums(game[p,b,'mask'+str(i)],fields)
            same(row(ALL)*870,row(LONG)*135+row('Other735')*735)
    counts = index([r for r in d['checks'] if r['test']=='file_event_point'],'panel cell')
    stages = 'events visible_events picked_events proposed_events paid_events'
    for panel in [ALL,LONG,'Other735']:
        main = counts[panel,'all_missed']
        bars = [r for r in d['rank_bins'] if r['panel']==panel and int(r['rank_bin'])]
        same([sum(int(r[t]) for r in bars) for t in ['events','recovered']],
             nums(main,'events paid_events'))
        support = [r for r in d['segment_support'] if r['arm']=='joint' and r['panel']==panel]
        picks = [int(r['picked']) for r in sorted(support,key=lambda e:int(e['cell']))]
        probe = [sum(int(r[k]) for r in support) for k in ['nearest_missed','full_checked']]
        print('A27',panel,'events',*nums(main,stages).astype(int),
              'picks 120/480/960',*picks,'misses/probes',*probe)
        if panel==LONG:
            same(sum(picks),135*4)
            for b in ['61-240','241-960']:
                bins = sorted([r for r in bars if r['band']==b],key=lambda r:int(r['rank_bin']))
                print('  rank bands',b,*[int(r['events']) for r in bins],
                      'recoveries',*[int(r['recovered']) for r in bins])
    alloc = next(r for r in d['checks'] if r['panel']==ALL and r['test']=='allocation')
    same(sum(nums(alloc,'earlier later')),int(alloc['changed']))
    print('B27 lower/earlier %.3f'%(int(alloc['later'])/int(alloc['earlier'])))
    for r in d['rank_bins']:
        if r['panel'] in [ALL,LONG] and r['rank_bin']=='0' and float(r['interior_n']):
            print('  B27',r['panel'],r['band'],'advanced/lowered',r['advanced'],r['lowered'],
                  'interior point mean shift %.4f'%(float(r['interior_sum'])/float(r['interior_n'])))
    for scope in ['within','all_nine','same_centers']:
        lines = [r for r in d['zoom_funnel'] if r['panel']==ALL and r['scope']==scope]
        for r in lines:
            same(sum(nums(r,'locked no_donor exhausted trimmed paid')),int(r['target']))
        if scope!='within':
            check(len({r['swaps'] for r in lines})==1 and len(lines)==9,scope)
        print('P27_Z',scope,*(f"{r['arm']}={r['paid']}/{r['lost']}" for r in lines
                             if r['arm'] in ['W15','W30','W60']))


def ledger(d):
    ev = index(d['events'],'arm base scope band')
    for r in d['events']:
        n,k,g,l,t,o = nums(r,'total kept gain lost hit old')
        check(o==k+l and t==k+g and n>=t+l,'event')
        if r['band']!='61+':
            continue
        a,b,c = r['arm'],r['base'],r['scope']
        u = ev[b,b,c,'61+']
        same(sum(nums(r,'normal positive')),sum(nums(u,'normal positive')))
        same(int(r['points'])-int(u['points']),int(r['gain_points'])-int(r['drop_points']))
        if a=='B27' and b==REF and c in CODES[:4]:
            same(nums(r,'entered decline'),[0,0])
            same(nums(r,'normal points inner'),nums(u,'normal points inner'))
    for arm in MAIN:
        e = ev[arm,REF,'floor','61+']
        receipt = [ev[arm,REF,'floor',b] for b in ('1','2-60','61+','dense')]
        print(arm,'floor gains/losses 1,2-60,61+,dense',
              *(r['gain']+'/'+r['lost'] for r in receipt),'long declines',e['decline'])
    alarms = index(d['alarm'],'arm scope cell')
    for (a,s,k),v in alarms.items():
        if k!='M2':
            continue
        ref = alarms['M2',s,k]
        group = [alarms[a,s+'_group',str(j)] for j in range(20)]
        fields = 'edges empty missed boxes normal points tp11 fp11 fn11 tp_points fn_points'
        same(sum(nums(g,fields) for g in group),nums(v,fields))
        for g in group:
            for metric,counts in [('author','edges empty missed'),('point','tp_points normal fn_points'),
                                  ('one','tp11 fp11 fn11')]:
                x,y,z = nums(g,counts)
                if 2*x+y+z:
                    same(2*x/(2*x+y+z),float(g[metric]))
        if s.endswith('points'):
            same(int(v['points']),int(ref['points']))
        if a in MAIN and 'boxes_points' not in s:
            check(v['pass_cell']=='0','alarm pass')
            print('alarm',a,s,'author delta %.7f'%float(v['author_delta']),
                  'FP/empty deltas',int(v['normal'])-int(ref['normal']),int(v['empty'])-int(ref['empty']))
    swaps = index(d['swap'],'job panel scope arm')
    for (j,p,c,arm),r in swaps.items():
        k,paid,x,y,lock = nums(r,'k paid entered removed lock_changes')
        check(k==paid==sum(nums(r,'normal distinct duplicate')) and x==y and lock==0,arm)
        same(sum(int(v or 0) for h,v in r.items() if h.startswith('stage_')),int(r['offers']))
        if p!=ALL:
            continue
        cols = 'entered gain1 lost1 normal_delta runs_delta dense_lost decline'
        same(nums(r,cols),sum(nums(swaps[j,q,c,arm],cols) for q in ('gap157','other713')))
        safe = (int(r['gain1'])>int(r['lost1']) and not sum(nums(r,'lost decline dense_lost'))
                and int(r['normal_delta'])<0 and int(r['runs_delta'])<=0)
        check(not safe and r['safe']=='0','unexpected safe output')
        if arm=='natural_agree_edge' and c=='floor':
            print(j,cols,*nums(r,cols).astype(int),'normal in',r['normal_in'])
    factorial = [r for r in d['checks'] if r['test']=='paired_factorial']
    for row in factorial:
        j,p,c,metric = (row[k] for k in ['job','panel','scope','cell'])
        sub = [swaps[j,p,c,'matched_'+t] for t in ('raw_legacy','raw_edge','agree_legacy','agree_edge')]
        check(len({r['entered'] for r in sub})==1,'matched cells')
        x,y,u,v = [int(r[metric]) for r in sub]
        eff = {'entry':(u+v-x-y)/2,'donor':(v+y-u-x)/2,'interaction':v-y-u+x}
        same(eff[row['arm']],float(row['delta_sum']))
    print(len(ev),'events rows;',len(alarms),'alarm rows;',len(swaps),'swaps;',len(factorial),'factor effects')


if __name__=='__main__':
    data = read(Path(sys.argv[1]))
    summary = ranking(data)
    routing(data,summary)
    retrieval(data)
    ledger(data)
    print('Public aggregate checks passed. Private inputs, per-file seals and 23-source draws remain host attestations.')
