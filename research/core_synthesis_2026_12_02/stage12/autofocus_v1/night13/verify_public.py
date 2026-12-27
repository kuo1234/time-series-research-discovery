"""Offline public checks. No private evaluator, model or network access required."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from collections import defaultdict
from datetime import datetime
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('assertions required')


@lru_cache(maxsize=32768)
def safe(v):
    if (re.search(r'(?i)\b[a-f0-9]{32}\b',v) or re.search(r'[/\\\[\]\r\n]',v)
            or v.startswith(('=','@')) or v.lower() in ('nan','inf','-inf','+inf')):
        raise ValueError('unsafe or invalid cell')


def check_rows(rows):
    for row in rows:
        if int(row['n'])!=350 or row['status']!='OK':
            raise ValueError('partial or failed rank')
        if row['policy']=='native250':
            assert 0<=float(row['max_error'])<=1e-9
        else:
            assert row['policy']=='fast250' and row['max_error']=='NA'
        assert 0<=float(row['vus'])<=1
        for k in ('69','70'):
            assert abs(float(row['vus'])-int(k)/100-float(row['delta'+k]))<1e-12


def read(path):
    op = gzip.open if path.suffix=='.gz' else open
    with op(path,'rt',encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    assert rows
    for row in rows:
        for k,v in row.items():
            safe(k)
            safe(v)
    return rows


def check_events(row):
    old,hit,kept,gain,lost,net = (int(row[k]) for k in ('old','hit','kept','gain','lost','net'))
    assert min(old,hit,kept,gain,lost)>=0 and old==kept+lost and hit==kept+gain and net==gain-lost


def verify_devices(root):
    base = root/'code/night13' if (root/'code').exists() else root
    digests = json.loads((root/'cuda/pixels.json').read_bytes())
    assert digests['images']==2880 and digests['pixels']==20044800
    assert hashlib.sha256((base/'visibility.py').read_bytes()).hexdigest()==digests['code']
    assert hashlib.sha256((root/'cuda/visibility.csv').read_bytes()).hexdigest()==digests['sha']
    experiments = read(root/'cuda/visibility.csv')
    assert {r['policy']:int(r['accepted']) for r in experiments}==dict(isolated=30,periodic=0,late=30)
    accepted = []
    for device,folder in [('cpu','gpu'),('cuda','cuda')]:
        d = root/folder
        rec = json.loads((d/'receipt.json').read_bytes())
        assert rec['device']==device and rec['render_sha256']==digests[device]
        assert rec['status']=='FAIL_DISCRIMINATION' and rec['real_files']==0
        assert rec['reverse_equal'] and rec['restore_equal'] and rec['blind'].startswith('NOT_RUN')
        assert max(rec['max_token_error'],rec['max_effect_error'])<=rec['tolerance']==1e-6
        for k,h in rec['tables'].items():
            assert hashlib.sha256((d/k).read_bytes()).hexdigest()==h
        for k,h in rec['code'].items():
            p = base/k if k=='replay_cuda.py' else root/'gpu'/k
            assert hashlib.sha256(p.read_bytes()).hexdigest()==h
        cost = read(d/'gpu_cost.csv')
        assert len(cost)==2 and cost[0]['images']=='704' and cost[1]['n']=='0'
        assert all(r['n']=='0' for r in read(d/'phase.csv'))
        a = {}
        for r in read(d/'gpu_controls.csv'):
            if r['panel']=='blind':
                assert r['n']=='0'
                continue
            assert int(r['accepted'])+int(r['vetoed'])==int(r['n'])==2
            assert a.setdefault(r['case'],int(r['accepted']))==int(r['accepted'])
        assert len(a)==11 and all(a[t]==2 for t in ('single','double','regular','seam'))
        assert all(a[t]==0 for t in ('no_event','self','same_patch'))
        accepted.append(a)
    assert accepted[0]==accepted[1]


def verify_alarms(root):
    d = root/'alarm'
    assert all(r['status']=='ok' and float(r['delta'])==0 for r in read(d/'preflight.csv'))
    def key(r):
        return r['panel'],r['mode'],r['policy'],r['arm']
    cases = read(d/'alarm.csv.gz')
    table = {key(r):r for r in cases}
    assert len(cases)==len(table)==5*22*13
    sizes = dict(U350=350,U279=279,OMIT30=320,OTHER71=71,CLEAN=16)
    for (panel,mode,policy,a),r in table.items():
        assert int(r['n'])==sizes[panel]
        for total,left,right in [('points','tp_points','normal'),('boxes','empty','hit_boxes'),
            ('boxes','tp11','fp11'),('events','tp11','fn11'),('truth_points','tp_points','fn_points'),
            ('short','single','short2'),('total','normal_total','truth_points')]:
            assert int(r[total])==int(r[left])+int(r[right])
        assert int(r['events'])==int(r['short'])+int(r['long'])+int(r['missed'])
        if policy in ('points','boxes_points'):
            m = table[panel,mode,'a0.1','M2']
            assert r['points']==m['points'] and r['same_points']==r['n']
            if policy=='boxes_points':
                assert r['boxes']==m['boxes'] and r['same_boxes']==r['n']
        if panel=='CLEAN':
            assert r['normal']==r['points'] and r['empty']==r['boxes']
    seen = set()
    for r in read(d/'events_paired.csv.gz'):
        check_events(r)
        panel,mode,policy,arm = key(r)
        kind,size = r['kind'],r['size']
        seen.add((key(r),kind,size))
        assert r['hit']==table[key(r)][('' if kind=='coverage' else 'peak_')+size]
        col = {'coverage':'','peak':'peak_','peak_vs_D0':'d0_'}[kind]+size
        assert r['old']==table[panel,mode,policy,'M2'][col]
    assert len(seen)==4*22*13*12
    sources = defaultdict(list)
    for r in read(d/'f1_source.csv'):
        sources[key(r)].append(r)
        for metric,x,y,z in [('author_f1','edges','empty','missed'),('one_f1','tp11','fp11','fn11')]:
            num = 2*int(r[x])
            assert abs(num/max(1,num+int(r[y])+int(r[z]))-float(r[metric]))<=1e-12
    assert len(sources)==22*13
    for k,rows in sources.items():
        assert len(rows)==len({r['source'] for r in rows})==23 and sum(int(r['n']) for r in rows)==350
        for metric in ('author_f1','one_f1','author_oracle'):
            assert abs(math.fsum(float(r[metric]) for r in rows)/23-float(table[k][metric]))<1e-12
    assert not any(int(r['strict_alarm_pass']) for r in read(d/'decision.csv')
                   if r['panel']=='U350' and r['arm']=='C_JOINT')
    print('Alarm: 1,430 panel rows, event identities and 23-source F1 verified')


def verify_marks(root):
    d = root/'marks'
    checks = read(d/'preflight.csv')
    assert len(checks)==30 and all(r['status']=='ok' and r['value']==r['expected'] for r in checks)
    budgets = {(r['panel'],r['policy'],r['arm']):r for r in read(d/'budget.csv')}
    assert len(budgets)==1610
    marks = read(d/'marks.csv')
    assert len(marks)==len(budgets)==len({(r['panel'],r['policy'],r['arm']) for r in marks})
    for r in marks:
        row = budgets[r['panel'],r['policy'],r['arm']]
        assert int(row['active'])+int(row['unsent'])==int(r['n'])==int(row['n'])
        assert int(row['sent'])+int(row['unused'])==int(row['cap'])
        assert int(row['normal'])+int(row['repeat_event'])+int(r['exact_total'])==int(row['sent'])
        assert int(row['inside'])+int(row['outside'])==int(row['sent'])
        assert int(row['new_single'])<=int(row['new_short'])<=int(row['new_total'])
        if row['windows']!='NA':
            assert int(row['new_single'])<=int(row['pooled_cap'])<=int(row['visible'])<=int(row['oracle'])
            assert int(row['spaced5'])<=int(row['count5'])<=int(row['visible'])
            assert int(row['window_points'])==61*int(row['windows'])
        for kind in ('d0','peak','m2'):
            for name in ('single','short2','short','long','total'):
                tag = kind+'_'+name+'_'
                assert int(r[tag+'lost'])==0 and r[tag+'before']==r[tag+'kept']
                assert int(r[tag+'before'])+int(r[tag+'gain'])==int(r[tag+'after'])
    pairs = read(d/'paired.csv')
    assert len(pairs)==3220
    for r in pairs:
        for size in ('single','short2','short','long','total'):
            v = {k:r[size+'_'+k] for k in ('before','after','kept','gain','lost','net')}
            check_events(dict(v,old=v['before'],hit=v['after']))
        if r['arm']=='pool' and r['reference']=='ink3':
            assert r['sent_delta']=='0'
            for a,tem in [('pool','single_after'),('ink3','single_before')]:
                assert budgets[r['panel'],r['policy'],a]['new_single']==r[tem]
    funnel = read(d/'singleton_funnel.csv')
    for r in funnel:
        for mode in ('Bi','CAP240'):
            assert sum(int(v) for k,v in r.items() if k.startswith('first_'+mode+'_'))==int(r['events'])
            assert r['first_'+mode+'_success']==r['survive_'+mode+'_peak']
    assert {r['state']:int(r['events']) for r in funnel if r['arm']=='C_JOINT' and r['group']=='all'}=={
        'outside':10224,'inside_missed':1240,'d0_hit':72}
    for r in read(root/'matched.csv'):
        assert sum(int(r[k]) for k in ('short','long','duplicates','normal'))==int(r['sent'])
    print('Marking: 350 D0 replays, prefixes, net/gross identities, caps and funnel verified')


def verify_rank(d):
    rank = read(d/'ranking.csv')
    check_rows(rank)
    curves = {r['arm']:float(r['vus']) for r in rank}
    assert len(curves)==len(rank)==22
    for a,expected in [('M2',.677520021),('W2',.682104443),('R7',.682608186),
                       ('N2',.681695581177),('U2',.679575636172)]:
        assert abs(curves[a]-expected)<1e-9
    groups = read(d/'rank_groups.csv')
    for a in curves:
        for b in ('W2','R7'):
            panel = {r['panel']:r for r in groups if r['arm']==a and r['reference']==b}
            for parts in [('long1_5','long6','mixed','short'),('U279','OTHER71'),
                          ('active','inactive'),('zero','below_1pct','at_least_1pct')]:
                assert sum(int(panel[p]['n']) for p in parts)==350
                assert abs(math.fsum(float(panel[p]['contribution']) for p in parts)
                           -curves[a]+curves[b])<1e-10
            assert int(panel['OMIT30']['n'])==320
    for r in read(d/'official_metrics.csv'):
        assert int(r['n'])==350 and float(r['max_check'])<=1e-9
        if r['arm']!='N0':
            assert abs(float(r['VUS-PR'])-curves[r['arm']])<=1e-9
    for r in read(d/'source_ci.csv'):
        if r['reference'] in curves:
            assert abs(float(r['mean'])-curves[r['arm']]+curves[r['reference']])<=1e-9
    print('Rank: 22 curves, paired contributions and historical controls verified')


def check_full(r,rank):
    assert int(r['n'])==350 and r['status']=='OK'
    assert 0<=float(r['max_check'])<=1e-9 and 0<=float(r.get('max_diff',0))<=1e-9
    assert abs(float(r['AUC-PR'])-float(r['AP']))<=1e-9
    for metric,field in [('VUS-PR','vus'),('AP','AP'),('Standard-F1','standard')]:
        assert abs(float(r[metric])-float(rank[field]))<=1e-9


def check_delta(r,table):
    assert int(r['n'])==350 and r['status']=='OK'
    x,y = (float(table[r[k]][r['metric']]) for k in ('arm','reference'))
    assert float(r['baseline'])==y and float(r['mean'])==x
    assert abs(x-y-float(r['delta']))<1e-12
    assert r['direction']==('up' if x>y else 'down' if x<y else 'tie')


def check_cuts(exchange,regions):
    cuts = {(r['arm'],r['policy']):r for r in exchange}
    assert len(cuts)==len(exchange)==88
    assert len(regions)==12 and {(r['arm'],r['policy']) for r in regions}=={
        (a,t) for a in ('LOCAL','C_JOINT','PERM') for t in ('1','5','10','B')}
    for r in regions:
        a = cuts[r['arm'],r['policy']]
        assert r['k']==a['k'] and 0<=int(r['tie_exchange'])<=int(r['tie_boundary'])<=350
        for k,t in [('entered','in_true'),('left','out_true')]:
            assert sum(int(r[k+'_'+s]) for s in ('edge','core','short'))==int(a[t])
            assert int(r[k+'_exterior'])+int(r[k+'_gap'])+int(a[t])==int(a['enter'])


def check_strata(root,scores):
    strata = read(root/'strata.csv')
    assert len(strata)==21
    for a in ('PERM','LOCAL','C_JOINT'):
        rows = {r['panel']:r for r in strata if r['arm']==a}
        assert int(rows['substitute']['n'])==49 and int(rows['two_scales']['n'])==301
        for parts in [('U350',),('substitute','two_scales'),('tail_q1','tail_q2','tail_q3','tail_q4')]:
            assert sum(int(rows[n]['n']) for n in parts)==350
            assert sum(int(rows[n]['overlap']) for n in parts)==2059
            assert max(float(rows[n]['max_joint_lift']) for n in parts)<=.1+1e-12
            assert abs(math.fsum(float(rows[n]['contribution']) for n in parts)-scores[a]+scores['W2'])<1e-10


def verify_delivery(root):
    manifest = json.loads((root/'manifest.json').read_bytes())
    receipts = json.loads((root/'receipts.json').read_bytes())
    seal = json.loads((root/'seal_public.json').read_bytes())
    assert manifest['receipt_sha256']==hashlib.sha256((root/'receipts.json').read_bytes()).hexdigest()
    assert manifest['cpu']==seal['sha256'] and manifest['exposed'] is True
    assert manifest['panels']==dict(blind=396,duplicate=30,real=350,clean=16,sources=23)
    assert manifest['panels']['blind']-manifest['panels']['duplicate']==350+16
    assert seal['at']<=receipts['prefix_at']<min(v['at'] for v in receipts['opening'].values())
    assert set(receipts['opening'])=={'rank','alarm','marks'}
    assert receipts['counts']==dict(quick=350,primary=700,full=1750,vus=5250)
    assert len(receipts['files'])==9 and manifest['local_full']['n']==350
    code = root/'code/night13' if (root/'code').is_dir() else root
    assert receipts['script']==hashlib.sha256((code/'audit13.py').read_bytes()).hexdigest()
    assert manifest['local_full']['script']==hashlib.sha256((code/'local13.py').read_bytes()).hexdigest()
    assert manifest['local_full']['score']==manifest['supplement']['local_metrics.csv']
    assert manifest['prefix']==receipts['prefix'] and manifest['freeze']==seal['freeze']
    assert manifest['duplicate_checks']==30 and manifest['reverse_replayed']==396
    assert manifest['primary']==json.loads((root/'config.json').read_bytes())['primary']
    for key,name in [('prelock','gpu/prelock.json'),('cpu','gpu/receipt.json'),('cuda','cuda/receipt.json')]:
        assert manifest['D'][key]==hashlib.sha256((root/name).read_bytes()).hexdigest()
    clock = manifest['timing_utc_seconds']
    assert clock['cpu']==seal['at'] and clock['prefix']==receipts['prefix_at']
    assert clock['cpu']<clock['synthetic_end']<datetime.fromisoformat(clock['prelock_iso']).timestamp()<clock['prefix']
    assert all(clock[k]==r['at']<clock['cuda_replay'] for k,r in receipts['opening'].items())
    for n,h in manifest['supplement'].items():
        assert Path(n).name==n and hashlib.sha256((root/n).read_bytes()).hexdigest()==h
    for n,h in receipts['files'].items():
        assert Path(n).name==n and hashlib.sha256((root/n).read_bytes()).hexdigest()==h
    assert {r['policy']:int(r['n']) for r in read(root/'accounting.csv')}==receipts['counts']
    ranks = read(root/'ranking.csv')
    assert all(r['policy']=='native250' and int(r['n'])==350 for r in ranks)
    scores = {r['arm']:float(r['vus']) for r in ranks}
    assert scores.keys()==set(seal['arms'])
    previous = read(root/'quick/ranking.csv')
    assert {r['arm'] for r in previous}==set(scores)
    assert all(abs(scores[r['arm']]-float(r['vus']))<=1e-9 for r in previous)
    full = read(root/'official_metrics.csv')
    assert len(full)==8 and {r['arm'] for r in full}=={'N0','M2','W2','R7','N2','U2','PERM','C_JOINT'}
    local, = read(root/'local_metrics.csv')
    assert local['arm']=='LOCAL' and local['policy']=='get_metrics'
    for row in full+[local]:
        if row['arm']!='N0':
            check_full(row,next(r for r in ranks if r['arm']==row['arm']))
        else:
            assert abs(float(row['VUS-PR'])-.5191277370895929)<=1e-9
    metrics = {r['arm']:r for r in full+[local]}
    deltas = read(root/'metric_deltas.csv')
    assert len(deltas)==len({(r['arm'],r['reference'],r['metric']) for r in deltas})==120
    for r in deltas:
        check_delta(r,metrics)
    preflight = read(root/'preflight.csv')
    assert len(preflight)==55 and all(r['status']=='ok' and abs(float(r['value'])-float(r['expected']))<=1e-9
                                      for r in preflight)
    assert [r['arm'] for r in ranks if float(r['vus'])>=.69]==['LOCAL']
    assert scores['C_JOINT']<.69 and scores['PERM']>max(scores[a] for a in ('W2','PLACEBO','SHIFT'))
    contributions = defaultdict(list)
    for r in read(root/'rank_sources.csv'):
        assert int(r['n'])>=2
        contributions[r['arm'],r['reference']].append(r)
    assert len(contributions)==44
    for (a,b),group in contributions.items():
        assert sum(int(r['n']) for r in group)==350
        assert len(group)==len({r['source'] for r in group})==20
        assert all(abs(float(r['mean'])*int(r['n'])/350-float(r['contribution']))<1e-10 for r in group)
        assert abs(math.fsum(float(r['contribution']) for r in group)-scores[a]+scores[b])<1e-10
    tail = read(root/'rank_tail.csv')
    refs = {(r['arm'],r['reference']):r for r in read(root/'leave_out.csv')}
    assert len(tail)==44
    for r in tail:
        worst = [float(r[f'loss_rank_{i}']) for i in range(1,11)]
        ref = refs[r['arm'],r['reference']]
        assert worst==sorted(worst) and abs(worst[0]-float(ref['worst']))<1e-9
        assert abs(math.fsum(worst)/10-float(ref['worst10_mean']))<1e-9
    drops = read(root/'long_tail.csv')
    alarms = {(r['arm'],r['mode'],r['policy']):r for r in read(root/'alarm/alarm.csv.gz') if r['panel']=='U350'}
    assert len(drops)==210 and all(0<=float(r['fraction_pp'])<=100 for r in drops)
    for r in drops:
        ref = alarms[r['arm'],r['mode'],r['policy']]
        assert r['n']==ref['less_long'] and 1<=int(r['order'])<=10
        if r['order']=='1':
            assert abs(float(r['fraction_pp'])-100*float(ref['max_drop_fraction_long']))<=.050001
    budgets = {(r['policy'],r['arm']):r for r in read(root/'marks/budget.csv') if r['panel']=='U350'}
    shared = read(root/'sharing.csv')
    assert len(shared)==16
    for r in shared:
        b = budgets[r['policy'],r['arm']]
        assert r['exact']==b['new_single'] and r['visible']==b['visible'] and r['windows']==b['windows']
        assert int(r['windows_hit'])+int(r['extra_exact'])==int(r['exact'])
        assert int(r['multi_exact'])==int(r['multi'])+int(r['extra_exact'])
    check_cuts(read(root/'exchange.csv'),read(root/'exchange_regions.csv'))
    check_strata(root,scores)
    fails = {r['arm']:r['status'] for r in read(root/'failures.csv')}
    assert fails['D_CF']=='FAIL_DISCRIMINATION' and fails['ViT4TS']=='UNAVAILABLE'
    assert fails['C_JOINT']=='FAIL' and fails['D_PHASE']=='NOT_RUN'
    print('Native: 22 x 350; 8 metric sets and exploratory LOCAL, receipts and failures verified')


def main():
    hashes = ROOT/'SHA256SUMS'
    if hashes.exists():
        assert not any(p.is_symlink() for p in ROOT.rglob('*'))
        names = set()
        for line in hashes.read_text().splitlines():
            h,n = line.split('  ',1)
            p = ROOT/n
            assert p.resolve().is_relative_to(ROOT) and not p.is_symlink()
            assert p not in names and hashlib.sha256(p.read_bytes()).hexdigest()==h
            names.add(p)
        assert names=={p for p in ROOT.rglob('*') if p.is_file() and p!=hashes}
    f = json.loads((ROOT/'freeze_public.json').read_bytes())
    s = json.loads((ROOT/'seal_public.json').read_bytes())
    assert f['sha256']==s['freeze'] and not f['smoke'] and f['at']<=s['at']
    assert f['count']==s['replay']==396 and len(set(s['arms']))==22
    assert s['targets']['short']<=396*25 and s['targets']['long']<=396*5
    assert s['targets']['outside']<=396*5
    if (ROOT/'code').is_dir():
        for name,h in f['code'].items():
            assert hashlib.sha256((ROOT/'code/night13_plan'/name).read_bytes()).hexdigest()==h
        assert hashlib.sha256((ROOT/'code/night13/rankwork.py').read_bytes()).hexdigest()==s['score_driver']
        assert (ROOT/'code/night13/verify_public.py').read_bytes()==(ROOT/'verify_public.py').read_bytes()
    verify_rank(ROOT)
    verify_rank(ROOT/'quick')
    verify_devices(ROOT)
    verify_marks(ROOT)
    verify_alarms(ROOT)
    verify_delivery(ROOT)
    print('NIGHT13: public commitments verified')


if __name__=='__main__':
    main()
