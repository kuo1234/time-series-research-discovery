"""Offline verification of NIGHT14. Run python3 -IB verify_public.py from the release."""
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sys

if not __debug__:
    raise RuntimeError('assertions required')

ROOT = Path(__file__).resolve().parent
CODE = ROOT/'code/night14' if (ROOT/'code').is_dir() else ROOT
PUBLIC = '45470cbca0c5c711c770e942264f570aedc086fea34a675a97db4c8e70175324'
BOOK = '5f5f11b6b09dc9761b63291a77340d0fb81f0b495bb1dc0bd441abd2a1d89537'
COMMON = set('panel arm reference mode policy n status'.split())
SPLITS = [('short','mixed','long1_5','long6'),('substitute','two_scales'),
          ('U279','OTHER71'),('zero','below_1pct','at_least_1pct'),('core_active','core_inactive')]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checksums(root):
    names = []
    for path in root.rglob('*'):
        assert not path.is_symlink()
        if path.is_file() and path!=root/'SHA256SUMS':
            names.append(path.relative_to(root).as_posix())
    assert (root/'SHA256SUMS').read_bytes()==''.join(
        f'{sha(root/name)}  {name}\n' for name in sorted(names)).encode()


@lru_cache(maxsize=65536)
def safe(v):
    if (re.search(r'(?i)\b[a-f0-9]{32}\b|[/\\\[\]\r\n]',v) or v.startswith(('=','@'))
            or v.lower() in ('nan','inf','+inf','-inf')):
        raise ValueError('unsafe or invalid CSV cell')


def scan(p):
    op = gzip.open if p.suffix=='.gz' else open
    with op(p,'rt',encoding='utf8',newline='') as f:
        rows = csv.reader(f)
        fields = next(rows)
        assert COMMON<=set(fields) and len(fields)==len(set(fields)), p.name
        assert not set(fields)&set('file filename key path start end event_id position identity'.split())
        for k in fields:
            safe(k)
        n = 0
        for n,row in enumerate(rows,1):
            assert len(row)==len(fields),p.name
            for v in row:
                safe(v)
        assert n
        return n


def read(p):
    with p.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def meta(p):
    return json.loads(p.read_bytes())


def fingerprint(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def same(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-11,rel_tol=1e-11),(x,y)


def verify_files(base,files):
    for name,h in files.items():
        assert Path(name).name==name
        p = base/name
        if not p.exists() and name.endswith('.csv'):
            actual = hashlib.sha256(gzip.decompress((base/(name+'.gz')).read_bytes())).hexdigest()
        else:
            actual = sha(p)
        assert actual==h,name


def implementation(base,files):
    # Nested marks, alarm and GPU modules belong to the same versioned tree.
    actual = {p.relative_to(base).as_posix():sha(p) for p in base.rglob('*')
              if p.suffix in ('.py','.sh') and p.is_file() and not p.is_symlink()}
    assert actual==files
    if base!=ROOT and base==CODE:
        for name,h in files.items():
            if name=='verify_public.py' or name.startswith('gpu/'):
                assert sha(ROOT/name)==h


def commitments(m):
    cfg = meta(ROOT/'config.json')
    f,s = (meta(ROOT/x) for x in ('freeze_public.json','seal_public.json'))
    assert sha(ROOT/'seal_public.json')==PUBLIC and sha(ROOT/'freeze_public.json')==s['freeze_public']
    assert sha(ROOT/'config.json')=='69dd9ba79ef0dcde2a3f2b04ae3e5dd31a4108acfa9612f83a078490c04d706e'
    assert m['public']==PUBLIC and m['book']==BOOK and m['duplicates']==30
    assert m['panels']==dict(U350=350,U279=279,OTHER71=71,OMIT30=320,CLEAN16=16)
    assert s['replay']==s['extra_replay']==f['cpu']['count']==396==350+16+m['duplicates']
    assert s['roster_size']==350 and s['reversed_allocations']==5 and s['spend']==8750
    assert f['cpu']['at']<s['cpu_at']<=s['roster_mtime']<=s['batch_at']<s['at']
    assert f['calibration']['at']<f['cuts']['at']<f['validation']['at']<f['supplement']['at']
    assert fingerprint(f['calibration'])==f['cuts']['frozen']
    assert fingerprint(f['cuts'])==f['validation']['cut']
    assert fingerprint(f['validation'])==f['supplement']['calibration']
    assert fingerprint(f['cpu'])==f['freeze'] and fingerprint(f['supplement'])==f['extra_freeze']
    assert s['cpu']==f['supplement']['cpu'] and f['supplement']['t']==f['cuts']['cuts']['0.95']
    assert s['cpu_at']<f['supplement']['at']<=s['targets_at']<=s['extra_at']<=s['at']
    assert s['at']<m['announced_at']<m['opened_at']<=m['book_at']
    assert fingerprint(dict(adapters=m['adapters'],at=m['opened_at'],code=m['opening_code'],
                            public=PUBLIC))==m['opened']
    for folder,module in [('night14_plan','score14'),('night12','score12'),('night13','marks13')]:
        assert sha(CODE.parent/folder/(module+'.py'))==m['adapters'][module]
    assert cfg['draws']==10000 and cfg['seed']==14 and m['sources']==23
    verify_files(CODE.parent/'night14_plan',f['cpu']['code']['plan'])
    verify_files(CODE.parent/'night13_plan',f['cpu']['code']['dependencies'])
    verify_files(CODE,{'calibrate14.py':f['calibration']['code'],'supplement14.py':f['supplement']['code'],
                       'record14.py':s['record_code'],'opening14.py':m['opening_code']})
    assert sha(ROOT/'gpu/prelock.json')=='6fac8921bb64b005911b824ad411ac1f9b8492fd1db141e3c8ad61a82bca3767'
    gpu = meta(ROOT/'gpu/prelock.json')
    assert gpu['pins']==f['calibration']['pins']
    for name,h in gpu['code'].items():
        base = CODE/'gpu' if name in ('p3.py','test_p3.py') else CODE.parent/'night14_plan'
        assert sha(base/name)==h
    return cfg,f['cpu']['arms']+f['supplement']['arms']


def movement(root):
    assert sha(root/'movement.json')=='a0cb2cdb3e51bff09b3b3a99a5b91440893f6acd151a140a90a2f70a4e5f8fdb'
    verify_files(root,meta(root/'movement.json')['files'])
    act = read(root/'activation.csv')
    groups = {(r['arm'],r['panel']):r for r in act}
    assert len(groups)==len(act)==91
    for a in {r['arm'] for r in act}:
        base = groups[a,'U350']
        assert int(base['n'])==350 and int(base['points'])==18160361
        for split in SPLITS[:2]:
            for k in ('n','changed','active','inactive','core','core_changed','points','bands','locks'):
                assert sum(int(groups[a,g][k]) for g in split)==int(base[k])
        assert int(base['active'])+int(base['inactive'])==350
    core = groups['P1_CORE','U350']
    assert core['core']==core['core_changed']==core['changed']==groups['P1_RANDOM','U350']['changed']
    changes = read(root/'exchange.csv')
    assert len(changes)==52
    for r in changes:
        assert int(r['old'])+int(r['gain'])==int(r['new'])+int(r['lost'])
        for side in ('in_','out_'):
            assert sum(int(r[side+k]) for k in ('core','edge','short','valley','exterior'))==int(r['enter'])
            assert int(r[side+'single'])<=int(r[side+'short'])
        assert int(r['true'])-int(r['prior_true'])==sum(
            int(r['in_'+k])-int(r['out_'+k]) for k in ('core','edge','short'))
        if r['policy']=='B':
            assert int(r['k'])==1908840


def check_rank(r):
    assert int(r['n'])==350 and r['policy'] in ('native250','get_metrics') and r['status']=='OK'
    assert all(0<=float(r[k])<=1e-9 for k in ('max_error','max_ap_error','max_f1_error'))
    assert all(0<=float(r[k])<=1 for k in ('vus','AP','standard'))
    same(float(r['vus'])-.7,r['delta70'])


def ranking(cfg,arms):
    rec = meta(ROOT/'rank_receipt.json')
    assert rec['pin']==BOOK and rec['n']==7700 and rec['quick_seconds']>0
    assert rec['quick']=='e32661fdfff59eca4170ae2110957e95254da6b36380ec2c642afad4273ec364'
    verify_files(CODE,{'rank14.py':rec['driver'],'summary14.py':rec['code']})
    verify_files(ROOT,rec['files'])
    rows = read(ROOT/'ranking.csv')
    rank = {r['arm']:r for r in rows}
    assert list(rank)==arms and len(rows)==22
    for row in rows:
        check_rank(row)
        assert (row['policy']=='get_metrics')==(row['arm'] in cfg['full'])
    cost = read(ROOT/'accounting.csv')
    assert [r['arm'] for r in cost]==arms
    for r in cost:
        assert int(r['n'])==350==sum(int(r[k]) for k in ('HIT','MISS','NATIVE','HISTORY'))
        assert int(r['quick_hits'])+int(r['quick_misses'])==350
        if r['arm'] in cfg['full']:
            assert int(r['HIT'])+int(r['MISS'])==350
    suite = {r['arm']:r for r in read(ROOT/'official_metrics.csv')}
    assert set(suite)==set(cfg['full'])|{'N0'}
    metrics = {'VUS-PR':'vus','AP':'AP','Standard-F1':'standard'}
    for a,r in suite.items():
        assert int(r['n'])==350 and float(r['max_check'])<=1e-9
        same(r['AP'],r['AUC-PR'])
        if a!='N0':
            for k,field in metrics.items():
                same(r[k],rank[a][field])
    for r in read(ROOT/'metric_deltas.csv'):
        same(r['delta'],float(suite[r['arm']][r['metric']])-float(suite[r['reference']][r['metric']]))
    pre = read(ROOT/'preflight.csv')
    assert len(pre)==26
    for r in pre:
        assert float(r['max_abs_error'])<=1e-9 and abs(float(r['value'])-float(r['expected']))<=1e-9
        if r['arm'] in rank:
            same(r['value'],rank[r['arm']]['vus'])
    parts = {(r['arm'],r['reference'],r['panel']):r for r in read(ROOT/'rank_groups.csv')}
    assert len(parts)==22*3*15
    for a in arms:
        for b in ('LOCAL','W2','R7'):
            delta = float(rank[a]['vus'])-float(rank[b]['vus'])
            for split in SPLITS:
                cells = [parts[a,b,g] for g in split]
                assert sum(int(c['n']) for c in cells)==350
                same(sum(float(c['contribution']) for c in cells),delta)
                for k,v in metrics.items():
                    same(sum(float(c[k])*int(c['n']) for c in cells if int(c['n']))/350,rank[a][v])
    def value(a,k):
        return float(suite[a][k] if a=='N0' else rank[a][metrics[k]])
    tables = [read(ROOT/(name+'.csv')) for name in ('source_ci','leave_out','tail')]
    assert len(tables[0])==438
    for ci,loo,tail in zip(*tables,strict=True):
        a,b,k = ci['arm'],ci['reference'],ci['metric']
        assert all((r['arm'],r['reference'],r['metric'])==(a,b,k) for r in (loo,tail))
        same(ci['mean'],value(a,k)-(0 if b=='absolute' else value(b,k)))
        assert int(ci['draws'])==10000 and int(ci['seed'])==14
        assert sum(int(ci[j]) for j in ('positive','negative','tie'))==23
        assert float(ci['lo'])<=float(ci['hi'])
        worst = [float(tail[f'worst_{i+1}']) for i in range(10)]
        omitted = [float(loo[f'omit_{i+1}']) for i in range(23)]
        assert sorted(worst)==worst and sorted(omitted)==omitted
        same(worst[0],loo['worst'])
        same(sum(worst)/10,loo['worst10_mean'])
        same(omitted[0],loo['loo_min'])
        same(omitted[-1],loo['loo_max'])
    sources = defaultdict(list)
    for r in read(ROOT/'rank_sources.csv'):
        sources[r['arm']].append(r)
    assert set(sources)==(set(arms)|{'N0'})-{'LOCAL'}
    for a,items in sources.items():
        assert sum(int(r['n']) for r in items)==350
        delta = value(a,'VUS-PR')-value('LOCAL','VUS-PR')
        same(sum(float(r['contribution']) for r in items),delta)
        same(sum(float(r['absolute'])*int(r['n']) for r in items)/350,value(a,'VUS-PR'))
        for r in items:
            same(float(r['delta'])*int(r['n'])/350,r['contribution'])
            same((delta-float(r['contribution']))*350/(350-int(r['n'])),r['drop'])
    factorial = read(ROOT/'factorial.csv')
    assert len(factorial)==15
    for k in metrics:
        def diff(a,b):
            return value(a,k)-value(b,k)
        expected = dict(file_same_span=diff('P1_FILE_S','P1_CORE'),
                        band_change_span=diff('P1_BAND_CAP','P1_CORE'),
                        span_context_interaction=diff('P1_CAP','P1_FILE_S')-diff('P1_BAND_CAP','P1_CORE'),
                        old_short_interaction=diff('J_STRONG','P1_CORE')-diff('LOCAL_STRONG','LOCAL'),
                        mix_interaction=diff('J14','P1_CORE')-diff('LOCAL_MIX','LOCAL'))
        for row in factorial:
            if row['metric']==k:
                same(expected.pop(row['arm']),row['mean'])
        assert not expected
    oracle = [float(r['vus']) for r in read(ROOT/'oracle.csv') if r['panel']=='U350']
    assert len(oracle)==3 and oracle==sorted(oracle) and oracle[0]>=value('P1_CORE','VUS-PR')
    return rank


def concordance(rank):
    rows = read(ROOT/'concordance.csv')
    pairs = [('J14','LOCAL'),('J14','P1_CORE'),('P1_CORE','LOCAL')]
    groups = {(r['arm'],r['reference']):r for r in read(ROOT/'rank_groups.csv') if r['panel']=='U350'}
    assert len(rows)==6
    for a,b in pairs:
        strict,limited = [r for r in rows if (r['arm'],r['reference'])==(a,b)]
        assert float(strict['tolerance'])==0 and float(limited['tolerance'])==1e-9
        for r in (strict,limited):
            assert int(r['n'])==350 and int(r['decile_n'])==35
            same(sum(float(r[k]) for k in ('top_decile','middle','bottom_decile')),
                 float(rank[a]['vus'])-float(rank[b]['vus']))
            for k in ('vus','AP','standard'):
                assert sum(int(r[k+'_'+s]) for s in ('positive','negative','tie'))==350
                assert int(r['all_up'])<=int(r[k+'_positive']) and int(r['all_down'])<=int(r[k+'_negative'])
                assert int(limited[k+'_tie'])>=int(strict[k+'_tie'])
            assert int(r['all_up'])+int(r['up_but_hurt'])<=int(r['vus_positive'])
            assert int(r['all_up'])<=int(r['no_drop'])<=350-int(r['all_down'])
        if (a,b) in groups:
            assert strict['vus_positive']==groups[a,b]['wins'] and strict['vus_negative']==groups[a,b]['losses']


def localization():
    sys.path.insert(0,str(CODE/'marks'))
    import verify_marks as vm
    d = ROOT/'marks/tables'
    receipt = meta(d/'summary.json')
    assert receipt['book']==BOOK
    verify_files(CODE/'marks',receipt['code'])
    verify_files(d,receipt['files'])
    vm.verify(d)
    marks = {vm.key(r)[1:]:r for r in vm.rows(d,'marks') if r['panel']=='U350'}
    p = next(r for r in vm.rows(d,'mark_pairs') if (*vm.key(r),r['reference'])==vm.PRIMARY)
    assert p['decision']=='PASS' and int(p['sent_delta'])==int(p['old_long_lost'])==0
    assert all(int(marks['batch',a]['sent'])==8750 for a in vm.BATCH)
    assert sum(int(r['sent']) for r in read(ROOT/'length.csv')
               if r['panel']=='U350' and r['arm']=='calibrated')==int(marks['dynamic','calibrated']['sent'])
    assert sha(ROOT/'attrition.csv')=='b122741b0ba26b5d688e10263f2429f9406d21c2105ae4265c5df3f53547dd15'
    rows = read(ROOT/'attrition.csv')
    allrow, = [r for r in rows if r['group']=='all']
    for key in (allrow.keys()-COMMON-{'group'})|{'n'}:
        assert int(allrow[key])==sum(int(r[key]) for r in rows if r['group']!='all')
    for r in rows:
        assert int(r['missing'])==sum(int(r[k]) for k in ('hidden','selected','blocked','exhausted'))
        assert int(r['blocked'])==sum(int(r['blocked_'+k]) for k in ('single','other','normal'))
    assert allrow['selected']==marks['context.5','ink_g3_r0']['new_single']
    files = int(allrow['n'])-int(next(r['n'] for r in rows if r['group']=='zero'))
    assert files==21
    grid = [r for r in vm.rows(d,'window_grid') if r['panel']=='U350' and r['arm']=='ink_g3_r0']
    for windows,found,visible,hit in [(1,19,78,19),(3,20,260,56),(5,20,412,92)]:
        policy = f'context.{windows}'
        m = marks[policy,'ink_g3_r0']
        slots = [r for r in grid if r['policy']==policy]
        assert len(slots)==windows and int(m['new_single_files'])==found<=files
        assert sum(int(r['visible']) for r in slots)==visible
        assert sum(int(r['dense_windows'])+int(r['isolated_windows']) for r in slots)==hit
        assert all(int(r['dense_zero'])==0 and r['isolated_hit']==r['isolated_windows'] for r in slots)
        assert int(m['sent'])==350*windows*5
    for name,policy,a in [('mix','outside','mix'),('peaks3','batch','peaks_3'),('dynamic','dynamic','dynamic')]:
        assert allrow[name+'_single']==marks[policy,a]['new_single']
        assert allrow[name+'_sent']==marks[policy,a]['sent']
    return marks


def alarm(m,marks):
    sys.path.insert(0,str(CODE/'alarm'))
    import verify_alarm as va
    d = ROOT/'alarm/tables'
    verify_files(d,m['alarm']['files'])
    assert fingerprint(dict(pin=BOOK,shards=m['alarm']['shards'],
                            public=m['alarm']['files']))==m['alarm']['receipt']
    va.verify(d)
    table = {va.ident(r)[1:]:r for r in va.read(d,'alarm') if r['panel']=='U350'}
    assert set(table)==set(va.keys(True))
    for r in va.read(d,'flow_before_after'):
        if r['group']=='outside_single':
            route = 'mix' if r['reference']=='P1_CORE' else 'strong'
            assert int(r['events'])==10224
            if r['reference'] in ('P1_CORE','C_LONG'):
                assert r['issued']==marks['ranked',route]['outside_single']
    return table


def visibility(table,marks):
    rows = read(ROOT/'long_visibility.csv')
    act = {r['panel']:r for r in read(ROOT/'activation.csv') if r['arm']=='P1_CORE'}
    assert len(rows)==80
    for mode in ('Bi','CAP240'):
        for ref in ('LOCAL','M2'):
            cells = {(r['panel'],r['stage']):r for r in rows if r['mode']==mode and r['reference']==ref}
            assert len(cells)==20
            for panel in ('U350',*SPLITS[0]):
                stages = [cells[panel,k] for k in ('outside','edge','lock','core')]
                for row in stages:
                    assert row['n']==act[panel]['n']
                    assert int(row['hit'])+int(row['lost'])==int(row['old'])+int(row['gain'])
                    assert 0<=int(row['restored_at_ref_cut'])<=int(row['lost'])<=int(row['old'])
                for i,k in ((0,'long_core'),(1,'supported_long_core'),(3,'eligible_long_core')):
                    assert sum(int(r['points']) for r in stages[i:])==int(act[panel][k])
                if panel=='U350':
                    a = table[mode,'a0.1','P1_CORE',ref]
                    for k,b in [('events','truth_long'),('gain','gain_long'),('lost','lost_long'),('hit','long')]:
                        assert sum(int(r[k]) for r in stages)==int(a[b])
                    for row in stages:
                        for k in ('points','events','hit','gain','lost','restored_at_ref_cut'):
                            assert sum(int(cells[g,row['stage']][k]) for g in SPLITS[0])==int(row[k])
    pairs = read(ROOT/'shared_pairs.csv')
    assert len(pairs)==6
    for gap in ('1','2_5','6_60'):
        old,new = [r for r in pairs if r['gap']==gap]
        assert old['arm']==new['reference']=='ink_g3_r0' and old['pairs']==new['pairs']
        for r in (old,new):
            assert 0<=int(r['both'])<=int(r['one'])<=int(r['pairs'])
        for k in ('one','both'):
            assert int(old[k])+int(new[k+'_gain'])==int(new[k])+int(new[k+'_lost'])
    s, = read(ROOT/'spacing.csv')
    assert (s['arm'],s['reference'])==('ink_g2_r0','ink_g3_r0')
    assert int(s['seed'])==14 and int(s['draws'])==10000
    assert sum(int(s[k]) for k in ('positive','negative','tie'))==23
    a,b = [marks['context.5',s[k]] for k in ('arm','reference')]
    assert a['sent']==b['sent']=='8750'
    same(s['mean'],(int(a['new_single'])-int(b['new_single']))/350)


def decisions(rank,table):
    sys.path[:0] = [str(CODE/'marks'),str(CODE/'alarm')]
    import verify_marks as vm
    import verify_alarm as va
    ledger = read(ROOT/'failures.csv')
    flags = {r['arm']:r['status'] for r in ledger}
    assert len(flags)==len(ledger) and set(flags.values())<={'PASS','FAIL','NOT_RUN','UNAVAILABLE'}
    ci,loo = ({(r['arm'],r['reference']):r for r in read(ROOT/name) if r['metric']=='VUS-PR'}
              for name in ('source_ci.csv','leave_out.csv'))
    def check(arm,passed):
        assert flags[arm]==('PASS' if passed else 'FAIL'),arm
    for a in ('P1_CORE','J14'):
        check(a+'_70',float(rank[a]['vus'])>=.70)
        for field in ('AP','standard'):
            check(a+'_'+field,float(rank[a][field])>=float(rank['LOCAL'][field]))
        for b in ('LOCAL','W2','R7'):
            check(a+'_stable_'+b,min(float(ci[a,b]['lo']),float(ci[a,b]['equal']),
                  float(loo[a,b]['loo_min']))>0)
    check('P1_position',float(ci['P1_CORE','P1_RANDOM']['mean'])>0)
    key = 'P1_CORE','P1_RANDOM'
    check('P1_position_stability',min(float(ci[key]['lo']),float(ci[key]['equal']),float(loo[key]['loo_min']))>0)
    primary, = [r for r in vm.rows(ROOT/'marks/tables','source_ci')
                if (*vm.key(r),r['reference'])==vm.PRIMARY and r['metric']=='new_single']
    check('context.5_stability',all(float(primary[k])>0 for k in ('low','equal_source','loo_min')))
    spacing, = read(ROOT/'spacing.csv')
    check('spacing_stability',all(float(spacing[k])>0 for k in ('lo','equal','loo_min')))
    d = ROOT/'marks/tables'
    marks = {vm.key(r)[1:]:r for r in vm.rows(d,'marks') if r['panel']=='U350'}
    for name,policy,a,b in [('mix','matched','mix','S'),('dynamic','equal.dynamic.mix','dynamic','mix'),
                            ('peaks_3','batch','peaks_3','fixed')]:
        x,y = marks[policy,a],marks[policy,b]
        assert x['sent']==y['sent'] and int(x['new_single'])<int(y['new_single'])
        check(name,False)
    clean, = [r for r in vm.rows(d,'clean') if vm.key(r)==('CLEAN16','dynamic','calibrated')]
    assert int(clean['active'])==9
    check('calibrated',False)
    for name in ('CPU','preflight','native','get_metrics'):
        check(name,True)
    assert flags['context.5']=='PASS' and flags['P3_REAL']=='NOT_RUN'
    assert flags['P3_SYNTHETIC']==meta(ROOT/'gpu/receipt.json')['status']
    assert all(flags[k]=='NOT_RUN' for k in ('UNSEEN','normal','low_prevalence','drift'))
    assert flags['ViT4TS']=='UNAVAILABLE'
    fixed_ci,fixed_loo = ({(r['mode'],r['metric']):r for r in va.read(ROOT/'alarm/tables',name)
                           if va.ident(r)==('U350',r['mode'],'a0.1','J14','M2')}
                          for name in ('source_ci','leave_out'))
    veto,all_ok = True,all(flags['J14_'+k]=='PASS' for k in ('70','AP','standard'))
    for mode in ('Bi','CAP240'):
        for a,b in [('P0_KEEP','C_JOINT'),('J14_KEEP','J14')]:
            assert int(table[mode,'a0.1',a,b]['delta_empty'])>0
            check(a,False)
        for metric in ('point_f1','one_f1','author_f1'):
            r = fixed_ci[mode,metric]
            check('J14_'+mode+'_stable_'+metric,min(float(r['lo']),float(r['equal_delta']),
                  float(fixed_loo[mode,metric]['loo_min']))>0)
        fixed = table[mode,'a0.1','J14','M2']
        delta = lambda k:float(fixed['delta_'+k])
        f1 = delta('author_f1')>0 and delta('one_f1')>0 and delta('point_f1')>=0
        cost = max(delta('empty'),delta('normal'))<=0 and min(delta('empty'),delta('normal'))<0
        check('J14_'+mode+'_F1',f1)
        check('J14_'+mode+'_cost',cost)
        all_ok &= f1 and cost
        row = table[mode,'veto','P0_VETO','M2']
        veto &= (int(row['delta_empty'])<0 and not any(int(row['lost_'+k]) for k in
                 ('short','long','peak_short','peak_long')) and all(
                 int(row['empty'])<int(table[mode,'veto',ref,'M2']['empty']) for ref in ('P0_HEIGHT','P0_WIDTH')))
        for policy in ('a0.1','points'):
            row = table[mode,policy,'J14','M2']
            kept = not any(int(row['lost_'+k]) for k in ('short','long','peak_short','peak_long'))
            ok = (kept and int(row['gain_peak_single'])>0 and float(row['delta_long_fraction'])>=0 and
                  float(row['delta_long_weighted'])>=0 and int(row['delta_fragments_long'])<=0)
            check('J14_'+mode+'_'+policy,ok)
            all_ok &= ok
    check('J14_ALL',all_ok)
    check('P0_VETO',veto)


def main():
    if (ROOT/'code').exists():
        checksums(ROOT)
    m = meta(ROOT/'manifest.json')
    cfg,arms = commitments(m)
    for field in ('aggregate_receipts','summary_documents'):
        for name,h in m[field].items():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            assert sha(ROOT/name)==h,name
    movement(ROOT)
    implementation(CODE,m['implementation'])
    for path,h in m['tables'].items():
        p = ROOT/path
        assert p.is_file() and not p.is_symlink() and sha(p)==h['sha256']
        assert scan(p)==h['rows'],path
    assert set(m['tables'])=={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*.csv*')}
    rank = ranking(cfg,arms)
    concordance(rank)
    marks = localization()
    table = alarm(m,marks)
    visibility(table,marks)
    sys.path.insert(0,str(CODE/'gpu'))
    import verify_gpu
    verify_gpu.verify(ROOT/'gpu')
    decisions(rank,table)
    print('NIGHT14 verified:',len(m['tables']),'tables, 22 × 350 native scores, 9 full suites,',
          '23 sources, 350 D0 window checks, 5 × 8750 batch marks')


if __name__=='__main__':
    main()
