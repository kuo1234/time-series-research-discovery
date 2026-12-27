"""Anonymous P2 tables only: python3 -IB marks/verify_marks.py marks_pub."""
import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys


PANELS = dict(U350=350,U279=279,OTHER71=71,OMIT30=320,CLEAN16=16)
TARGETS = {('context.5','old_ink3'):262, ('context.5','S_g2_r0'):248,
           ('group.5','old_ink3'):259, ('group.5','S_g2_r0'):264}
REQUIRED = {'panel','arm','reference','mode','policy','n','status'}
PRIMARY = ('U350','context.5','ink_g3_r0','ink_g3_r5')
SIZES = ('single','short2','long')
GROUPS = ('new','outside','d0_added','inside_fix','exact')
KINDS = ('context','group','single','m2')
BATCH = {'fixed','n_0','peaks_0','peaks_3','strict_3'}


def require(ok, message):
    if not ok:
        raise ValueError('P2: '+message)


def rows(directory, name):
    path = Path(directory)/(name+'.csv')
    compressed = path.with_suffix('.csv.gz')
    require(path.is_file() != compressed.is_file(),name+' absent or ambiguous')
    source = path if path.is_file() else compressed
    require(not source.is_symlink(),'symlink')
    with (open if source == path else gzip.open)(source,'rt',encoding='utf-8',newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        require(REQUIRED <= set(fields) and len(fields) == len(set(fields)), name+' header')
        count = 0
        for row in reader:
            if row['mode'] != 'P2':
                continue
            require(None not in row and row['status'] in ('ok','undefined_denominator'),name+' status')
            require(all(row.get(k) not in (None,'','NA') for k in REQUIRED), name+' required')
            require(not any(row.get(k) not in (None,'','NA') for k in
                            ('key','source','filename','path','start','end','event_id','coordinate')),name+' identity')
            count += 1
            yield row
        require(count > 0,name+' empty')


def key(r):
    return r['panel'],r['policy'],r['arm']


def check_ratio(value,num,den):
    require((value == 'NA' if not den else math.isclose(float(value),num/den,abs_tol=1e-10)),
            'weighted ratio')


def plans(clean):
    grid = {f'{signal}_g{gap}_r{reserve}' for signal in ('ink','S','U')
            for gap in (2,3) for reserve in (0,2,5)} | {'old_ink3'}
    for kind in KINDS:
        for k in (1,3,5):
            for arm in grid | ({'shift','even'} if k == 5 else set()):
                yield f'{kind}.{k}',arm
    matched = {'S','U','mix','ink','fine'}
    for policy,arms in [('matched',matched),('outside',matched | {'U_neg','U_low'}),
                        ('ranked',{'strong','weak','mix'}),('dynamic',{'dynamic','calibrated','U','mix'}),
                        ('refusal',{'0.995','0.997','0.999','0.9995','0.9999'}),
                        ('batch',set() if clean else BATCH)]:
        for arm in arms:
            yield policy,arm
    for det in ('dynamic','calibrated'):
        for ref in ('U','mix'):
            for arm in (det,ref):
                yield f'equal.{det}.{ref}',arm


def _verify(directory,panels,targets,draws,sources):
    history = {}
    for row in rows(directory,'preflight'):
        idx = key(row)[1:]
        require(idx not in history and row['panel'] == 'U350' and int(row['n']) == panels['U350']
                and row['metric'] == 'new_single' and int(row['value']) == int(row['expected']), 'preflight')
        history[idx] = int(row['value'])
    require(history == targets, 'NIGHT13 regression')
    expected = {(panel,*pair) for panel in panels if panel != 'CLEAN16' for pair in plans(False)}
    marks = {}
    for row in rows(directory,'marks'):
        idx = key(row)
        require(idx in expected and idx not in marks and int(row['n']) == panels[idx[0]],'marks coverage')
        m = marks[idx] = {k:int(v) for k,v in row.items() if v and v.isdecimal()}
        require(m['sent'] == m['normal']+m['repeats']+m['old_events']+m['new_total']
                and m['sent']+m['unused'] == m['cap'] and m['near2'] == m['projected_single5']
                and m['old_long_lost'] == 0 and m['old_long_kept'] == m['d0_long'], 'charge or D0')
        for group in GROUPS:
            require(m[group+'_total'] == sum(m[group+'_'+g] for g in SIZES), 'event totals')
        for g in SIZES:
            require(m['new_'+g] <= m['outside_'+g] <= m['exact_'+g]
                    and m['d0_added_'+g] == m['inside_fix_'+g]+m['outside_'+g]
                    and m['d0_plus_'+g] == m['d0_'+g]+m['d0_added_'+g] and not m['d0_lost_'+g],
                    'event partition')
        require(m['remaining'] == m['events_single']-m['seen_single']
                and m['missing'] == m['events_single']-m['covered_single']
                and m['repeated_d0'] <= m['inside'] and m['exact_total']+m['normal']+m['repeats'] == m['sent'],
                'missed denominator')
        if idx[0] == 'U350' and idx[1:] in targets:
            require(m['new_single'] == targets[idx[1:]], 'window replay')
        if idx[0] == 'U350' and panels['U350'] == 350:
            require((m['points'],m['events_total'],m['centers'],m['d0_single'],m['d0_long'],m['missing'])
                    == (18160361,16308,5551,72,619,10224),'baseline')
    require(set(marks) == expected,'missing marks')
    for policy,arm in plans(False):
        all_rows, left, right = (marks[p,policy,arm] for p in ('U350','U279','OTHER71'))
        require(all(all_rows[k] == left[k]+right[k] for k in
                    ('sent','normal','new_single','new_total','remaining','missing','repeats')), 'panel sum')
    seen = set()
    for row in rows(directory,'budget'):
        idx = key(row)
        m = marks[idx]
        require(idx not in seen and all(int(row[k]) == m[k] for k in
                ('n','cap','sent','normal','zero_files','fill','new_single','new_total')), 'budget')
        seen.add(idx)
        require(int(row['active'])+m['zero_files'] == m['n'] and m['fill'] <= m['sent']
                and m['fill_normal']+m['fill_single'] <= m['fill'], 'delivery')
        check_ratio(row['per100_single'],100*m['new_single'],m['sent'])
        check_ratio(row['max_share'],int(row['max_sent']),m['sent'])
        check_ratio(row['top10_share'],int(row['top10_sent']),m['sent'])
        check_ratio(row['refusal'],m['zero_files'],m['n'])
        if idx[1] == 'batch':
            require(m['unused'] == 0 and m['sent'] <= int(row['capacity']), 'batch capacity')
        if idx[1] == 'outside' and (idx[0],'matched',idx[2]) in marks:
            matched = marks[idx[0],'matched',idx[2]]
            for field in ('sent','normal','new_single','new_total','repeats'):
                require(m[field] == matched[field]+int(row['extra_'+field]),'matched suffix')
    require(seen == expected,'missing budget')
    totals = {marks['U350','batch',arm]['sent'] for arm in BATCH}
    require(len(totals) == 1 and max(totals) <= 25*panels['U350'],'batch equality')
    seen = set()
    for row in rows(directory,'capacity'):
        idx = key(row)
        m = marks[idx]
        require(idx not in seen and int(row['n']) == m['n'] and int(row['sent']) == m['sent'],'capacity')
        seen.add(idx)
        chain = [int(row[k]) for k in ('free','eligible','gated','spaced','actual')]
        require(chain == sorted(chain,reverse=True) and chain[-1] == m['outside_single']
                and chain[-1] <= int(row['survivor_cap']) <= int(row['pooled_survivor'])
                and int(row['pooled_free']) == min(m['sent'],m['missing']), 'capacity bound')
        if idx[1].split('.')[0] in KINDS:
            require(int(row['visible']) <= int(row['window_oracle'])
                    and int(row['spaced']) <= int(row['pooled']),'window capacity')
    require(seen == expected,'missing capacity')
    clean = set()
    for row in rows(directory,'clean'):
        idx = key(row)
        require(idx not in clean and idx[0] == 'CLEAN16' and int(row['n']) == panels['CLEAN16']
                and int(row['sent']) == int(row['normal']) == int(row['added_marks'])
                and int(row['active'])+int(row['zero_files']) == int(row['n']), 'clean')
        clean.add(idx)
    require(clean == {('CLEAN16',*p) for p in plans(True)},'missing clean')
    grid,slots = defaultdict(Counter),set()
    for row in rows(directory,'window_grid'):
        idx = key(row)
        slot = int(row['slot'])
        require((idx,slot) not in slots and int(row['n']) == marks[idx]['n']
                and 1 <= slot <= int(idx[1].split('.')[1]),'window slot')
        slots.add((idx,slot))
        require(int(row['window_points']) == 61*int(row['windows']) and int(row['window_overlap']) == 0
                and int(row['dense_all'])+int(row['dense_zero']) <= int(row['dense_windows']), 'window geometry')
        for k in ('windows','sent','hit','visible'):
            require(sum(int(row[g+'_'+k]) for g in ('dense','isolated','none')) == int(row[k]), 'density')
            grid[idx][k] += int(row[k])
    for idx,m in marks.items():
        if idx[1].split('.')[0] in KINDS:
            require(grid[idx]['windows']*5 == grid[idx]['sent'] == m['sent']
                    and grid[idx]['hit'] == m['new_single'], 'aggregate window charges')
    pairs = set()
    for row in rows(directory,'mark_pairs'):
        panel,policy,arm = key(row)
        pair = (panel,policy,arm,row['reference'])
        a,b = marks[panel,policy,arm], marks[panel,policy,row['reference']]
        require(pair not in pairs and int(row['n']) == a['n'] and int(row['old_long_lost']) == 0,'pair')
        pairs.add(pair)
        for field in ('sent','normal','repeats','zero_files','normal5','normal61'):
            require(a[field]-b[field] == int(row[field+'_delta']), 'paired cost')
        if policy.split('.')[0] in KINDS or policy == 'matched' or policy.startswith('equal.'):
            require(not int(row['unequal_files']) and a['sent'] == b['sent'], 'paired quota')
        if policy.split('.')[0] in KINDS:
            for field in ('dense_all','dense_zero'):
                require(int(row[field+'_gain'])-int(row[field+'_lost']) == a[field]-b[field], 'dense windows')
            for change in ('gain','lost'):
                require(int(row['dense_'+change])+int(row['isolated_'+change])
                        == int(row['new_single_'+change]), 'density churn')
        if policy == 'outside' and (panel,'matched',arm) in marks:
            for field,extra in [('new_single','single_net'),('new_total','total_net'),
                                ('sent','sent_delta'),('normal','normal_delta')]:
                require(int(row['extra_'+extra]) == a['extra_'+field]-b['extra_'+field],'incremental cost')
        for group in GROUPS:
            for size in (*SIZES,'total'):
                k = group+'_'+size
                baseline,kept,after,gain,lost,net,worst = [int(row[k+'_'+s]) for s in
                    ('before','kept','after','gain','lost','net','max_loss')]
                require(0 <= worst <= lost and gain >= 0 and kept >= 0 and
                        b[k] == baseline == kept+lost and a[k] == after == kept+gain and net == gain-lost,
                        'gross events')
        if pair == PRIMARY:
            passed = int(row['new_single_net']) > 0 and int(row['normal_delta']) <= 0 and int(row['new_total_net']) >= 0
            require(row['decision'] == ('PASS' if passed else 'FAIL'),'P2 decision')
    required = {PRIMARY,*(('U350','batch',a,'fixed') for a in BATCH-{'fixed'}),
                ('U350','matched','mix','ink'),('U350','matched','mix','S')}
    require(required <= pairs,'missing pair')
    check_inference(directory,marks,pairs,required,draws,sources)


def check_inference(directory, marks, pairs, required, draws, sources):
    def signature(row):
        return (*key(row),row['reference'],row['allocation'],row['metric'])
    def rates(row):
        scale = 100 if row['metric'] == 'per100_single' else 1
        for prefix,field in (('','absolute'),('reference_','reference_mean')):
            check_ratio(row[field],scale*int(row[prefix+'numerator']),int(row[prefix+'denominator']))
        if 'NA' in (row['absolute'],row['reference_mean']):
            require(row['delta'] == 'NA' and row['status'] == 'undefined_denominator', 'undefined')
        else:
            check_ratio(row['delta'],float(row['absolute'])-float(row['reference_mean']),1)
    ci = {}
    for row in rows(directory,'source_ci'):
        sig = signature(row)
        m = marks[key(row)]
        require(sig not in ci and sig[:4] in pairs and int(row['n']) == m['n']
                and int(row['draws']) == draws and 0 <= int(row['valid_draws']) <= draws, 'CI draws')
        if sig[0] == 'U350':
            require(int(row['sources']) == sources,'clusters')
        for prefix,field in (('file','n'),('source','sources')):
            require(sum(int(row[prefix+'_'+s]) for s in ('positive','negative','zero','undefined'))
                    == int(row[field]), 'signs')
        rates(row)
        if sig[-1] in m:
            require(int(row['numerator']) == m[sig[-1]] and int(row['denominator']) == m['n'], 'CI reconstruction')
        if int(row['valid_draws']):
            require(float(row['low']) <= float(row['high']), 'CI endpoints')
        ci[sig] = row
    for pair in required:
        for method in (('fixed_quota','reallocated') if pair[1] == 'batch' else ('paired',)):
            for metric in ('new_single','normal','sent','new_total','recall_single','per100_single'):
                require((*pair,method,metric) in ci,'missing paired CI')
    ranks, tail = defaultdict(set),defaultdict(list)
    for row in rows(directory,'leave_out'):
        sig = signature(row)
        rank = row['omitted_rank']
        require(rank not in ranks[sig] and 0 <= int(row['n']) <= int(ci[sig]['n']), 'leave out')
        ranks[sig].add(rank)
        rates(row)
    for row in rows(directory,'tail'):
        sig = signature(row)
        require(sig in ci and int(row['worst_rank']) == len(tail[sig])+1, 'tail rank')
        cost = row['metric'] in ('normal','normal5','normal61','normal_per_single','repeats','sent','fill','zero_files')
        require(row['adverse'] == ('higher' if cost else 'lower'), 'tail direction')
        tail[sig].append(float(row['delta'])*(-1 if cost else 1))
    for sig,row in ci.items():
        require(ranks[sig] == {'top_two_positive',*map(str,range(1,int(row['sources'])+1))}, 'leave coverage')
        require(tail[sig] == sorted(tail[sig]) and len(tail[sig]) ==
                min(10,int(row['n'])-int(row['file_undefined'])), 'worst ten')


def verify(directory):
    _verify(directory,PANELS,TARGETS,10000,23)


if __name__ == '__main__':
    verify(sys.argv[1])
    print('P2 verified')
