"""Rebuild from CSV only, standard library, no writes in check mode."""
import csv
import json
import random
import sys
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean, median, quantiles


def read(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))


def groups(data,key):
    d = defaultdict(list)
    for r in data:
        d[r[key]].append(r)
    return d


def estimate(data,unit):
    n = Counter(r[unit] for r in data)
    blocks = []
    for block in groups(data,'group').values():
        w = [1/n[r[unit]] for r in block]
        b,a = [sum(t*int(r[key])/int(r['events']) for t,r in zip(w,block))
               for key in ('base','rule')]
        blocks.append((b,a,sum(w)))
    b,a,w = map(sum,zip(*blocks))
    rng = random.Random(81218)
    diffs = []
    for _ in range(10000):
        x,y,z = map(sum,zip(*rng.choices(blocks,k=len(blocks))))
        diffs.append(100*(y-x)/z)
    q = quantiles(diffs,n=1000,method='inclusive')
    return f'{100*b/w:.2f}|{100*a/w:.2f}|{100*(a-b)/w:+.2f} [{q[24]:+.2f}, {q[974]:+.2f}]'


def macro(data,key,unit):
    return 100*mean(mean(int(r[key])/int(r['events']) for r in g)
                    for g in groups(data,unit).values())


def build():
    folds = read('folds')
    series = {r['id']:r for r in read('series')}
    events = groups(read('events'),'id')
    assert len(folds)==len(groups(folds,'id')) in (450,559)
    assert all(len(groups(g,'group'))==1 for g in groups(folds,'sha').values())
    assert set(series)=={r['id'] for r in folds if r['K']=='1'}
    for r in folds:
        assert int(r['base'])+int(r['gain'])-int(r['loss'])==int(r['rule'])
        for arm in ('base','rule'):
            st = sorted(json.loads(r[arm+'_starts']))
            assert len(st)==int(r['K']) and all(b-a>=120 for a,b in zip(st,st[1:]))
            assert all((t-int(r['cut']))%60==0 and int(r['cut'])<=t<=int(r['T'])//60*60-240 for t in st)
            assert r[arm+'_min']==r[arm]==r[arm+'_late']==r[arm+'_max']
        if r['K']=='1':
            d = series[r['id']]
            ev = events[r['id']]
            assert len(ev)==int(r['events']) and r['base']==d['hits']
            for arm in ('base','rule'):
                t, = json.loads(r[arm+'_starts'])
                assert sum(t<int(e['b']) and t+240>int(e['a']) for e in ev)==int(r[arm])
            assert min((int(e['rank']) for e in ev if e['rank']), default=0)==int(d['first_rank'] or 0)
    e0 = [r for r in series.values() if r['pool']=='E0' and int(r['events'])]
    assert [len(e0),*(sum(int(r[k]) for r in e0) for k in ('events','hits','ceiling'))]==[126,1235,211,258]
    assert [round(macro(e0,k,'group'),2) for k in ('hits','ceiling')]==[72.05,80.54]
    text = ['# 已曝光資料上的探索｜'+('E0 暫表，合併主讀數待驗收' if len(folds)==450 else 'E0＋E1'),
            '', '有事件 ID。各列從左至右為 ID／SHA／組數、召回 %、差 pp（組重抽 95%）。同 SHA 切點先平均。','',
            '|K|版本|樣本|B0|修正|差|','|---|---|---|---|---|---|']
    burden = []
    for one in (True,False):
        label = '1' if one else '≥2'
        allrows = [r for r in folds if (r['K']=='1')==one]
        d = [r for r in allrows if int(r['events'])]
        views = [('組','group',d),('ID','id',d),('SHA','sha',d),
                 ('去 g2','group',[r for r in d if r['group']!='G7f61bb3c10e6'])]
        for key in ('pool','stratum'):
            for name,g in sorted(groups(d,key).items()):
                views.append((name,'group',g))
        for name,unit,g in views:
            size = '/'.join(str(len(groups(g,k))) for k in ('id','sha','group'))
            text.append(f'|{label}|{name}|{size}|{estimate(g,unit)}|')
        for name,g in [('全部',allrows),*sorted(groups(allrows,'pool').items())]:
            sums = [sum(int(r[k]) for r in g) for k in ('base_normal','rule_normal','gain','loss')]
            changed = sum(json.loads(r['base_starts'])[0]!=json.loads(r['rule_starts'])[0] for r in g)
            sha = [sum(mean(int(r[k]) for r in z) for z in groups(g,'sha').values()) for k in ('gain','loss')]
            burden.append(f'|{label}|{name}|{changed}|{sums[0]}→{sums[1]}|{sums[2]}/{sums[3]}|{sha[0]:.2f}/{sha[1]:.2f}|')
    text += ['','含無事件 ID；救／失按事件，SHA 欄為各輸入的切點均值加總。','',
             '|K|池|換首席 ID|全正常窗|救／失|SHA 救／失|','|---|---|---|---|---|---|',*burden,
             '','## K=1 診斷','',
             '只計可增加命中數的 ID。最後一欄按各池所有有事件來源組分攤；可見是全漏的子集。','',
             '|池|類型|ID/SHA/組|最多再中件數|組等權空間 pp|','|---|---|---|---|---|']
    for pool,p in sorted(groups([d for d in series.values() if int(d['events'])],'pool').items()):
        block = groups(p,'group')
        gap = [r for r in p if int(r['hits'])<int(r['ceiling'])]
        blank = [r for r in gap if r['hits']=='0']
        visible = [r for r in blank if any(e['rank'] and e['visible'] for e in events[r['id']])]
        if pool=='E0':
            assert len(groups(visible,'group'))==4
        for label,g in [('全漏',blank),('其中可見',visible),('已有命中',[r for r in gap if int(r['hits'])])]:
            sizes = '/'.join(str(len(groups(g,k))) for k in ('id','sha','group'))
            count = sum(int(r['ceiling'])-int(r['hits']) for r in g)
            room = sum((int(r['ceiling'])-int(r['hits']))/int(r['events'])/len(block[r['group']]) for r in g)
            text.append(f'|{pool}|{label}|{sizes}|{count}|{100*room/len(block):.3f}|')
    text += ['',
             '以事件為單位；名次與正常峰中位數只看可達漏件；可見限首席全正常且事件可達。召回先在 ID 內平均，再按指定單位平均。','',
             '|範圍|ID/SHA|件|B0 中|可達漏|名次/峰|可見件|召回 ID/SHA/組 %|','|---|---|---|---|---|---|---|---|']
    flat = []
    for sid,ev in events.items():
        for e in ev:
            n = int(e['length'])
            flat.append(dict(series[sid],**e,band='1' if n==1 else '2–60' if n<=60 else '61–240' if n<=240 else '>240'))
    for name,g in [('全部',flat),('去 g2',[r for r in flat if r['group']!='G7f61bb3c10e6']),
                   *((k+': '+name,z) for k in ('pool','stratum','family','band') for name,z in sorted(groups(flat,k).items()))]:
        ids = [dict(z[0],events=len(z),hits=sum(int(r['hit']) for r in z)) for z in groups(g,'id').values()]
        miss = [r for r in g if not int(r['hit']) and r['rank']]
        med = '/'.join(str(median(int(r[k]) for r in miss)) for k in ('rank','normal_peaks')) if miss else '—'
        vis = sum(bool(r['visible']) and r['hits']=='0' for r in miss)
        recall = '/'.join(f'{macro(ids,"hits",u):.2f}' for u in ('id','sha','group'))
        text.append(f"|{name}|{len(ids)}/{len(groups(g,'sha'))}|{len(g)}|{sum(r['hits'] for r in ids)}|{len(miss)}|{med}|{vis}|{recall}|")
    text += ['','### B0 首席全正常的有事件 ID','',
             '各流名次對應同一 B0 窗，順序 B0、L6、末層 OM、L6 OM。右欄為 L6 全域峰位置及候選均值差／容許差。','',
             '|池|ID|事件 [a,b)|B0 首席|四流名次|正常峰|可見流|L6 峰；差／限|','|---|---|---|---|---|---|---|---|']
    for r in folds:
        if r['K']=='1' and r['base']=='0':
            for e in events[r['id']]:
                ranks = '/'.join(str((json.loads(e[k])[0] or ['—'])[0]) for k in ('L12_B0','L6_B0','L12_OM-PERM','L6_OM-PERM'))
                text.append(f"|{r['pool']}|{r['id'].split('_')[0]}|{e['a']}:{e['b']}|{series[r['id']]['top']}|{ranks}|{e['normal_peaks'] if e['rank'] else '—'}|{e['visible']}|{r['peak']}; {float(r['gap']):.6f}/{float(r['margin']):.6f}|")
    return '\n'.join(text)+'\n'


if __name__=='__main__':
    content = build()
    path = Path('tables.md')
    if sys.argv[1:]==['--check']:
        if content!=path.read_text():
            raise SystemExit('tables differ')
        print('TABLES_MATCH')
    elif len(sys.argv)==1:
        path.write_text(content)
    else:
        raise SystemExit('usage: tables.py [--check]')
