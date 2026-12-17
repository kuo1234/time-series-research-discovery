"""Run beside the CSVs. No NumPy or model required."""
import csv, json, statistics, sys
from pathlib import Path


def rows(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))


def median(values):
    return f'{statistics.median(values):.3f}' if values else '—'


def table(header):
    lines.extend(['',header,'|'.join(['---']*len(header.split('|')))])


def put(*args):
    lines.append('|'.join(map(str,args)))


lines = ['# P1b / P2a｜逐臂重建']
records = json.loads(Path('index.json').read_text())['records']
assert len(records)==len({r['name'] for r in records})==98
lines.append(f"\n編碼 {sum(r['n'] for r in records)} 張，分批合計 "
             f"{sum(r['seconds'] for r in records):.1f} s，峰值 allocated "
             f"{max(r['gpu'] for r in records)/2**30:.2f} GiB、RSS "
             f"{max(r['rss'] for r in records)/2**20:.2f} GiB。")
p = {(r['name'],r['layer'],r['arm']):r for r in rows('periods')}
assert len(p)==700
table('層|臂|穩定啟用/40|正確|半|雙|相對誤差中位|負例/4|變速/2|有效格均值|主啟用換峰|主啟用轉關')
for layer in ['6','12']:
    main = [n for n,l,a in p if l==layer and a=='main' and p[n,l,a]['ratio']]
    for arm in ['main','shift','odd','disjoint','position','shuffle','template']:
        subset = [v for (n,l,a),v in p.items() if l==layer and a==arm]
        ratios = [float(r['ratio']) for r in subset if r['ratio']]
        def active(kinds):
            return sum(int(r['active']) for r in subset if r['name'].startswith(kinds))
        def near(target):
            return sum(abs(x/target-1)<=.10000001 for x in ratios)
        changed = off = 0
        for n in main:
            h = int(p[n,layer,'main']['lag'])
            cur = p[n,layer,arm]
            changed += abs(int(cur['lag'])-h)>max(8,.1*h)
            off += cur['active']=='0'
        put(layer,arm,len(ratios),near(1),near(.5),near(2),median([abs(x-1) for x in ratios]),
            active(('white','walk')),active('speed'),
            round(statistics.mean(float(r['effective']) for r in subset),3),changed,off)

table('層|P|主峰（＊ 啟用；base 0/1、harm 0/1）|失去|恢復後達標|達標延遲中位')
traces = rows('monitor')
events = {'6':[], '12':[]}
for (n,l,a),r in p.items():
    if a!='main' or not r['ratio']:
        continue
    seq = [(int(t['at']),float(t['sim'])) for t in traces if t['layer']==l and t['name']==n]
    th = float(r['peak'])/2
    lost = next((at for at,v in seq if at<6000 and v<th),'')
    delay = next((at-6000 for at,v in seq if lost and at>=6000 and v>=th),'')
    assert seq and str(lost)==r['lost'] and str(delay)==r['recovery']
    if lost:
        events[l].append(next((at-6000 for at,v in seq if at>lost and v>=th),None))
for layer in ['6','12']:
    for period in [16,48,60,97,120,160,191,240,317,480]:
        group = [p[f'{kind}_{period}_{s}',layer,'main'] for kind in ['base','harm'] for s in range(2)]
        delays = [int(r['recovery']) for r in group if r['recovery']]
        put(layer,period,' / '.join(r['lag']+('＊' if int(r['active']) else '') for r in group),
            sum(bool(r['lost']) for r in group),len(delays),median(delays))
table('層|失去|首次回升過早|準時或之後|未回升|非早回升延遲中位')
for layer,delays in events.items():
    early = [d for d in delays if d is not None and d<0]
    valid = [d for d in delays if d is not None and d>=0]
    put(layer,len(delays),len(early),len(valid),delays.count(None),median(valid))
table('E1 SHA 前12碼|層|左/右/全|啟用')
for (n,l,a),r in p.items():
    if n.startswith('real') and a=='main':
        put(n[7:19],l,'/'.join(r[k] for k in ['left','right','lag']),r['active'])

q = {(r['name'],r['layer'],r['arm'],r['case']):r for r in rows('pairs')}
assert len(q)==2304
for r in q.values():
    scores = list(map(float,r['scores'].split()))
    assert len(scores)==23 and (scores.index(max(scores))+1)*240==int(r['top'])
    a,b = int(r['a']),int(r['b'])
    hit = lambda t: t<b and t+240>a
    assert int(r['hit'])==hit(int(r['top']))
    alerts = [t*240 for t,d in enumerate(scores,1) if d>float(r['threshold'])]
    assert len(alerts)==int(r['alerts'])
    assert str(next((t+239 for t in alerts if hit(t)),''))==r['first']
table('層|偏移|臂|N|非法首點/段|原/旋/抖|只中非法|token/重畫|及時/晚/無|首報延遲中位|正常超標%')
for layer in ['6','12']:
    for offset in ['all','0','53']:
        for arm in ['single','bag','direct','reverse']:
            ids = [n for n,l,k,c in q if l==layer and arm==k and c=='illegal'
                   and (offset=='all' or n.split('_')[1]==offset)]
            def total(case,key='hit'):
                return sum(int(q[n,layer,arm,case][key]) for n in ids)
            negatives = ['original','rotate','jitter']
            clean = sum(int(q[n,layer,arm,'illegal']['hit']) and
                        all(not int(q[n,layer,arm,c]['hit']) for c in negatives) for n in ids)
            bad = [q[n,layer,arm,'illegal'] for n in ids]
            delays = [int(r['first'])-int(r['a']) for r in bad if r['first']]
            now = total('illegal','timely')
            put(layer,offset,arm,len(ids),f"{total('illegal','point')}/{total('illegal')}",
                '/'.join(str(total(c)) for c in negatives),clean,f"{total('token')}/{total('redraw')}",
                f'{now}/{len(delays)-now}/{len(ids)-len(delays)}',median(delays),
                round(100*sum(total(c,'alerts') for c in negatives)/(3*len(ids)*23),2))
table('層|偏移|只中非法 有向救/失/同中/同漏|旋轉 有向新增/消失|有向原/旋/抖超標數|各分母')
for layer in ['6','12']:
    for offset in ['0','53']:
        ids = sorted({n for n,l,k,c in q if n.split('_')[1]==offset})
        def hit(arm,case):
            return {n for n in ids if int(q[n,layer,arm,case]['hit'])}
        def only(arm):
            return hit(arm,'illegal').difference(*(hit(arm,c) for c in negatives))
        d,u = only('direct'),only('bag')
        dr,ur = hit('direct','rotate'),hit('bag','rotate')
        put(layer,offset,f'{len(d-u)}/{len(u-d)}/{len(d&u)}/{len(ids)-len(d|u)}',
            f'{len(dr-ur)}/{len(ur-dr)}',
            '/'.join(str(sum(int(q[n,layer,'direct',c]['alerts']) for n in ids)) for c in negatives),
            len(ids)*23)
text = '\n'.join(lines)+'\n'
if '--check' in sys.argv:
    assert text==Path('TABLES.md').read_text()
else:
    Path('TABLES.md').write_text(text)
