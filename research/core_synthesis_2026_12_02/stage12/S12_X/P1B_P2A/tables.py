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

def keyed(file):
    data = rows(file)
    result = {(r['name'],r['layer'],r['arm'],r['case']):r for r in data}
    assert len(result)==len(data)
    return result


q = keyed('streams')
old = keyed('pairs')
assert len(q)==2880 and len(old)==2304
for key,row in old.items():
    assert all(q[key][k]==v for k,v in row.items())
assert len({r['original_sha'] for r in q.values()})==48
ties = []
for r in q.values():
    scores = list(map(float,r['scores'].split()))
    assert len(scores)==23 and (scores.index(max(scores))+1)*240==int(r['top'])
    a,b = int(r['a']),int(r['b'])
    hit = lambda t: t<b and t+240>a
    assert int(r['hit'])==hit(int(r['top']))
    alerts = [t*240 for t,d in enumerate(scores,1) if d>float(r['threshold'])]
    assert len(alerts)==int(r['alerts'])
    assert str(alerts[0]+239 if alerts else '')==r['stream_first']
    assert int(r['timely'])==any(a<=s+239<b for s in alerts)
    maxima = [240*i for i,v in enumerate(scores,1) if v==max(scores)]
    if len(maxima)>1:
        ties.append((r,maxima))
    assert str(next((t+239 for t in alerts if hit(t)),''))==r['first']
lines.append('\n## P2a｜重疊窗告警與全流第一聲分列（第六次 §3.4）')
lines.append(f'\n最高分同分 {len(ties)}/2880。48 個原序 SHA 各異，去重與原分母相同。')
if ties:
    table('ID|層|臂|變體|同分起點|同段命中早/晚/最不利')
    for r,ts in ties:
        overlap = [int(t<int(r['b']) and t+240>int(r['a'])) for t in ts]
        put(r['name'],r['layer'],r['arm'],r['case'],ts,
            f'{overlap[0]}/{overlap[-1]}/{min(overlap)}')
arms = ['single','mean','bag','direct','reverse']
table('層|偏移|臂|N|非法首點/段|原/旋/抖|只中非法|token/重畫|曾及時/僅晚/無重疊報|首次重疊報延遲中位|正常超標%')
for layer in ['6','12']:
    for offset in ['all','0','53']:
        for arm in arms:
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
table('層|臂|全流第一聲 早/內/晚/無|曾及時|原/旋/抖至少一聲（各48）')
for layer in ['6','12']:
    for arm in arms:
        group = [r for (n,l,k,c),r in q.items() if l==layer and k==arm]
        counts = [0]*4
        bad = [r for r in group if r['case']=='illegal']
        assert len(bad)==48
        for r in bad:
            t = r['stream_first']
            counts[3 if not t else 0 if int(t)<int(r['a']) else 1 if int(t)<int(r['b']) else 2]+=1
        put(layer,arm,'/'.join(map(str,counts)),sum(int(r['timely']) for r in bad),
            '/'.join(str(sum(bool(r['stream_first']) for r in group if r['case']==c))
                     for c in negatives))

lines.append('\n## P1b｜等視圖步距探針（第六次 §3.3）')
meta = json.loads(Path('index6.json').read_text())
assert len(meta['records'])==40 and all(r['n']==77 for r in meta['records'])
assert len({r['input_sha'] for r in meta['records']})==20
assert all(len({r['input_sha'] for r in meta['records'] if r['name'].endswith('_'+name)})==1
           for name in {r['name'].split('_',2)[2] for r in meta['records']})
lines.append(f"\n新增 3080 張；lab 計時 {meta['seconds']:.1f} s，allocated 峰值 "
             f"{max(r['gpu'] for r in meta['records'])/2**30:.2f} GiB。每列均值各四條，Δ=S(共同間隔)−S(P)，突出度=S(P)−鄰格均值。")
spacing = rows('spacing')
assert len(spacing)==160
table('P|共同間隔|層|扣模板|固定 Δ|非等距 Δ|突出度 固定/非等距|能量比 固定/非等距|選中 P 固定/非等距|啟用 固定/非等距')
for period in [48,160,60,120,240]:
    for layer in ['6','12']:
        for sub in ['1','0']:
            values = []
            for layout in ['fixed','uneven']:
                group = [r for r in spacing if (int(r['p']),r['layer'],r['subtract'],r['layout'])
                         ==(period,layer,sub,layout)]
                assert len({r['name'] for r in group})==len(group)==4
                def avg(k):
                    return statistics.mean(float(r[k]) for r in group)
                values.append([f"{avg('at_common')-avg('at_p'):.7f}",
                               f"{avg('at_p')-(avg('left')+avg('right'))/2:.7f}",
                               f"{avg('energy'):.6f}",str(sum(int(r['lag'])==period for r in group)),
                               str(sum(int(r['active']) for r in group))])
            put(period,group[0]['common'],layer,sub,values[0][0],values[1][0],
                *('/'.join(pair) for pair in list(zip(*values))[1:]))
text = '\n'.join(lines)+'\n'
if '--check' in sys.argv:
    assert text==Path('TABLES.md').read_text()
else:
    Path('TABLES.md').write_text(text)
