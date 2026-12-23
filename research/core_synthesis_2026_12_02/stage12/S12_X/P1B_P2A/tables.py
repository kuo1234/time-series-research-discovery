"""Run beside the CSVs. No NumPy or model required."""
import csv, hashlib, json, math, statistics, sys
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
def validation7():
    seeds = ('70131','70247','70369')
    periods = (16,55,83,97,130,191,253,317,401,480)
    grid = range(32,601,4)
    index = json.loads(Path('index7.json').read_text())
    assert hashlib.sha256(Path('validation7.csv').read_bytes()).hexdigest()==index['csv']
    assert set(index['starts'])==set(seeds)
    assert len({tuple(s) for s in index['starts'].values()})==3
    for s in index['starts'].values():
        assert len(s)==77 and s[0]==0 and s[-1]==4560
        assert all(x%4==0 and abs(x-60*j)<=24 for j,x in enumerate(s))
    data = rows('validation7')
    keyed7 = {(int(r['i']),r['seed']):r for r in data}
    assert len(data)==len(keyed7)==264
    assert len({r['input_sha'] for r in data})==88
    ties = []
    for i in range(88):
        group = [keyed7[i,k] for k in seeds]
        assert len({r['input_sha'] for r in group})==1
        kind = 'stable' if i<40 else 'speed' if i<48 else 'white' if i<68 else 'walk'
        for r in group:
            assert r['kind']==kind and r['key']==f"v7_{i:02}_{r['seed']}"
            if i<48:
                target = (periods+(97,191))[i//4]
                assert int(r['p'])==target
                assert float(r['phase'])==(.13,.61)[i%4//2]
                assert float(r['harmonic'])==(.25,2)[i%2]
            else:
                assert not r['p']
            lag = int(r['full'])
            enabled = True
            for part in ('full','left','right'):
                assert int(r[part]) in grid and math.isfinite(float(r[part+'_sim']))
                enabled &= float(r[part+'_sim'])>=.25 and abs(int(r[part])-lag)<=max(8,.1*lag)
                maxima = list(map(int,r[part+'_maxima'].split()))
                assert maxima and all(h in grid for h in maxima)
                if len(maxima)>1:
                    ties.append((r['key'],part,maxima))
            assert int(r['active'])==enabled

    def selected(i,seed):
        r = keyed7[i,seed]
        return int(r['full']) if int(r['active']) else None

    def near(h,p):
        return h is not None and abs(h-p)*10<=p

    def hit(i,seed):
        return near(selected(i,seed),periods[i//4])

    def triple(numbers):
        return '/'.join(map(str,numbers))

    lines.append('\n## 第七次 §5｜三張新起點表，末層扣模板')
    lines.append(f"\n88 份不同輸入 SHA × 3 張表 × 77 窗；{len(data)*77} 張圖，"
                 f"各批合計 {sum(float(r['seconds']) for r in data):.1f} 秒，"
                 f"GPU allocated 峰值 {index['gpu']/2**30:.2f} GiB，RSS {index['rss']/2**20:.2f} GiB。"
                 f"三段曲線最高同分 {len(ties)}/{len(data)*3}。")
    for key,part,values in ties:
        lines.append(f'\n{key} {part} 最高分並列 {values}。')
    table('起點種子|穩定啟用/40|開且正確/40|範圍內/36|格外/32|白噪開/20|漫步開/20|通過')
    for seed in seeds:
        n = sum(hit(i,seed) for i in range(40))
        white,walk = [sum(selected(i,seed) is not None for i in range(a,a+20)) for a in (48,68)]
        put(seed,sum(selected(i,seed) is not None for i in range(40)),n,
            sum(hit(i,seed) for i in range(4,40)),sum(hit(i,seed) for i in range(4,36)),
            white,walk,'是' if n>=32 and white<=1 and walk<=1 else '否')
    lines.append('\n下表斜線依序為 70131、70247、70369，每格各 4 條。最近格含等距兩點；'
                 'P16 最近候選為 32，仍超出 ±10%。最後一欄按輸入 SHA 計。')
    table('P|±10% 點數|最近格|開|開且精確|開且最近格|開且±10%|三表均開且±10%')
    for j,p0 in enumerate(periods):
        ids = range(4*j,4*j+4)
        error = min(abs(h-p0) for h in grid)
        closest = [h for h in grid if abs(h-p0)==error]
        metrics = []
        for test in (lambda h:h is not None,lambda h:h==p0,lambda h:h in closest,
                     lambda h:near(h,p0)):
            metrics.append(triple(sum(test(selected(i,k)) for i in ids) for k in seeds))
        put(p0,f'{p0/10:.1f}',triple(closest),*metrics,sum(all(hit(i,k) for k in seeds) for i in ids))
    table('範圍|輸入數|精確不可表示|±10% 不可表示|三表均開且正確|至少一表開且正確')
    for label,ids in [('全體',range(40)),('範圍內',range(4,40)),('格外',range(4,36))]:
        ps = [periods[i//4] for i in ids]
        put(label,len(ids),f'{sum(p0 not in grid for p0 in ps)/len(ids):.1%}',
            f'{sum(not any(near(h,p0) for h in grid) for p0 in ps)/len(ids):.1%}',
            sum(all(hit(i,k) for k in seeds) for i in ids),sum(any(hit(i,k) for k in seeds) for i in ids))
    table('起點種子|格外開且最近格/32|格外開且±10%/32')
    for seed in seeds:
        closest = 0
        for i in range(4,36):
            h, p = selected(i,seed), periods[i//4]
            closest += h is not None and abs(h-p)==min(abs(x-p) for x in grid)
        put(seed,closest,sum(hit(i,seed) for i in range(4,36)))
    table('起點種子|變速 P 前→後|全段開/4|左半±10%|右半±10%|兩半都中')
    for seed in seeds:
        for a,p0 in [(40,97),(44,191)]:
            block = [keyed7[i,seed] for i in range(a,a+4)]
            left = [near(int(r['left']),p0) for r in block]
            right = [near(int(r['right']),1.3*p0) for r in block]
            put(seed,f'{p0}→{1.3*p0:.1f}',sum(int(r['active']) for r in block),
                sum(left),sum(right),sum(x and y for x,y in zip(left,right)))
    table('跨表啟用次數（按 SHA）|0|1|2|3')
    for name,ids in [('穩定',range(40)),('變速',range(40,48)),('白噪',range(48,68)),('漫步',range(68,88))]:
        numbers = [sum(selected(i,k) is not None for k in seeds) for i in ids]
        put(name,*(numbers.count(n) for n in range(4)))
    table('起點種子|穩定關閉|開但錯|其中半倍|其中雙倍|漫步開啟的 lag（次數）')
    for seed in seeds:
        wrong = [(selected(i,seed),periods[i//4]) for i in range(40)
                 if selected(i,seed) is not None and not hit(i,seed)]
        walk = [selected(i,seed) for i in range(68,88)]
        put(seed,sum(selected(i,seed) is None for i in range(40)),len(wrong),
            sum(near(h,p0/2) for h,p0 in wrong),sum(near(h,p0*2) for h,p0 in wrong),
            '、'.join(f'{h} ({walk.count(h)})' for h in grid if h in walk) or '—')


    lines.append('\n## 第八次｜事後診斷，不改判')
    assert hashlib.sha256(Path('curves8.csv').read_bytes()).hexdigest() == (
        'e5c4207155367b648f8169fc407a7017f02478a941d53ca6013a335074862828')
    raw = rows('curves8')
    curves = {(r['key'],r['part']):r for r in raw}
    assert len(raw)==len(curves)==3*len(data)

    def diagnostic(r):
        peaks = []
        for part in ('full','left','right'):
            row = curves[r['key'],part]
            assert row['sha']==r['sha']
            values = list(map(float,row['curve'].split()))
            assert len(values)==149 and all(map(math.isfinite,values))
            if part=='full':
                decreasing = all(a>b for a,b in zip(values[:6],values[1:7]))
            c = dict(zip(grid,values[6:]))
            top = max(c.values())
            assert [h for h in grid if c[h]==top]==list(map(int,r[part+'_maxima'].split()))
            assert c[int(r[part])]==float(r[part+'_sim'])
            if r['kind']=='walk':
                assert r[part]==r[part+'_maxima']=='32' and r['active']=='1'
            local = [h for h in grid[1:-1] if c[h-4]<=c[h]>=c[h+4]]
            if local:
                best = max(c[h] for h in local)
                h = next(h for h in local if c[h]>=best-.05)
                peaks.append((h,c[h]))
        lag = None
        if len(peaks)==3:
            full = peaks[0][0]
            if all(v>=.25 and abs(h-full)<=max(8,.1*full) for h,v in peaks):
                lag = full
        return lag,decreasing

    table('起點種子|漫步三段唯一最高皆 32/20|漫步全段 8–32 嚴格遞減/20|內部峰漫步開/20|內部峰白噪開/20|內部峰穩定開且±10%/40|失敗 P')
    for seed in seeds:
        diag = [diagnostic(keyed7[i,seed]) for i in range(88)]
        failed = [periods[i//4] for i in range(40) if not near(diag[i][0],periods[i//4])]
        put(seed,len(diag[68:]),sum(d for h,d in diag[68:]),
            sum(h is not None for h,d in diag[68:]),sum(h is not None for h,d in diag[48:68]),
            40-len(failed),triple(sorted(set(failed))))


validation7()
text = '\n'.join(lines)+'\n'
if '--check' in sys.argv:
    assert text==Path('TABLES.md').read_text()
else:
    Path('TABLES.md').write_text(text)
