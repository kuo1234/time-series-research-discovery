"""Rebuild Markdown using only stdlib; --check reads but never writes."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import json
from pathlib import Path
from sample import sample

H = Path(__file__).resolve().parent
RAW = ['B0', 'L6', 'W6', 'W12', 'G120', 'G60']
ARMS = RAW[:4]+['B0max']+RAW[4:]+[f'{a}/{mode}' for a in
        ['C10', 'C20', 'G120', 'G60', 'B0+L6', 'B0+W6'] for mode in ['mean', 'max']]


def read(path):
    with (H/path).open() as f:
        return list(csv.DictReader(f))


def keyed(path, fields, expected):
    rows = read('out/'+path+'.csv')
    d = {tuple(r[k] for k in fields): r for r in rows}
    assert len(rows) == len(d) and set(d) == set(expected), path
    return d


def build():
    src = read('sample.csv')
    assert src == sample()
    cohort = {r['id'].split('::')[1][:3]: r for r in src}
    assert len(cohort) == len(src)
    ids = sorted(n for n, r in cohort.items() if r['control'] != 'control')
    waves = {n: r['input_sha256'] for n, r in cohort.items()}
    assert len(ids) == 20 and len({waves[n] for n in ids}) == 16
    r = keyed('rank', ['num', 'arm'], [(n,a) for n in cohort for a in ARMS])
    v = keyed('views', ['num', 'arm'], [(n,a) for n in cohort for a in RAW])
    pixels = keyed('pixels', ['num'], [(n,) for n in ids])
    style = keyed('style', ['num','width','style'], [(n,w,s) for n in ids
                  for w in ['240','120','60'] for s in ['native','thin','noAA']])
    for n in ids:
        for k in ['min_pixels','max_pixels','max_delta']:
            assert pixels[n,][k] == style[n,'240','native'][k]
    index = keyed('index', ['file'], [(f'traces/{s}-{w}.npz',)
                   for s in set(waves.values()) for w in [240, 120, 60]])
    detail = keyed('detail', ['num'], [(n,) for n in cohort])
    assert len({x['fp'] for x in index.values()}) == 1
    fp = json.loads(next(iter(index.values()))['fp'])
    for file in ['trace.py', 'sample.csv']:
        assert fp[file] == hashlib.sha256((H/file).read_bytes()).hexdigest()
    for x in [*index.values(), *detail.values()]:
        assert len(bytes.fromhex(x['sha'])) == 32
    for (n,a), x in r.items():
        assert x['K'] == cohort[n]['K'] and int(x['invalid']) == 0
        assert int(x['worst']) == 0 or int(x['worst']) >= max(int(x['post']), int(x['late']))
        assert (0 < int(x['post']) <= int(x['K'])) == (int(x['normal']) < int(x['K']))
        if a in RAW:
            col = v[n,a]
            assert abs(int(col['nn'])-int(col['view'])) >= int(col['width'])
            assert int(col['legal']) >= 3
    for n in '080 081 188 189 400 496'.split():
        for tag in ['K', 'event', 'view', 'delta']:
            assert (H/f'out/{n}_{tag}.png').read_bytes().startswith(b'\x89PNG')

    def hit(n, a, field='post'):
        return 0 < int(r[n,a][field]) <= int(cohort[n]['K'])

    def counts(pred):
        good = {n for n in ids if pred(n)}
        yes = {waves[n] for n in good}
        no = {waves[n] for n in ids if n not in good}
        return f'{len(good)}/{len(yes)}/{len(yes-no)}'

    diff = max(float(r[n,'B0']['store_delta']) for n in cohort)
    lines = ['# SINGLE｜離線診斷', '',
             f'最大 B0 逐點差（含對照）{diff:.8g}。每格三數：ID / SHA 任一切點 / SHA 全切點（20/16/16）。',
             '補失要求該切點同時符合兩臂條件；正常窗為 20 ID 加總及同 SHA 切點平均後加總。', '',
             '|臂|取早|取晚|最不利|對 B0 補|對 B0 失|同分 ID/SHA 任一/全|正常窗 ID/SHA|',
             '|---|---|---|---|---|---|---|---|']
    for a in ARMS:
        cells = [counts(lambda n: hit(n,a,k)) for k in ['post', 'late', 'worst']]
        cells += [counts(lambda n: hit(n,a) and not hit(n,'B0')),
                  counts(lambda n: not hit(n,a) and hit(n,'B0')),
                  counts(lambda n: int(r[n,a]['ties']) > 0)]
        normal = [int(r[n,a]['normal']) for n in ids]
        avg = sum(t/sum(waves[n] == waves[m] for m in ids) for t,n in zip(normal,ids))
        lines.append('|'+ '|'.join([a,*cells,f'{sum(normal)}/{avg:g}'])+'|')
    lines += ['', '## 跨層 PERM 與池化交換', '',
              '|對比|前中後漏 ID/SHA 任一/全|ID|前漏後中 ID/SHA 任一/全|ID|',
              '|---|---|---|---|---|']
    for a,b in [('W6','W12'), ('W6','B0max'), ('L6','B0'), ('B0max','B0')]:
        cells = [a+' vs '+b]
        for x,y in [(a,b),(b,a)]:
            cells.extend([counts(lambda n: hit(n,x) and not hit(n,y)),
                          ' '.join(n for n in ids if hit(n,x) and not hit(n,y)) or '—'])
        lines.append('|'+'|'.join(cells)+'|')
    lines += ['', '## 最早可觀察落差（B0，描述性）','',
              '先列命中，再依同分取早的 B0max、事件欄和點的測試 p99 分類。對照欄括號為對照 B0 名次；長事件取起點。','',
              '|ID|K|對照|改變像素範圍|欄百分位|點百分位|B0 前→後|B0max 早/晚/最差|L6|W6|W12|觀察|',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n in ids+sorted(set(cohort)-set(ids)):
        x, y, z = r[n,'B0'], v[n,'B0'], r[n,'B0max']
        ctrl = cohort[n]['control']
        if '::' in ctrl:
            c = ctrl.split('::')[1][:3]
            ctrl = f"{c} ({r[c,'B0']['post']})"
        p = pixels.get((n,))
        pix = f"{p['min_pixels']}–{p['max_pixels']}" if p else '—'
        label = ('命中' if hit(n,'B0') else '換 max 入選' if hit(n,'B0max')
                 else '點強、窗落榜' if float(x['point']) >= float(x['p99'])
                 else '欄強、回填弱' if float(y['col_peak']) >= float(y['col99'])
                 else '欄與點皆弱')
        lines.append(f"|{n}|{x['K']}|{ctrl}|{pix}|{100*float(y['col_pct']):.2f}|"
                     f"{100*float(x['pct']):.2f}|{x['pre']}→{x['post']}|{z['post']}/{z['late']}/{z['worst']}|"
                     f"{r[n,'L6']['post']}|{r[n,'W6']['post']}|{r[n,'W12']['post']}|{label}|")
    lines += ['', '## 固定座標插值對照：各視圖改變像素數範圍', '',
              '|ID|240 原|240 細線|240 關抗鋸齒|120 原|60 原|',
              '|---|---|---|---|---|---|']
    for n in ids:
        cells = [n]
        for w,s in [('240','native'),('240','thin'),('240','noAA'),('120','native'),('60','native')]:
            d = style[n,w,s]
            cells.append(d['min_pixels']+'–'+d['max_pixels'])
        lines.append('|'+'|'.join(cells)+'|')
    lines += ['', '## 各尺度實測（SHA 去重，含對照）', '', '|W|視圖|編碼秒|合計秒|','|---|---|---|---|']
    for w in ['240', '120', '60']:
        block = [x for x in index.values() if x['w'] == w]
        nums = [str(round(sum(float(x[k]) for x in block), 1)) for k in ['views', 'enc_s', 'seconds']]
        lines.append('|'+'|'.join([w,*nums])+'|')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    check = ap.parse_args().check
    path = H/'tables.md'
    text = build()
    if check:
        if path.read_text() != text:
            raise SystemExit('tables.md differs')
        print('PASS')
    else:
        path.write_text(text)
