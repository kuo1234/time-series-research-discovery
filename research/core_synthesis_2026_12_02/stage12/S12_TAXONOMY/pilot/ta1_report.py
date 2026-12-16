"""CPU only, seconds: rebuild PATCH_PHASE_REPORT.md tables from ta1_*.csv/json."""
import csv, json
from pathlib import Path

ARMS = ('B0', 'SAMEPOS', 'PHASE', 'RAND')
NAME = dict(B0='B0', SAMEPOS='PATCH-SAMEPOS', PHASE='PATCH-PHASE', RAND='PATCH-RAND')
rows = list(csv.DictReader(open('ta1_events.csv')))
shape = list(csv.DictReader(open('ta1_shape.csv')))
toy = json.load(open('ta1_toy.json'))
assert len(rows) == 11 and len(shape) == 20


def cell(r, arm):
    v, a, h, p = (float(r[arm+'_'+k]) for k in ('VUS', 'AUC', 'hit', 'pct'))
    return f"{v:.4f} / {a:.4f} / **{'中' if h else '漏'}** / {p:.2f}"


miss = [r for r in rows if r['hit'] == '0']
strict = [r for r in miss if r['supplement'] == '0']
hit = [r for r in rows if r['hit'] == '1']


def rescued(group, arm):
    return sum(int(r[arm+'_hit']) for r in group)


def mean(group, col):
    return sum(float(r[col]) for r in group)/len(group)


summary = {arm: dict(miss=rescued(miss, arm), strict=rescued(strict, arm), kept=rescued(hit, arm),
                     shape_auc=mean(shape, arm+'_AUC'),
                     shape_above_b0=sum(float(r[arm+'_AUC']) > float(r['B0_AUC']) for r in shape),
                     shape_below_b0=sum(float(r[arm+'_AUC']) < float(r['B0_AUC']) for r in shape))
           for arm in ARMS}
Path('ta1_summary.json').write_text(json.dumps(summary, indent=1))

L = []
L.append('## 8 件漏報與 3 件命中（同小試驗 11 條）\n')
L.append('每格依序為測試段 **VUS-PR / AUC-PR / 1% 命中 / 事件峰百分位**。層：漏＝嚴格族限漏報，補＝來源組補充漏報，中＝B0 命中對照。\n')
L.append('|層|ID|族|P₀|分類|' + '|'.join(NAME[a] for a in ARMS) + '|')
L.append('|---|---|---|---:|---|' + '---|'*len(ARMS))
for r in rows:
    layer = '中' if r['hit'] == '1' else '補' if r['supplement'] == '1' else '漏'
    L.append(f"|{layer}|{r['id']}|{r['family']}|{r['P0']}|{r['class']}|" + '|'.join(cell(r, a) for a in ARMS) + '|')
L.append('\n|臂|8 件漏報中命中|其中嚴格 4 件|3 件原命中仍命中|')
L.append('|---|---:|---:|---:|')
for a in ARMS:
    s = summary[a]
    L.append(f"|{NAME[a]}|{s['miss']}/8|{s['strict']}/4|{s['kept']}/3|")
L.append('\n## SHAPE 注入（S12-PROBES P4 design 中 SHAPE 依 ID 前 20 條）\n')
L.append('事件區最高分相對正常段（[c, n) 去除事件區）全部點的 AUC，同分計 1/2（同 S12-PROBES `results.measure`）。短＝反轉長度短於 P₀。\n')
L.append('|design#|ID|P₀|反轉長|' + '|'.join(NAME[a] for a in ARMS) + '|')
L.append('|---:|---|---:|---:|' + '---:|'*len(ARMS))
for r in shape:
    short = '（短）' if r['short'] == 'True' else ''
    L.append(f"|{r['index']}|{r['id']}|{r['p']}|{r['length']}{short}|" +
             '|'.join(f"{float(r[a+'_AUC']):.4f}" for a in ARMS) + '|')
L.append('|**平均**||||' + '|'.join(f"**{summary[a]['shape_auc']:.4f}**" for a in ARMS) + '|')
L.append('|高於／低於 B0 條數||||' + '|'.join(
    '—' if a == 'B0' else f"{summary[a]['shape_above_b0']}／{summary[a]['shape_below_b0']}" for a in ARMS) + '|')
L.append('\n## 合成交換\n')
L.append('|臂|交換區最高分|交換區峰 vs 其餘點 AUC|')
L.append('|---|---:|---:|')
for a in ARMS:
    L.append(f"|{NAME[a]}|{toy[a]['peak']:.6f}|{toy[a]['AUC']:.4f}|")
Path('ta1_tables.md').write_text('\n'.join(L)+'\n')
print('\n'.join(L))
