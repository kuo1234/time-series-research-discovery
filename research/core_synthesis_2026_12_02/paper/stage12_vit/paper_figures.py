"""Architecture-independent manuscript figures. SVG only, no external resources."""
from subgroup_figures import BLUE, INK, MUTED, RULE, TAN, label, svg

LIGHT, WARM, COOL = '#f2f6f8', '#fff0d8', '#dbf0f2'
RUST = '#913e21'


def box(x, y, w, h, color):
    return f'<rect x="{x}" y="{y}" width="{w:.4f}" height="{h}" fill="{color}"/>'


def line(x1, y1, x2, y2, color=RULE, w=1):
    return (f'<line x1="{x1:.4f}" y1="{y1}" x2="{x2:.4f}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{w}"/>')


def dot(x, y, r, color):
    return f'<circle cx="{x:.4f}" cy="{y}" r="{r}" fill="{color}"/>'


def worked_example():
    elements = [label(32, 83, '計分示意　每格為一個索引，區間 [a,b) 包含 a，排除 b。', 21, MUTED),
                label(32, 135, '時間索引', 19, MUTED)]
    for i in range(12):
        x = 235 + 68*i
        elements += [label(x+34, 135, str(i), 20, MUTED, 'middle'),
                     box(x, 151, 68, 267, COOL if i in (2, 5, 6) else LIGHT),
                     line(x, 151, x, 418, 'white', 2)]
    for y, name in [(185, '真實事件'), (241, '共同警報'), (304, '原位'), (362, '移動後')]:
        elements.append(label(32, y, name, 21, INK, bold=True))
    for a, b, y, fill in [(2, 3, 160, BLUE), (5, 7, 160, BLUE), (1, 8, 216, INK)]:
        elements += [box(235+68*a, y, 68*(b-a), 35, fill),
                     label(235+34*(a+b), y+25, f'[{a},{b})', 19, 'white', 'middle')]
    for y, index, m in [(296, 4, 1), (354, 5, 2)]:
        x = 269+68*index
        elements += [dot(269+2*68, y, 12, INK), box(x-11, y-11, 22, 22, RUST),
                     label(813, y+7, f'C = 2    P = 1    M = {m}', 20, bold=True)]
    elements.extend([line(507, 386, 711, 386, RUST, 3),
                     label(609, 410, '合法位置 4、5、6', 18, RUST, 'middle'),
                     dot(44, 455, 10, INK), label(66, 462, '主峰固定在 2', 20),
                     box(271, 445, 20, 20, RUST), label(304, 462, '附加峰由 4 移至 5', 20),
                     label(630, 462, 'C 覆蓋　P 主峰命中　M 任一峰命中', 19, MUTED),
                     line(32, 486, 1068, 486),
                     label(32, 524, '兩列的作者程式版全相交 F1 = 1，最大一對一 F1 = 2/3，均誤標 4 個正常點。', 21, INK)])
    return svg(556, '移動一個候選峰，何以改變精確命中卻不改變警報 F1？',
               '教學例。警報觸及兩件事件。移動附加峰後，兩事件由只命中一件變成兩件皆命中。', elements)


def signed(value):
    return f'{float(value):+.3f}'.replace('-', '−')


def scale_intervals(rows):
    e = [label(32, 83, '未平滑 VUS-PR　M2 減對照，單位為百分點。正值表示 M2 較高。', 21, MUTED)]
    for j, panel in enumerate(('U350', 'U279')):
        data = [r for r in rows if r['panel'] == panel]
        if [r['reference'] for r in data] != ['B0', 'TTA', 'Equal', 'LEN']:
            raise ValueError(panel)
        y = 132 + 261*j
        e += [label(32, y, panel + ('　全體' if j == 0 else '　子集'), 22, bold=True),
              label(1067, y, '配對差［95% 區間］', 18, MUTED, 'end')]
        for tick in range(-1, 8):
            x = 310 + tick*56
            e += [line(x, y+16, x, y+207, INK if tick == 0 else RULE, 2 if tick == 0 else 1),
                  label(x, y, str(tick).replace('-', '−'), 18, MUTED, 'middle')]
        for i, (name, r) in enumerate(zip(['B0　單尺度', 'TTA　單尺度加密', 'Equal　多尺度等權', 'LEN　長度切換'], data)):
            v, lo, hi = [float(r[k+'_pp']) for k in ('delta', 'low', 'high')]
            if not -1 <= lo <= v <= hi <= 7:
                raise ValueError(r)
            a, b, c = [310 + d*56 for d in (lo, hi, v)]
            cy = y + 42 + 46*i
            color = BLUE if lo > 0 else RUST
            e += [label(32, cy+7, name, 20), line(a, cy, b, cy, color, 3),
                  line(a, cy-8, a, cy+8, color, 2), line(b, cy-8, b, cy+8, color, 2),
                  dot(c, cy, 7, color), label(1067, cy+7, f'{signed(v)}［{signed(lo)}, {signed(hi)}］',
                                             20, color, 'end', True)]
    e.append(label(32, 646, 'U279 包含在 U350 內。TTA 與 M2 逐檔同圖數，Equal 與 M2 共用尺度曲線。', 19, MUTED))
    return svg(678, '觀察尺度與權重的配對比較', 'U350 各區間下限均為正。U279 的多尺度等權對照區間跨零。', e)


def alarm_burden(rows):
    e = [label(32, 83, 'U350　Bi 平滑，固定 α = 0.1，警報不合併。兩欄各自從零起算。', 21, MUTED),
         line(550, 111, 550, 451)]
    for j, r in enumerate(rows):
        if (r['metric'], r['difference_unit']) != [('FP_SEGMENTS','segments/10k'), ('FP_POINTS','pp')][j]:
            raise ValueError(r)
        x = 32+537*j
        name, den, unit = [('純空警報／萬點', '全部樣本點', '段／萬點'),
                           ('正常點誤標率', '全部正常點', '百分點')][j]
        e += [label(x, 139, name, 24, bold=True),
              label(x, 175, f'分母　{den} {int(r["denominator"]):,}', 19, MUTED)]
        for i, (arm, color) in enumerate([('n0', MUTED), ('m2', BLUE)]):
            y = 221+81*i
            v = float(r[arm+'_value'])
            frac = v * (10 if j else 1)
            if not 0 <= frac <= 1:
                raise ValueError(r)
            value = f'{v:.4%}' if j else f'{v:.6f}'
            e += [label(x, y, arm.upper(), 21, color, bold=True),
                  label(x+78, y, f'{int(r[arm+"_count"]):,}'+(' 點' if j else ' 段'), 20, color),
                  label(x+491, y, value, 22, color, 'end', True),
                  box(x, y+12, 491, 15, LIGHT), box(x, y+12, 491*frac, 15, color)]
        d, lo, hi = [signed(r[k]) for k in ('delta', 'low', 'high')]
        e += [label(x, 355, '0', 17, MUTED), label(x+491, 355, '10%' if j else '1', 17, MUTED, 'end'),
              label(x, 399, 'M2 − N0　'+d+' '+unit, 21, INK, bold=True),
              label(x, 435, f'95% 區間［{lo}, {hi}］', 20, MUTED)]
    return svg(470, '兩種誤報成本的變化方向不同',
               '純空警報率下降。正常點誤標率點估計上升，其配對差區間跨零。', e)


def position_grid(rows, protection):
    real = {r['arm']: r for r in rows if r['panel'] == 'U350'}
    slots, = {int(r['slots']) for r in real.values()}
    e = [label(32, 83, f'U350　固定母框、主峰與 {slots:,} 個位置。橫向改變選峰方式，縱向移動附加峰。', 20, MUTED),
         label(372, 133, 'DONLY 選峰', 22, INK, 'middle', True),
         label(840, 133, 'L4 選峰', 22, INK, 'middle', True)]
    for i, arm in enumerate(('DONLY_RAW', 'L4_RAW', 'DONLY_LOCK2', 'L4_LOCK2')):
        r = real[arm]
        s, one, long, normal, repeat = [int(r[k]) for k in
                                      ('short_hits','single_hits','long_hits','normal_peaks','repeat_peaks')]
        if s+long+normal+repeat != slots or one > s:
            raise ValueError(arm)
        x, y = 147+468*(i % 2), 152+169*(i//2)
        if i%2 == 0:
            e += [label(32, y+84, '原位' if i == 0 else 'LOCK2', 22, INK, bold=True)]
        e += [box(x, y, 452, 153, LIGHT if i<2 else COOL),
              label(x+21, y+46, 'ABCD'[i], 28, BLUE, bold=True),
              label(x+79, y+45, f'短事件 {s:,}　其中單點 {one:,}', 23, INK, bold=True),
              label(x+79, y+86, f'長事件 {long:,}', 21),
              label(x+79, y+128, f'正常峰 {normal:,}　重複峰 {repeat:,}', 21)]
    e += [line(32, 505, 1067, 505),
          label(32, 551, '另查合成資料　A → C 的長事件命中', 23, bold=True)]
    for i, r in enumerate(protection):
        y = 598+45*i
        e += [label(32, y, r['panel'], 21, INK, bold=True),
              label(203, y, f'共 {int(r["long_events"]):,} 件', 20, MUTED),
              label(412, y, f'{int(r["before"]):,} → {int(r["after"]):,}', 21),
              label(664, y, '新增 '+str(r['gained']), 21, BLUE, bold=True),
              label(872, y, '失去 '+str(r['lost']), 21, RUST, bold=True)]
    return svg(679, '固定候選數後，選峰和精修各改變了什麼？',
               '上方為真實資料的四組命中與成本。下方為兩組合成資料的逐件得失，均有失去長事件。', e)


def atlas(rows, panel):
    cols = [('loc_S','短事件'), ('loc_one','其中單點'), ('loc_long','長事件'),
            ('loc_pair','密集雙中'), ('loc_normal','正常峰')]
    records = [r for r in rows if r['panel']==panel]
    data = {(r['source'],r['endpoint']):r for r in records}
    names = sorted({r['source'] for r in records})
    if len(names)*len(cols) != len(records) or len(data) != len(records):
        raise ValueError(panel)
    e = [label(32, 82, '每格上列為原位 → 精修，下列為共同分母。短事件含單點，密集雙中按事件對計。', 20, MUTED),
         label(32, 118, '正常峰越少越好，分母為全部樣本點。其餘四欄命中越多越好。', 20, MUTED)]
    for j, (name, color) in enumerate([('改善',COOL), ('退步',WARM), ('持平',LIGHT), ('不適用　分母為零','white')]):
        x = 32+173*j
        if j == 3:
            e.append(label(x, 163, '—', 20, MUTED))
        else:
            e.append(box(x, 143, 28, 22, color))
        e.append(label(x+40, 162, name, 19))
    e.append(label(32, 215, '來源', 20, bold=True))
    for j, (_, title) in enumerate(cols):
        e.append(label(274+176*j, 215, title, 20, INK, 'middle', True))
    e.append(line(32, 230, 1066, 230))
    for i, source in enumerate(names):
        y = 234+59*i
        e.append(label(32, y+35, source, 17, bold=True))
        for j, (k, _) in enumerate(cols):
            r = data[source,k]
            if (r['left'],r['right']) != ('DONLY_RAW','DONLY_LOCK2'):
                raise ValueError(r)
            a, b, n = [int(float(r[t])) for t in ('left_sum','right_sum','denominator')]
            x = 274 + 176*j
            if n == 0:
                if a or b or r['delta'] != 'NA':
                    raise ValueError(r)
                e.append(label(x, y+35, '—', 20, MUTED, 'middle'))
                continue
            change = (b-a)*(-1 if k=='loc_normal' else 1)
            bg, fg = (COOL, BLUE) if change>0 else (WARM, RUST) if change<0 else (LIGHT, INK)
            e += [box(x-86, y, 172, 56, bg),
                  label(x, y+23, f'{a:,} → {b:,}', 19, fg, 'middle', change != 0),
                  label(x, y+46, f'／ {n:,}', 16, MUTED, 'middle')]
    return svg(254+59*len(names), f'{panel}　DONLY 原位與 LOCK2 的逐來源比較',
               '各來源的命中數、正常峰及其分母。保留持平、退步及無事件的欄位。', e)


def draw(scales, alarms, protection, positions, sources):
    charts = {'worked_example': worked_example(), 'scale_intervals': scale_intervals(scales),
              'alarm_burden': alarm_burden(alarms), 'position_grid': position_grid(positions, protection)}
    for panel in ('Old129','REST150','U279'):
        charts['sources_'+panel.lower()] = atlas(sources, panel)
    return charts
