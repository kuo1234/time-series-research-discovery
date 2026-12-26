"""Deterministic, self-contained plots for the U279 composition analysis."""
from html import escape

INK, MUTED, BLUE, TAN, RULE = '#152f44', '#465a6b', '#146783', '#e9b45c', '#d5dfe3'


def label(x, y, content, size=20, color=INK, anchor='start', bold=False):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(content)}</text>')


def svg(height, title, desc, elements):
    return '\n'.join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" '
        f'viewBox="0 0 1100 {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Noto Sans CJK TC, Microsoft JhengHei, PingFang TC, sans-serif">',
        label(32, 46, title, 29, bold=True), *elements, '</g></svg>', ''
    ])


def composition(groups):
    fields = [('檔案', 'files'), ('短事件', 'S'), ('其中單點事件', 'single'),
              ('密集短事件對', 'pairs'), ('長事件', 'long'), ('候選位置', 'DONLY_RAW_slots'),
              ('樣本點', 'T')]
    elements = [label(32, 82, '每列的總寬代表 U279 該列的總數。兩端列出子集原始計數。', 20, MUTED),
                label(32, 135, '計數單位', 19, MUTED), label(330, 135, 'Old129', 20, BLUE, 'end', True),
                label(1065, 135, 'REST150', 20, INK, 'end', True),
                '<rect x="350" y="120" width="18" height="16" fill="#146783"/>',
                '<rect x="900" y="120" width="18" height="16" fill="#e9b45c"/>']
    for i, (name, field) in enumerate(fields):
        y = 179 + i * 55
        left, right = groups['Old129'][field], groups['REST150'][field]
        width = 568 * left / groups['U279'][field]
        elements.extend([
            label(32, y, name), label(330, y, f'{left:,}', 20, BLUE, 'end', True),
            f'<rect x="350" y="{y-20}" width="568" height="24" fill="{TAN}"/>',
            f'<rect x="350" y="{y-20}" width="{width:.4f}" height="24" fill="{BLUE}"/>',
            label(1065, y, f'{right:,}', 20, INK, 'end', True)])
    elements.append(label(32, 566, '單點屬於短事件。密集事件按相鄰事件對計數。候選位置沿用表 IV 的 Bi 固定名額規則。', 18, MUTED))
    return svg(595, 'U279 的樣本構成隨計數單位改變',
               '檔案數相近。單點及密集短事件多在 Old129，長事件及樣本點多在 REST150。', elements)


def intervals(contrasts, panels):
    blocks = [('NONE_VUS-PR', '原分 VUS-PR', '檔案等權'),
              ('Bi_F1_fixed', 'Bi 固定 F1', '來源等權'),
              ('CAP240_F1_fixed', 'CAP240 固定 F1', '來源等權')]
    elements = [label(32, 82, '點為配對差值，線為來源整群重抽的 95% 區間。作者程式版全相交 F1 固定 α = 0.1。', 20, MUTED),
                label(1066, 129, '差值［下界，上界］', 19, MUTED, 'end')]
    x = lambda value: 413 + 950 * float(value)
    for tick in (-.1, 0, .1, .2, .3):
        pos = x(tick)
        elements.extend([label(pos, 129, f'{tick:.1f}', 17, MUTED, 'middle'),
                         f'<path d="M{pos} 143 V625" stroke="{RULE if tick else INK}" '
                         f'stroke-width="{1 if tick else 1.6}"/>'])
    for j, (endpoint, name, weight) in enumerate(blocks):
        start = 175 + 166 * j
        elements += [label(28, start+34, name, 18, bold=True), label(28, start+64, weight, 17, MUTED)]
        if j:
            elements.append(f'<path d="M28 {start-36} H1070" stroke="{RULE}"/>')
        for i, panel in enumerate(panels):
            r, = [v for v in contrasts if v['panel'] == panel and v['endpoint'] == endpoint
                  and v['candidate'] == 'M2' and v['reference'] == 'N0']
            y = start + i*48
            delta, lo, hi = (r[k] for k in ('delta', 'lower', 'upper'))
            a, b, c = [f'{x(v):.2f}' for v in (lo, hi, delta)]
            color = INK if panel == 'U279' else BLUE
            elements += [label(291, y+6, panel, 18, color, 'end', i == 2),
                         f'<path d="M{a} {y} H{b} M{a} {y-6} v12 M{b} {y-6} v12" '
                         f'stroke="{color}" stroke-width="2.4"/>',
                         f'<circle cx="{c}" cy="{y}" r="6" fill="{color}"/>',
                         label(1066, y+6, f'{delta:+.4f} ［{lo:+.4f}, {hi:+.4f}］', 18, color, 'end', i == 2)]
    elements.append(label(32, 665, '各列均取自同一批封存。U279 包含兩個子集，區間按各自的來源結構估計。', 18, MUTED))
    return svg(693, 'M2 相對 N0 的排名與固定門檻 F1 差值',
               '兩個子集的排名區間均高於零。REST150 的兩種固定門檻 F1 區間均跨零。', elements)
