"""Five representative events per class (PREREG §5), picture only, no tuning.

Rule (fixed before looking at any picture): single-event series (UCR, TSB-SINGLE, by labels) only;
within each class sort by SHA256 of the full ID; first pass at most one event per
group_id, second pass fills up to 5 in the same order. Reads classes.csv only.
"""
import csv, hashlib
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from profile_cpu import load
from freeze import LEVELS, write

CLASSES = ('SHORT', 'CYCLE', 'LONG', 'AMP', 'NONE', 'UNKNOWN')


def pick(rows):
    out = []
    for c in CLASSES:
        pool = sorted((r for r in rows if r['class'] == c and r['stratum'] in ('UCR', 'TSB-SINGLE')),
                      key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
        chosen = []
        for once in (True, False):
            for r in pool:
                if len(chosen) == 5:
                    break
                if r in chosen or (once and any(s['group_id'] == r['group_id'] for s in chosen)):
                    continue
                chosen.append(r)
        out += chosen
    return out


def plot(r, name):
    x, _ = load(r['id'])
    a, b, p = int(r['start']), int(r['end']), int(r['cycle_m'])
    fig, (full, zoom, bar) = plt.subplots(3, 1, figsize=(10, 5.6), height_ratios=[1, 1.45, 1.1],
                                         layout='constrained')
    full.plot(x, color='#355575', lw=.65)
    full.axvline(int(r['train_end']), color='grey', ls='--')
    full.axvline(a, color='#bc342b', lw=1)
    full.set(xlim=(0, len(x)), title=f"{r['id']}   |   {r['class']}")
    left, right = max(0, a - 3 * p), min(len(x), b + 3 * p)
    zoom.plot(np.arange(left, right), x[left:right], lw=1, color='#355575')
    step = p * max(1, -(-(right - left) // (30 * p)))  # at most ~30 grid lines
    zoom.set(xticks=np.arange((left + p - 1) // p * p, right, step), xlim=(left, right),
             xlabel=f"Sample index   /   grid = {step // p} x cycle-level m ({p})   /   event [{a}, {b})")
    zoom.tick_params(axis='x', labelsize=7)
    zoom.grid(axis='x', ls=':', color='grey')
    for ax in (full, zoom):
        ax.axvspan(a, b, color='#f16c42', alpha=.3)
    if b - a < 3:
        zoom.scatter([a], [x[a]], c='#bc342b', zorder=5)
    for i, (v, label, color) in enumerate([('z', 'z-normalized', '#176e72'), ('raw', 'Euclidean', '#ca7332')]):
        vals = [float(r[k + '_' + v]) if r[k + '_' + v] else np.nan for k in LEVELS]
        bars = bar.bar(np.arange(3) + (i - .5) * .34, vals, width=.33, label=label, color=color)
        bar.bar_label(bars, fmt='%.2f', fontsize=9, padding=2)
    bar.set(ylim=(0, 125), xticks=range(3), xticklabels=[f"{k}   m={r[k+'_m']}" for k in LEVELS],
            ylabel='Novelty percentile')
    bar.axhline(99, ls=':', color='#bc342b')
    bar.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    fig.savefig(name, dpi=110)
    plt.close(fig)


if __name__ == '__main__':
    rows = list(csv.DictReader(open('classes.csv')))
    Path('plots').mkdir(exist_ok=True)
    chosen = pick(rows)
    table = []
    for r in chosen:
        name = f"plots/{r['class']}_{hashlib.sha256(r['id'].encode()).hexdigest()[:8]}.png"
        plot(r, name)
        table.append(dict(cls=r['class'], id=r['id'], stratum=r['stratum'], group_id=r['group_id'],
                          start=r['start'], end=r['end'], plot=name))
    write('representatives.csv', table)
