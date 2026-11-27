"""#94 real-data track: aggregate tables from evaluator outputs. Statistical unit = series; 95% percentile bootstrap (B=4000, seed 94 per call).
Usage: python i94_analysis.py <eval_inj.csv> <eval_nat.csv> <eval_fix.csv> <p1_survey.csv> <p1b_events.csv> <outdir>"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
ei, en, fx, sv, pe = [pd.read_csv(a) for a in sys.argv[1:6]]; OUT = Path(sys.argv[6]); OUT.mkdir(exist_ok=True, parents=True)

def boot(v, B=4000):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) == 0: return (np.nan, np.nan, np.nan, 0)
    rng = np.random.default_rng(94); m = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return (v.mean(), np.quantile(m, .025), np.quantile(m, .975), len(v))
M = ['AP_all', 'AP_weak', 'REC_all', 'REC_weak']
# ---- per-series paired differences (injection - zone baseline), all modes
base = ei[(ei.cond == 'BASE') & (ei.zone != 'none')]; inj = ei[ei.cond != 'BASE']
j = inj.merge(base[['series', 'mode', 'arm', 'zone'] + M], on=['series', 'mode', 'arm', 'zone'], suffixes=('', '_base'))
for m in M: j['d_' + m] = j[m] - j[m + '_base']
fx = fx.copy()
for m in M: fx['d_' + m] = fx[m] - fx[m + '_base']
pd.concat([j[['series', 'bench', 'mode', 'arm', 'L', 'pos', 'r', 'gap', 'kappa_own', 'kappa_q', 'line_shift', 'n_ev', 'n_weak', 'n_strong'] + M + [m + '_base' for m in M] + ['d_' + m for m in M] + ['AP_inj', 'AP_full', 'FAR_at_base_thr']],
           fx[['series', 'bench', 'mode', 'arm', 'L', 'pos', 'r', 'gap', 'kappa_own'] + M + [m + '_base' for m in M] + ['d_' + m for m in M] + ['AP_inj', 'FAR_at_base_thr']]]).to_csv(OUT / 'semisyn_per_series_paired.csv', index=False)
# ---- cell table
rows = []
for (mode, arm, L, pos, r), g in pd.concat([j, fx]).groupby(['mode', 'arm', 'L', 'pos', 'r']):
    d = dict(mode=mode, arm=arm, L=L, pos=pos, r=r, n_series=g.series.nunique(), kappa_own_med=g.kappa_own.median(), gap_med=g.gap.median())
    if 'line_shift' in g: d['line_shift_med'] = g.line_shift.median()
    for m in M:
        mu, lo, hi, n = boot(g['d_' + m]); d.update({f'd_{m}': mu, f'd_{m}_lo': lo, f'd_{m}_hi': hi, f'n_{m}': n, f'{m}_base': g[m + '_base'].mean(), f'{m}_inj': g[m].mean()})
    mu, lo, hi, n = boot(g.FAR_at_base_thr - 0.01); d.update(dFAR=mu, dFAR_lo=lo, dFAR_hi=hi)
    mu, lo, hi, n = boot(g.AP_inj); d.update(guard_AP_inj=mu, guard_lo=lo, guard_hi=hi)
    rows.append(d)
pd.DataFrame(rows).to_csv(OUT / 'semisyn_cells.csv', index=False)
# ---- D1 vs OWN paired under injection
pv = inj.pivot_table(index=['series', 'arm', 'zone', 'cond', 'r', 'L', 'pos'], columns='mode', values=M + ['AP_inj', 'FAR_at_base_thr'], aggfunc='first'); pv.columns = [f'{a}_{b}' for a, b in pv.columns]; pv = pv.reset_index()
rows = []
for (arm, L, pos, r), g in pv.groupby(['arm', 'L', 'pos', 'r']):
    d = dict(arm=arm, L=L, pos=pos, r=r, n=g.series.nunique())
    for m in M + ['AP_inj']:
        mu, lo, hi, n = boot(g[m + '_D1'] - g[m + '_OWN']); d.update({f'D1-OWN_{m}': mu, f'lo_{m}': lo, f'hi_{m}': hi})
    d['D1-OWN_FAR'] = boot(g.FAR_at_base_thr_D1 - g.FAR_at_base_thr_OWN)[0]; rows.append(d)
pd.DataFrame(rows).to_csv(OUT / 'semisyn_D1_vs_OWN_paired.csv', index=False)
# ---- by benchmark group
grp = lambda b: {'A1': 'A1/A2', 'A2': 'A1/A2', 'A3': 'A3', 'A4': 'A4'}.get(b, 'NAB')
rows = []
jj = j[j.arm == 'OEWK']; fo = fx[fx.arm == 'OEWK']
for L in (4, 32, 128):
    for gname in ['A1/A2', 'A3', 'A4', 'NAB']:
        d = dict(L=L, grp=gname)
        for mode, fr in (('OWN', jj[jj['mode'] == 'OWN']), ('D1', jj[jj['mode'] == 'D1']), ('FIX0', fo)):
            s = fr[(fr.L == L) & (fr.bench.map(grp) == gname)].groupby('series').d_AP_all.mean(); mu, lo, hi, n = boot(s); d.update({f'{mode}_d': mu, f'{mode}_lo': lo, f'{mode}_hi': hi, 'n': n})
        rows.append(d)
pd.DataFrame(rows).to_csv(OUT / 'semisyn_by_group.csv', index=False)
# ---- natural observation (D1 - OWN, uninjected real series; A1-A4 + injected-set baselines)
nat0 = pd.concat([en[en.cond == 'BASE'].assign(src='nat'), ei[(ei.cond == 'BASE') & (ei.zone == 'none')].assign(src='inj')]); nat0 = nat0[nat0.zone == 'none']
w = nat0.pivot_table(index=['series', 'bench', 'arm', 'n_ev', 'n_weak', 'n_strong', 'src'], columns='mode', values=M + ['AP_strongreal'], aggfunc='first'); w.columns = [f'{a}_{b}' for a, b in w.columns]; w = w.reset_index()
w = w.merge(sv.set_index('series')[['ratio_q']], left_on='series', right_index=True, how='left')
for m in M + ['AP_strongreal']: w['d_' + m] = w[m + '_D1'] - w[m + '_OWN']
w['ratio_bin'] = pd.cut(w.ratio_q, [0, 2, 4, 1e12], labels=['<2', '2-4', '>=4']); w['coexist'] = (w.n_weak > 0) & (w.n_strong > 0)
w.to_csv(OUT / 'natural_obs_per_series.csv', index=False)
def tab(g, key):
    rows = []
    for k, gg in g.groupby(key, observed=True):
        d = {key: k, 'n': gg.series.nunique()}
        for m in M:
            mu, lo, hi, n = boot(gg['d_' + m]); d.update({f'd_{m}': mu, f'd_{m}_lo': lo, f'd_{m}_hi': hi, f'n_{m}': n, f'{m}_OWN': gg[m + '_OWN'].mean()})
        rows.append(d)
    return pd.DataFrame(rows)
for arm in ('OEWK', 'M0'):
    wa = w[w.arm == arm].assign(all='all')
    pd.concat([tab(wa, 'all').rename(columns={'all': 'stratum'}).assign(strat='all')] + [tab(wa, k).rename(columns={k: 'stratum'}).assign(strat=k) for k in ('bench', 'ratio_bin', 'coexist')]).to_csv(OUT / f'natural_obs_{arm}.csv', index=False)
# ---- natural: amplitude ratio (label based) vs D1 gain
sc = pe[pe.ev >= 0].groupby('series').amp.agg(lambda a: a.max() / max(a.min(), 1e-12)).rename('amp_ratio').reset_index()
x = w[(w.arm == 'OEWK') & (w.n_ev >= 2)].merge(sc, on='series'); x = x[x.bench.isin(['A1', 'A2', 'A3', 'A4'])].copy()
rho = spearmanr(np.log10(x.amp_ratio), x.d_AP_all, nan_policy='omit'); x['bin'] = pd.cut(x.amp_ratio, [0, 2, 4, 8, 1e9], labels=['<2', '2-4', '4-8', '>8'])
rows = []
for k, gg in x.groupby('bin', observed=True):
    a = boot(gg.d_AP_all); b = boot(gg.d_AP_weak); rows.append(dict(amp_ratio_bin=k, n=a[3], d_AP_all=a[0], lo=a[1], hi=a[2], n_weak=b[3], d_AP_weak=b[0], lo_w=b[1], hi_w=b[2]))
pd.DataFrame(rows).assign(spearman_pooled=rho[0], spearman_p=rho[1], n_pooled=len(x)).to_csv(OUT / 'natural_obs_by_amp_ratio.csv', index=False)
print('analysis done')
