"""Audit the pinned public VP2 archive. No model execution or private data.
python3 audit.py vit_parallel2_results.zip new_output_dir
"""
import argparse
import hashlib
import io
import os
from pathlib import Path
from zipfile import ZipFile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

DIGEST = '56e8f5ca0ae7d830a95a26c5aa57b87d793b3a59d8d65ed987bbd18b4654ccb0'
A, B, C, D = 'DONLY_RAW', 'L4_RAW', 'DONLY_LOCK2', 'L4_LOCK2'
L = 'W2_L4'
PANELS = ['U350', 'U279', 'Old129', 'REST150', 'Other327', 'NoYAHOO',
          'New472', 'New248', 'Extra224', 'CHECK2', 'SHIFT2']
ARMS = [A, B, C, D, 'DONLY_ONE', 'DONLY_MID', 'DONLY_REV', 'DONLY_RES',
        'SWITCH_LOCK2', 'SWITCH_ALL_LOCK2', 'FIX4_LOCK2', 'PATCH4_LOCK2',
        'L4_S_LOCK2', 'L8_LOCK2', 'L12_LOCK2', 'NATIVE_LOCK2', 'SHIFT4_LOCK2',
        'L4_8_LOCK2', 'L4_12_LOCK2', 'L8_12_LOCK2', 'MED_LOCK2']


def table(z, path, columns=None, **kwargs):
    # No extraction or imported code from the ZIP. Read all gzip members.
    return pd.read_csv(io.BytesIO(z.read(path)), usecols=columns, low_memory=False,
                       compression='gzip' if path.endswith('.gz') else None,
                       dtype=dict(key=str, source=str, alpha=str, mother=str), **kwargs)


class Paired:
    """Resample whole sources, or mothers within each synthetic family."""
    def __init__(self, members):
        self.keys = members.index
        self.real = members.split.eq('REAL').all()
        self.groups = sorted(members.source.unique())
        labels = members.source if self.real else members.source + '/' + members.mother
        blocks = sorted(labels.unique())
        self.pool = np.eye(len(blocks))[pd.Categorical(labels, categories=blocks).codes].T
        owners = np.array([members.source[labels == b].iloc[0] for b in blocks])
        self.group_matrix = np.stack([owners == g for g in self.groups]).astype(float)
        rng = np.random.Generator(np.random.PCG64(4218402))
        w = np.zeros((10000, len(blocks)))
        for g in ([None] if self.real else self.groups):
            ids = np.arange(len(blocks)) if g is None else np.where(owners == g)[0]
            ix = rng.choice(ids, size=(len(w), len(ids)))
            np.add.at(w, (np.arange(len(w))[:, None], ix), 1)
        self.weights = np.vstack([np.ones(len(blocks)), w, 1-self.group_matrix])
        assert np.all(w.sum(axis=1) == len(blocks))

    def ratio(self, x, den):
        v = pd.concat([x,den], axis=1).loc[self.keys].to_numpy(float)
        assert np.isfinite(v).all()
        a,b = (self.weights @ (self.pool @ v)).T
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)

    def f1(self, frames, suffix, maximum):
        assert self.real
        by_alpha = []
        for frame in frames[:3 if maximum else 1]:
            a = frame.loc[self.keys, [k+suffix for k in ('tp','fp','fn')]].to_numpy()
            t,p,n = (self.pool @ a).T
            den = 2*t+p+n
            assert (den > 0).all()
            by_alpha.append(2*t/den)
        den = self.weights.sum(1)
        return np.divide(self.weights @ np.max(by_alpha, axis=0), den,
                         out=np.full(len(den), np.nan), where=den>0)


def replay(slots, events, near, roster, panels, out):
    # A/C and B/D each use identical seeds. Never splice two seed pools in a box.
    assert events.eid.is_unique and not events.eid.eq('NORMAL').any()
    index = ['key','box','seed_order']
    groups = {a: f.set_index(index).sort_index() for a,f in slots.groupby('arm')}
    c, d = groups[C], groups[D]
    assert c.index.equals(d.index)
    for arm, name in [(A,'A'), (B,'B'), (C,'C_lock'), (D,'D')]:
        frame = groups[arm]
        assert events.eid.isin(frame.after).eq(events[name]).all()
        assert (frame.before == groups[{A:A,B:B,C:A,D:B}[arm]].after).all()
        assert frame.normal.eq(frame.after.eq('NORMAL')).all()
        assert frame.displacement.abs().le(2).all()
        main = frame.index.get_level_values('seed_order') == 0
        assert frame.loc[main].displacement.eq(0).all()
        assert frame.groupby(level=[0,1]).K.transform('size').eq(frame.K).all()
    assert c.before.equals(groups[A].after) and d.before.equals(groups[B].after)
    assert c.K.equals(d.K)
    width = c.groupby(level=[0,1]).responsibility.transform('sum')
    assert width.equals(d.groupby(level=[0,1]).responsibility.transform('sum'))
    # No truth used in selectors. These rules are post-hoc, not confirmations.
    estimates = []
    for arm, raw, f in [('C', 'A', c), ('D', 'B', d)]:
        for method, mask in [('LOCK2', f.K > 0), ('K_eq_2', f.K == 2),
                             ('keep_if_move2', f.displacement.abs() <= 1),
                             ('last_only', f.index.get_level_values(2) == f.K-1),
                             ('responsibility60', f.responsibility <= 60)] + [
                (f'parent_lt_{v}', width < v) for v in (60,120,240,480)]:
            estimates.append((arm, raw, method, f.after.where(mask, f.before)))
    for method,mask in [('D_all', c.K > 0), ('K4', c.K == 4), ('K2', c.K == 2),
                        ('K3', c.K == 3), ('parent_lt_240', width < 240),
                        ('parent_lt_480', width < 480), ('parent_ge_480', width >= 480)]:
        estimates.append(('D_vs_C','C_lock',method,d.after.where(mask,c.after)))
    rows = []
    is_long = events.length_bin.eq('long')
    for kind, ref, method, after in estimates:
        prev = events[ref].astype(bool)
        now = events.eid.isin(after)
        gain, loss = now & ~prev, prev & ~now
        delta = now.astype(int)-prev.astype(int)
        v = pd.DataFrame({'new_short':gain & ~is_long, 'lost_short':loss & ~is_long,
                          'd_short':delta*(~is_long), 'd_one':delta*events.length_bin.eq('one'),
                          'new_long':gain & is_long, 'lost_long':loss & is_long,
                          'd_long':delta*is_long}).groupby(events.key).sum()
        orig = {'A':c.before, 'B':d.before, 'C_lock':c.after}[ref]
        v['d_normal'] = (after.eq('NORMAL').astype(int) -
                         orig.eq('NORMAL').astype(int)).groupby(level=0).sum()
        for p,ix in panels.items():
            rows.append(dict(panel=p, method=kind, rule=method, reference=ref,
                             **v.reindex(ix).fillna(0).sum().astype(int).to_dict()))
    out('slot_replay', rows)
    lost = events[is_long & (events.A > events.C_lock)].merge(
        near[near.arm == C], on=['split','key','eid'], validate='1:1')
    lost['variant'] = lost.key.map(roster.variant)
    lost['loss_group'] = np.arange(1, len(lost)+1)
    per_slot = c.assign(parent_width=width).reset_index().merge(
        lost, left_on=['key','before'], right_on=['key','eid'], validate='m:1')
    assert set(per_slot.before) == set(lost.eid)
    out('loss_audit', per_slot[['split_x','variant','loss_group','K','seed_order','parent_width',
                                'responsibility','phase','displacement','normal',
                                'near1','near2','reachable11','window11']].rename(
                                    columns={'split_x':'panel'}))


def analyze(z, dest):
    def out(name, result):
        pd.DataFrame(result).to_csv(dest/(name+'.csv'), index=False, float_format='%.12g')
    roster = table(z,'roster.csv').set_index('key',verify_integrity=True)
    panels = {p: roster.index[roster.panel.str.split('|').apply(lambda a: p in a)]
              for p in PANELS}
    assert len(roster) == 4390
    assert set(panels['New472'])-set(panels['New248']) == set(panels['Extra224'])
    assert roster.loc[panels['Extra224']].source.eq('YAHOO').all()
    scores = table(z,'rank/rank.csv.gz')
    assert scores.status.value_counts().to_dict() == {'OK':337054,'NO_CLASS':40656}
    assert scores.check.abs().max() < 1e-9
    assert not scores.duplicated(['key','arm','smooth']).any()
    score = scores[scores.smooth=='NONE'].pivot(index='key',columns='arm',values='VUS-PR')
    delta = score.sub(score.M2,axis=0)
    m2 = scores[(scores.arm=='M2') & (scores.smooth=='NONE')].set_index('key')
    assert score.index.is_unique and len(score)==3110
    ledger = table(z,'alarm/alarms.csv.gz')
    assert (ledger.tp11+ledger.fn11).eq(ledger.N).all()
    ledger = ledger[ledger.arm.isin(['M2',L,'N0'])]
    alarms = {(a,s,b):g.set_index('key',verify_integrity=True)
              for (a,s,b),g in ledger.groupby(['arm','smooth','alpha'])}
    base = alarms['M2','Bi','0.1']
    changes = table(z,'rank/rank_changes.csv.gz')
    moves = changes[changes.level=='B'].set_index(['arm','key'],verify_integrity=True)
    aligned, shifted = moves.loc[L], moves.loc['W2_SHIFT4']
    changes = changes[changes.arm.isin(['M2',L])]
    assert changes.new.eq(changes.lost).all()
    assert changes.retained.add(changes.new).eq(changes.budget).all()
    events = table(z,'alarm/events.csv.gz')
    near = table(z,'local/near.csv.gz')
    slots = table(z,'local/slots.csv.gz')
    assert events.groupby('key').size().reindex(base.index,fill_value=0).eq(base.N).all()
    replay(slots, events, near, roster, panels, out)
    chunks = table(z,'local/windows.csv.gz', chunksize=150000)
    controls = {prefix:[f'{prefix}{i:02d}_LOCK2' for i in range(20)]
                for prefix in ['L4RAND','SWITCH_RAND','RAND']}
    keep = ARMS + sum(controls.values(), [])
    loc = pd.concat([t[(t.smooth=='Bi') & (t.alpha=='0.1') & (t.budget=='K') &
                       t.arm.isin(keep)] for t in chunks])
    assert not loc.duplicated(['key','arm']).any() and len(loc)==len(score)*len(keep)
    assert (loc.normal+loc.repeat+loc.short+loc.long).eq(loc.slots).all()
    assert loc.groupby('key')[['slots','points']].nunique().eq(1).all().all()
    w = {a:g.set_index('key') for a,g in loc.groupby('arm')}
    for arm, col in zip([A,B,C,D], ['A','B','C_lock','D']):
        for cat, mask in [('long', events.length_bin.eq('long')),
                          ('short', events.length_bin.ne('long')),
                          ('single', events.length_bin.eq('one'))]:
            hits = events.loc[mask].groupby('key')[col].sum()
            assert hits.reindex(w[arm].index,fill_value=0).eq(w[arm][cat]).all()
    frozen = table(z,'stats/paired.csv').set_index(['panel','endpoint','left','right'])
    assert len(frozen)==3436 and frozen.index.is_unique
    paired, sources, location, risk, strata, joint, tails = [], [], [], [], [], [], []
    diffs = pd.DataFrame(index=score.index)
    for sm,metric in [('NONE','VUS-PR'),('NONE','AP'),('NONE','full'),
                      ('Bi','VUS-PR'),('CAP240','VUS-PR')]:
        g=scores[(scores.smooth==sm)&scores.arm.isin(['M2',L])]
        x=g.pivot(index='key',columns='arm',values=metric)
        diffs[sm+'_'+metric] = x[L]-x.M2
    for level in ['B','half']:
        g=changes[changes.level==level]
        for col in ['new','new_anom','lost_anom','far','fragments','long_missed',
                    'new_short','lost_short','one_rank_sum']:
            x=g.pivot(index='key',columns='arm',values=col)
            diffs[level+'_'+col]=x[L]-x.M2
    diffs['D_minus_C_short']=w[D].short-w[C].short
    diffs['D_minus_C_normal']=w[D].normal-w[C].normal
    diffs['C_minus_A_short']=w[C].short-w[A].short
    routing, summary, order_stats, protection = [], [], [], []
    trials = []
    for p,ix in panels.items():
        m = roster.loc[ix]
        for prefix, arms in controls.items():
            for col in ['short','single','long','pair','normal','repeat','all_match']:
                totals = [w[arm].loc[ix,col].sum() for arm in arms]
                trials.append(dict(panel=p,control=prefix,metric=col,minimum=min(totals),
                                   mean=np.mean(totals),maximum=max(totals)))

        sampler = Paired(m)
        def report(tag, left, right, draws):
            boot, loo = draws[1:10001], draws[10001:]
            lo,hi = np.nanpercentile(boot,[2.5,97.5])
            entry = (p,tag,left,right)
            checked = entry in frozen.index
            if checked:
                f=frozen.loc[entry]
                assert abs(draws[0]-float(f.delta)) < 1e-10, entry
                if sampler.real:
                    np.testing.assert_allclose([lo,hi,loo.min()], [f.lower,f.upper,f.min_leave_one],
                                               rtol=0, atol=1e-10, err_msg=str(entry))
            paired.append(dict(panel=p,endpoint=tag,left=left,right=right,delta=draws[0],
                               lower=lo,upper=hi,min_loo=np.nanmin(loo) if np.isfinite(loo).any() else np.nan,valid=np.isfinite(boot).sum(),
                               max_loo=np.nanmax(loo) if np.isfinite(loo).any() else np.nan,
                               assessable=len(sampler.groups)>1 and np.isfinite(draws).all(),
                               stable_up=len(sampler.groups)>1 and np.isfinite(draws).all()
                               and min(draws[0],lo,loo.min())>0,
                               published_contrast=checked))
        # Whole-file selectors only. No reranking a mixture from aggregate metrics.
        # Retrospective search ledger, not pre-registered or deployment-eligible.
        selectors = {}
        for k in ['movement','new','fragments','change','up_count','down_count']:
            for op in ['lt','gt']:
                selectors[k+'_'+op] = getattr(aligned[k], op)(shifted[k])
        frag_diff = aligned.fragments - moves.loc['M2'].fragments
        width = aligned.budget / moves.loc['M2'].fragments.replace(0,np.nan)
        rate = aligned.new / aligned.budget.replace(0,np.nan)
        selectors.update(width60=width<=60, width120=width<=120,
                         frag_le0=frag_diff<=0, T24k=base['T']<=24000,
                         frag_rel=frag_diff<=moves.loc['M2'].fragments,
                         frag_rel_or_width60=(frag_diff<=moves.loc['M2'].fragments)|(width<=60),
                         alarm240=base.points/(base.fp11+base.tp11).replace(0,np.nan)<=240,
                         rate05=rate<.05, rate10=rate<.1, rate_gt10=rate>.1, width_lt200=width<200)
        for tag,active in selectors.items():
            v=delta[L].where(active,0).where(delta[L].notna())
            draws=sampler.ratio(v.fillna(0),v.notna().astype(int))
            routing.append(dict(panel=p,condition=tag,active=int(active.reindex(ix)[v.loc[ix].notna()].sum()),
                                n=v.loc[ix].count(),delta=draws[0],
                                low=np.percentile(draws[1:10001],2.5),
                                high=np.percentile(draws[1:10001],97.5),
                                min_loo=draws[10001:].min()))
        if sampler.real and len(sampler.groups)>1:
            # Post-hoc whole-file choice. Recompute nonlinear F1 from chosen alarms.
            use_l4=selectors['frag_le0'].loc[ix]
            diag=dict(panel=p,files=len(ix),accepted=int(use_l4.sum()))
            for metric in diffs.columns[:5]:
                diag[metric]=diffs.loc[ix,metric].where(use_l4,0).mean()
            for sm in ['Bi','CAP240']:
                def arm_rows(arm):
                    return [alarms[arm,sm,b].loc[ix] for b in ['0.1','0.01','0.001']]
                raw=arm_rows('M2')
                selected=[f.where(~use_l4,other=g,axis=0) for f,g in zip(raw,arm_rows(L))]
                for fld in ['fp','normal','shortC','longC','shortP','longP']:
                    diag[sm+'_'+fld]=int((selected[0][fld]-raw[0][fld]).sum())
                for suf in ['', '11']:
                    f1=sampler.f1(selected,suf,True)-sampler.f1(raw,suf,True)
                    diag[sm+'_F1'+suf+'_max']=f1[0]
            protection.append(diag)
        for col in diffs.columns[:5]:
            vals=diffs[col]
            report(col,'M2',L,sampler.ratio(vals.fillna(0),vals.notna().astype(int)))
        for alt in ['V4_BOTH','W2_NATIVE','W2_SHIFT4','W2_UP4','W2_L8','W2_L12','W2_L4_12','R_A']:
            vals=score[L]-score[alt]
            assert vals.notna().equals(score.M2.notna())
            report('NONE_VUS-PR',alt,L,sampler.ratio(vals.fillna(0),vals.notna().astype(int)))
        for left,right in [(A,C),(A,B),(C,D),(B,D),(C,'L4_12_LOCK2'),(D,'L4_12_LOCK2'),
                           (C,'SWITCH_LOCK2'),(C,'FIX4_LOCK2'),(C,'L4_S_LOCK2')]:
            for tag,metric,den in [('loc_S','short','short'),('loc_window','all_match','N'),
                                   ('loc_normal','normal','T')]:
                report(tag,left,right,sampler.ratio(w[right][metric]-w[left][metric],base[den]))
        report('loc_interaction','B+C','D+A',sampler.ratio(
            w[D].short+w[A].short-w[B].short-w[C].short,base.short))
        for sm in ['Bi','CAP240']:
            for alpha in ['0.1','K_M2']:
                for arm in ['M2',L]:
                    tab=alarms[arm,sm,alpha].loc[ix]
                    risk.append(dict(panel=p,smooth=sm,budget=alpha,arm=arm,**tab[
                        ['points','normal','fp','fn','shortC','longC','shortP','longP','oneP']].sum().to_dict()))
            if sampler.real:
                for suffix in ['','11']:
                    for max_flag in [False,True]:
                        def value(arm):
                            return sampler.f1([alarms[arm,sm,q] for q in ['0.1','0.01','0.001']],
                                              suffix,max_flag)
                        tag=sm+'_F1'+('_11' if suffix else '')+('_max' if max_flag else '_fixed')
                        report(tag,'M2',L,value(L)-value('M2'))
        for arm in ARMS:
            t = w[arm]
            cols=['slots','short','single','long','pair','normal','repeat','all_match','short_match']
            location.append(dict(panel=p,arm=arm,**t.loc[ix,cols].sum().to_dict()))
        for a0 in ['M2','N0','V4_BOTH',L,'W2_UP4','W2_L4_12','W2_NATIVE',
                   'W2_L8','W2_L12','W2_SHIFT4','R','R_A']:
            v=score.loc[ix,a0]
            if v.notna().sum()!=score.loc[ix,'M2'].notna().sum():
                continue
            summary.append(dict(panel=p,arm=a0,files=len(v),valid=v.count(),
                                NONE_VUS_PR=v.mean(),vs_M2=delta.loc[ix,a0].mean()))
        tmp=slots[slots.key.isin(ix)&slots.arm.isin([C,D])]
        for (arm,j),t in tmp.groupby(['arm','seed_order']):
            order_stats.append(dict(panel=p,arm=arm,order=j,slots=len(t),normal=t.normal.sum()))
        a=diffs.loc[ix].dropna(subset=['NONE_VUS-PR'])
        val=a['NONE_VUS-PR']
        for (dr,dl),g in a.groupby([np.sign(val.where(val.abs()>1e-12,0)),
                                     np.sign(a.D_minus_C_short)]):
            joint.append(dict(panel=p,rank_sign=int(dr),location_sign=int(dl),
                              files=len(g),rank_sum=g['NONE_VUS-PR'].sum(),
                              short_sum=g.D_minus_C_short.sum()))
        for group,g in a.groupby(m.source if sampler.real else m.variant):
            k=g.index
            v=val.loc[k]
            result=dict(panel=p,group=group,n=len(k),wins=(v>1e-12).sum(),
                        losses=(v < -1e-12).sum(),T_median=base.loc[k,'T'].median(),
                        w_median=m2.loc[k,'w'].median(),single=base.loc[k,'single'].sum(),
                        long=base.loc[k,'long'].sum(),N=base.loc[k,'N'].sum(),
                        M2=score.loc[k,'M2'].mean(),median=v.median(),share=v.sum()/val.sum(),
                        **g.iloc[:,:5].mean().to_dict(),**g.iloc[:,5:].sum().to_dict())
            result['accepted_no_extra_frag']=int(selectors['frag_le0'].loc[k].sum())
            result['delta_no_extra_frag']=v.where(selectors['frag_le0'].loc[k],0).mean()
            for alt in ['W2_UP4','W2_SHIFT4','W2_L8','W2_L12','W2_L4_12','V4_BOTH']:
                result['delta_'+alt]=delta.loc[k,alt].mean()
            sources.append(result)
        if p in ['U350','New472']:
            for src in ['UCR','YAHOO']:
                q=base.loc[m.index[m.source==src]]
                if src=='UCR':
                    assert q.N.eq(1).all()
                    length=q['T']-q.negatives
                    bins={'duration':pd.cut(length,[0,60,240,1000,np.inf]),
                          'T':pd.cut(q['T'],[0,10000,24000,100000,np.inf]),
                          'joint':(length>60).map({True:'long',False:'short'})+
                                  (q['T']>24000).map({True:'_T_gt24k',False:'_T_le24k'})}
                else:
                    bins={'has_single':q.single>0,'all_single':q.single==q.N}
                for name,category in bins.items():
                    for b0,t in q.groupby(category,observed=True):
                        v=a.loc[t.index]
                        strata.append(dict(panel=p,source=src,partition=name,group=b0,n=len(t),
                                           **v.iloc[:,:5].mean().to_dict(),
                                           **v.iloc[:,5:].sum().to_dict()))
            srcdelta=val.groupby(m.source).sum().sort_values(ascending=False)
            for j in range(min(5,len(srcdelta))):
                omitted=list(srcdelta.index[:j])
                rem=val[~m.source.reindex(val.index).isin(omitted)]
                tails.append(dict(panel=p,removed='|'.join(omitted) or 'none',n=len(rem),
                                  delta=rem.mean(),source_equal=rem.groupby(m.source).mean().mean()))
    for name,rows in [('random',trials),('protection',protection),('routing',routing),('rank',summary),('peak_order',order_stats),
                      ('paired',paired),('profiles',sources),('location',location),
                      ('alarms',risk),('strata',strata),('joint',joint),('omissions',tails)]:
        out(name,rows)
    print('PASS',len(score),'scored files,',len(events),'events,',len(slots),'slots,',
          len(paired),'contrasts,',sum(x['published_contrast'] for x in paired),'matched estimates')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Unexpected VP2 release archive')
    args.dest.mkdir(parents=True,exist_ok=False)
    with ZipFile(args.archive) as archive:
        analyze(archive,args.dest)
