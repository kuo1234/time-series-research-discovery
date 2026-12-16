"""Read-only review of PR 123 at 1ed6d33. Run with Python 3, NumPy and pandas.
Usage: python pr123_rereview.py /path/to/stage12 [s12_period_point_scores.tar.zst]
Optional archive needs zstd. All analysis uses posted outputs, no model or project imports.
"""
from pathlib import Path
import hashlib
import io
import json
import math
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
xdir = root / 'S12_X'
per = root / 'S12_PERIOD'
series = pd.read_csv(per/'series.csv', float_precision='round_trip').set_index('id')
pilot = pd.read_csv(xdir/'A/series.csv').set_index('id')
pilot['num'] = pilot.index.str.split('::').str[-1].str[:3]
pilot['group'] = series.loc[pilot.index, 'group_id']


def bs(g):
    r = np.random.default_rng(202712161000)
    dist = g[r.integers(len(g), size=(10000, len(g)))].mean(axis=1)
    return np.array([g.mean(), *np.quantile(dist, [.025, .975])])


def period_cells():
    comps = json.loads((per/'results.json').read_text())['comparisons']
    count = 0
    for h in ['', 'dev', 'validation']:
        for s in ['', 'UCR', 'TSB-SINGLE', 'TSB-MULTI']:
            df = series
            if h:
                df = df[df.half == h]
            if s:
                df = df[df.stratum == s]
            scope = '/'.join(filter(None, (h,s))) or 'all'
            for key, metrics in comps[scope].items():
                a, b = key.split(' − ')
                for metric, c in metrics.items():
                    d = (df[a+'_'+metric] - df[b+'_'+metric]).dropna()
                    v = d.groupby(df.group_id).mean().to_numpy()
                    assert (len(d),len(v)) == (c['n'],c['groups'])
                    assert np.allclose(bs(v), [c[k] for k in ['estimate','lo','hi']], rtol=0, atol=1e-12)
                    count += 1
    print('PERIOD estimate, CI, n and groups verified', count)
    assert count == 144


def select(s,w):
    m = np.lib.stride_tricks.sliding_window_view(s,w)[::60].mean(axis=1)
    starts = np.arange(len(m))*60
    k = math.ceil(len(m)*.01)
    keep = []
    for i in np.lexsort((starts,-m)):
        if all(abs(starts[i]-z) >= (w+1)//2 for z in keep):
            keep.append(int(starts[i]))
            if len(keep) == k:
                return keep
    raise ValueError('Budget not filled')


def overlap(starts, w, events):
    edges = np.asarray(events).reshape(-1,2)
    st = np.asarray(starts)[:,None]
    return (st < edges[:,1]) & (st+w > edges[:,0])


def replay(path):
    with open(path, 'rb') as f:
        sha = hashlib.sha256()
        for chunk in iter(lambda:f.read(2**20),b''):
            sha.update(chunk)
        assert sha.hexdigest() == '497a577105b91cb3eaceb43eba05e2f354629e118b930553fac8cdb07af7cca8'
    orig = {sid:(ev,al['mean']) for sid,ev,al in map(json.loads,(xdir/'pooling/alerts.jsonl').read_text().splitlines())}
    lookup = {hashlib.sha256(i.encode()).hexdigest()[:24]:i for i in series.index}
    assert len(lookup) == len(orig) == 559
    picks, native, clipped, cross = {}, {}, {}, {}
    with subprocess.Popen(['zstd','-dc',str(path)], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode='r|') as tf:
            for m in tf:
                name = Path(m.name)
                if name.suffix != '.npy' or name.parent.name not in lookup:
                    continue
                sid, arm = lookup[name.parent.name], name.stem
                row = series.loc[sid]
                if row[arm+'_status'] == 'insufficient':
                    continue
                ev, old = orig[sid]
                a = np.load(io.BytesIO(tf.extractfile(m).read()), allow_pickle=False).astype(float)
                if arm == 'FIX240':
                    a = a[row.train_end:]
                assert len(ev) == row.test_events and a.shape == (row.test_points,) and np.isfinite(a).all()
                w = 240 if arm.startswith('FIX') else int(row[arm.split('-')[0]])
                common = select(a,240)
                if arm == 'FIX240':
                    assert common == old
                if not ev:
                    continue
                for var in {'FIX240':['PER1','PERk'],'FIX240-PREF':['PERk-PREF']}.get(arm,[]):
                    if row[var+'_status']=='ok':
                        size = int(row[var.split('-')[0]])
                        cross[sid,var] = overlap(select(a,size),size,ev).any(axis=0)
                active = common if w==240 else select(a,w)
                raw = overlap(active,w,ev).any(axis=0)
                assert abs(raw.mean()-row[arm+'_recall']) < 1e-12
                native[sid,arm] = raw
                picks[sid,arm] = overlap(common,240,ev)
                # Sensitivity to the A/B right endpoint. Only count series retaining every event.
                stop = len(a) - row['T'] % 60
                if ev[-1][1] <= stop:
                    clipped[sid,arm] = overlap(select(a[:stop],240),240,ev).any(axis=0)
        proc.stdout.read()
    assert proc.returncode == 0
    print('Verified FIX240 alarm lists 559, native recalls',len(native))
    reliable = pd.read_csv(root/'S12_TAXONOMY/full/events.csv',usecols=['id','period']).drop_duplicates('id').set_index('id')
    for arm,base in [('PER1','FIX240'),('PERk','FIX240'),('PERk-PREF','FIX240-PREF')]:
        rows = []
        for sid,r in series.iterrows():
            if r[arm+'_status']!='ok' or r[base+'_status']!='ok':
                continue
            ma, mb = picks[sid,arm],picks[sid,base]
            assert ma.shape == mb.shape
            a,b = ma.any(axis=0),mb.any(axis=0)
            na = native[sid,arm]
            clip = clipped[sid,arm].mean()-clipped[sid,base].mean() if (sid,arm) in clipped else np.nan
            rows.append(dict(group=r.group_id,id=sid,half=r.half,stratum=r.stratum,p=r.P0,
                         a=a.mean(),b=b.mean(),d=a.mean()-b.mean(),native=na.mean()-b.mean(),
                         grid=cross[sid,arm].mean()-b.mean(),matched=na.mean()-cross[sid,arm].mean(),
                         gain=(a&~b).sum(),loss=(b&~a).sum(),fa=(~ma.any(axis=1)).sum(),
                         fb=(~mb.any(axis=1)).sum(),k=len(ma),clip=clip,n=len(a),
                         hits_a=a.sum(),hits_b=b.sum(),period=reliable.at[sid,'period'] if sid in reliable.index else '-'))
        d = pd.DataFrame(rows)
        print(arm,'versus',base)
        for name in ['grid','matched','native','d']:
            print(name,np.round(bs(d.groupby('group')[name].mean().to_numpy())*100,4))
        if arm=='PER1':
            print('UCR discordant series',d[(d.stratum=='UCR') & (d.d!=0)][['id','group','p','d']].to_string(index=False))
        for name,q in [('all',d),('dev',d[d.half=='dev']),('validation',d[d.half=='validation']),
                       ('excl pilot groups',d[~d.group.isin(pilot.group)]),
                       ('ACF-Welch',d[d.period=='consistent']),
                       ('p<240',d[d.p<240]),('p>240',d[d.p>240]),*d.groupby('stratum')]:
            if q.empty:
                continue
            g = q.groupby('group')[['a','b','d','native','clip']].mean()
            print(name,len(q),len(g),'base/arm %',np.round(g[['b','a']].mean().values*100,3),
                  'native pp',round(100*g.native.mean(),3),'common pp',np.round(100*bs(g.d.to_numpy()),3),
                  'clipped n/d',q['clip'].count(),round(100*g['clip'].mean(),3),
                  'events/hits_b/hits_a/+/-/k/fa_b/fa_a',q[['n','hits_b','hits_a','gain','loss','k','fb','fa']].sum().tolist())

def ab_rows():
    frames = []
    for f in ['A/a_events','B/b_events','B/fusion']:
        t = pd.read_csv(xdir/(f+'.csv'),dtype={'selected':str})
        t['key'] = t.rep+'/'+t.arm if 'rep' in t else t.arm
        t = t[t.hit.notna() & (t.arm!='C15_S60_PER1')].join(pilot[['num','start','end','train_end','T','group','family']], on='id')
        for r in t.itertuples():
            chosen = np.array(list(map(int,r.selected.split(','))))
            assert r.n_cand == (r.T//60*60-r.train_end-240)//60+1
            assert len(chosen)==r.budget==math.ceil(.01*r.n_cand)
            assert all((chosen>=0)&(chosen%60==0)&(chosen<r.n_cand*60))
            assert (np.diff(np.sort(chosen))>=120).all()
            hits = overlap(chosen,240,[(r.start-r.train_end,r.end-r.train_end)])[:,0]
            assert r.hit == hits.any() == (0 < r.ath <= r.budget)
            assert r.false_alarms_in_budget == (~hits).sum()
        print('Selected rows checked',f,len(t))
        frames.append(t[t.num!='134'])
    return pd.concat(frames).set_index(['key','num']).sort_index()


def describe_ab(t):
    base = t.loc['A0']
    print('Groups',base.group.to_dict())
    fields = ['hit','AUC','VUS','tmax_fp_per10k','t99_fp_per10k','tmax_event_over','t99_event_over']
    keys = ['A0','W240_Srel','C15_Srel','C7.5_Srel','C15_ALN','W240/OM-IND','W240/OM-PERM',
            'W240/OM-FIX','W240/B0+OM-FIX/mean','C15/A0+OM-FIX/mean','C15-L6/A0+OM-FIX/mean',
            'C15/OM-SHIFT','C15/PH10', *['C15/SOFT'+s for s in ['0','0.25','0.5','1','2','4']]]
    print('AB counts / AP VUS / max and p99 percent / threshold hits / normal alerts / gain loss / K sensitivities')
    for name in keys:
        u = t.loc[name]
        delta = u.hit-base.hit
        ss = u[fields].mean()
        print(name,int(u.hit.sum()),np.round([ss.AUC,ss.VUS,ss.tmax_fp_per10k/100,ss.t99_fp_per10k/100],4),
              int(u.tmax_event_over.sum()),int(u.t99_event_over.sum()),int(u.false_alarms_in_budget.sum()),
              '+',','.join(delta[delta>0].index),'-',','.join(delta[delta<0].index),
              [int(((u.ath>0)&(u.ath<=np.ceil(p*u.n_cand))).sum()) for p in [.005,.01,.02,.05]])
    kk = [k for k,q in t.groupby(level=0) if len(q)==11]
    full=t.loc[kk]
    hits = full.hit.groupby(level=0).sum()
    print('Full configurations',len(kk),'frequency of hits',hits.value_counts().to_dict())
    print('At least six and no loss', sum(hits[k]>=6 and (t.loc[k].hit>=base.hit).all() for k in kk))
    for key,ref in [('C7.5_Srel','W240_Srel'),('C15_Srel','W240_Srel'),('C15/SOFT0.25','C15_Srel'),
                    ('C15/SOFT0.25','A0'),('C15-L6/A0+OM-FIX/mean','C15/A0+OM-FIX/mean')]:
        v = t.loc[key][fields]-t.loc[ref][fields]
        print(key,'vs',ref)
        print(v[['hit','AUC','VUS','t99_fp_per10k']].round(4).to_string())
        print('Group macro delta and leave-one-group-out range')
        g = v.groupby(base.group).mean()
        l = (g.sum()-g)/(len(g)-1)
        print(pd.DataFrame([g.mean(),l.min(),l.max()])[['hit','AUC','VUS']].round(4).to_string())


def assess_c():
    cd = xdir/'C/v2'
    live = pd.read_csv(cd/'online.csv',dtype={'id':str})
    off = pd.read_csv(cd/'decisions.csv',dtype={'id':str})
    for r in off.itertuples():
        starts = np.array(list(map(int,r.selected_starts.split())))
        assert len(starts)==r.K and (np.diff(np.sort(starts))>=120).all()
        touched = (starts <= r.b_inclusive) & (starts+240>r.a)
        assert touched.any()==r.hit and (~touched).sum()==r.normal_windows
    print('C offline decisions checked',len(off))
    out = []
    for r in live.itertuples():
        info = json.loads((cd/'artifacts'/(r.id+'.json')).read_text())
        with np.load(cd/'artifacts'/(r.id+'.npz')) as a:
            e = a['e_'+r.anchor]
            scores = a['C1s_'+r.anchor]
        starts = np.arange(info['cut'], info['hi']-239, 60)
        starts = starts[starts >= info['lo']]
        ready = e[np.searchsorted(e, starts+239, side='right')]-1
        touched = (starts <= r.b_inclusive) & (starts+240>r.a)
        earliest = int(ready[touched].min())
        span = r.b_inclusive-r.a+1
        ok = pd.notna(r.theta)
        possible = earliest <= r.b_inclusive
        fired, near = None,None
        if ok:
            expanded = np.repeat(scores, np.diff(e))
            def means(st):
                return np.lib.stride_tricks.sliding_window_view(expanded,240)[st-e[0]].mean(axis=1)
            nr = info['r_'+r.anchor]
            first = np.where(np.isfinite(scores[:nr]))[0][0]
            cal = means(np.arange(e[first],e[nr]-239,60))
            assert np.isclose(r.theta,np.nanmax(cal))
            values = means(starts)
            # Reproduce cumulative-sum rounding on comparisons exactly at theta.
            sl = expanded[info['lo']-e[0]:info['hi']-e[0]].astype(float)
            acc = np.r_[0.,np.cumsum(sl)]
            ix = starts-info['lo']
            original = (acc[ix+240]-acc[ix])/240
            assert np.allclose(values,original,rtol=1e-6)
            alarms = []
            for j in np.where(original > r.theta)[0]:
                if not alarms or starts[j] >= starts[alarms[-1]]+120:
                    alarms.append(j)
            assert (~touched[alarms]).sum() == r.nonoverlap_alarms
            assert [(int(starts[j]),int(ready[j])) for j in alarms] == [tuple(map(int,x.split(':'))) for x in str(r.start_publish).split()]
            fired = int(any(touched[j] and ready[j]<=r.b_inclusive for j in alarms))
            near = int(np.sum(touched & (ready<=r.b_inclusive) & (original>r.theta)))
            assert fired == r.in_event
        out.append([r.id,r.anchor,span,earliest,earliest-r.a,ok,possible,near,fired,r.nonoverlap_alarms])
    d = pd.DataFrame(out,columns='id anchor span earliest delay cal possible above timely fa'.split())
    print(d.to_string(index=False))
    print(d[d.cal].groupby('anchor')[['possible','timely','fa']].sum())
    print('Nonoverlap 081+189',d.loc[d.id.isin(['081','189']),'fa'].sum())


def fixture():
    fdir=xdir/'fixture/v2'
    data=pd.DataFrame(json.loads((fdir/'results.json').read_text())['window'])
    out=[]
    for cfg, rows in data.groupby('cfg'):
        p=int(cfg[1:4])
        path=fdir/'fixed'/(cfg+'.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads(path.with_suffix('.json').read_text())['points']
        with np.load(path) as z:
            pts={k:z[k] for k in z.files}
        for m, f in rows.groupby('method'):
            def pt(n):
                return pts[n+'|'+m]
            cal=np.concatenate([pt(f'C{i}')[p:-p] for i in range(4)])
            tau=np.sort(cal)[-1-len(cal)//100]
            for r in f.itertuples():
                assert r.threshold==float(tau) and (pt(r.name)[p:-p]>tau).sum()==r.exc
            for r in f[f.kind=='swap'].itertuples():
                a,b=r.event
                rot=r.name.replace('_swap_','_rotation_')
                norm=r.name.replace('_swap_','_normal_').rsplit('_e',1)[0]
                s,rot_s,normal=(pt(x)[a:b] for x in [r.name,rot,norm])
                top = p+60*np.argmax(np.lib.stride_tricks.sliding_window_view(pt(r.name)[p:-p],240)[::60].mean(axis=1))
                assert top==r.start and (top<b and top+240>a)==r.top1 and (s.max()>tau)==r.hit
                out.append([m,r.name,r.top1,r.hit,rot_s.max()>tau,normal.max()>tau,
                            s.max()>rot_s.max(),s.max()>tau>=rot_s.max()])
    pairs=pd.DataFrame(out,columns='method name top swap rot normal stronger only'.split())
    print('Fixture counts, swap vs rotation and normal on the same half-cycle interval')
    print(pairs.groupby('method').sum(numeric_only=True))
    jit=data[data.kind=='jitter'].copy()
    jit['over']=100*jit.exc/jit.points
    print('Jitter %, sequence mean')
    print(jit.groupby('method').over.mean().round(3))


def fusion_cases(t):
    """Compare actual fused selections against both single-branch selections."""
    base = t.loc['A0']
    print('Fusion: stand-alone and fused hits, changes vs A0, joint-only hits, ranks for 189')
    for rep in ('C15', 'C15-L6'):
        for arm in ('OM-FIX', 'ORD-FIX'):
            second = t.loc[f'{rep}/{arm}'].reindex(base.index)
            for how in ('mean', 'max'):
                key = f'{rep}/A0+{arm}/{how}'
                fused = t.loc[key].reindex(base.index)
                for other in (second, fused):
                    assert other.id.equals(base.id)
                    assert (other.budget == base.budget).all()
                    assert (other.n_cand == base.n_cand).all()
                gained = (fused.hit == 1) & (base.hit == 0)
                lost = (fused.hit == 0) & (base.hit == 1)
                joint = gained & (second.hit == 0)
                ranks = [int(x.at['189', 'ath']) for x in (base, second, fused)]
                print(key, 'budget', int(fused.budget.sum()),
                      'solo', second.index[second.hit == 1].tolist(),
                      'fused', int(fused.hit.sum()),
                      'gained', base.index[gained].tolist(),
                      'lost', base.index[lost].tolist(),
                      'joint-only', base.index[joint].tolist(),
                      'ranks', ranks, 'K', int(fused.at['189', 'budget']))


def coverage():
    """Match each original injection to the corrected policy by arm and event."""
    copies = pd.read_csv(root / 'S12_PROBES/coverage/copies.csv')
    keys = ['arm', 'id', 'kind']
    old = copies[copies.config == 'L60'].set_index(keys, verify_integrity=True)
    use = (copies.config == 'SP') | ((copies.config == 'L60') & (copies.short == 0))
    new = copies[use].set_index(keys, verify_integrity=True)
    assert new.index.sort_values().equals(old.index.sort_values())
    new = new.reindex(old.index)
    assert (new.stride == np.minimum(60, new.p)).all()
    assert (new.cal_ok == 1).all()
    assert (new.scored_n > 0).all()
    print('P4 corrected injections with scores per arm', new.groupby(level='arm').size().to_dict())
    missing = old.scored_n == 0
    print('P4 previously unscored, now scored', new[missing].groupby(level=['arm', 'kind']).size().to_dict())
    for label, rows in [('original', old), ('corrected', new)]:
        spike = rows.xs(('V0-PER', 'SPIKE'), level=('arm', 'kind'))
        groups = spike[spike.short == 1].groupby('group_id')[['detected', 'enc_per_k']].mean()
        print('P4 short SPIKE', label, 'groups', len(groups), groups.mean().to_dict())


def audit_extra(t):
    d = pd.read_csv(root/'S12_PROBES/P4.csv')
    q = d[(d.expert=='V0-PER')&(d.p<60)&(d.kind=='SPIKE')&d.a.notna()]
    assert ((q.valid==0)==(q.a%60>=q.p)).all()
    print('P4 original policy short period SPIKE uncovered/total',(q.valid==0).sum(),len(q))
    stat=json.loads((xdir/'B/b_stats.json').read_text())
    for row in stat.values():
        assert row['version']=='B-v2-20261216'
        assert all(row['hist'][k]==row['hist']['PH10'] for k in ['RANDM0','RANDM1','RANDM2','SHUF0','SHUF1'])
    print('B histogram groups',len(stat))
    for path in (xdir/'fixture/v2/fixed').glob('*.json'):
        n=json.loads(path.read_text())['n_ref']
        print(path.stem,'refs, capacity, S7 divisor',n,math.ceil(.3*n),math.ceil(float(np.float32(n)*np.float32(.3))))
    print('Query counts where FP32 x30 count differs from exact ceil, one layer per representation')
    for name,row in json.loads((xdir/'B/views.json').read_text()).items():
        if '-' in name:
            continue
        n=np.array(row['legal'])
        i=np.ceil(n.astype('float32')*np.float32(.3))!=(3*n+9)//10
        if i.any():
            print(name,i.sum(),len(i),np.unique(n[i]))
    sub=t[t.rep.notna() & ~t.arm.str.contains('+',regex=False)]
    b=sub.groupby(level=0).agg({'hit':'sum','AUC':'mean','VUS':'mean','t99_fp_points':'sum'})
    print('B single-branch rows',len(b),'max AP / VUS',b.AUC.idxmax(),b.VUS.idxmax())
    print(b[b.hit>=7].to_string())
    v=t.loc['A0']
    den=v['T']//60*60-v.train_end-(v.end-v.start)
    print('AB normal points',den.sum())
    keys=['A0','W240_Srel','C15_Srel','C7.5_Srel','C15/SOFT0.25','C15/A0+OM-FIX/mean',
          'C15-L6/A0+OM-FIX/mean','C15/OM-SHIFT','C15-L6/OM-PERM', *b.index[b.hit>=7]]
    print('AP VUS, VUS except 797, macro and pooled p99 %, points, normal windows, views and added hits')
    for name in keys:
        s=t.loc[name]
        assert np.allclose(s.t99_fp_points*10000/den,s.t99_fp_per10k)
        print(name,np.round([s.AUC.mean(),s.VUS.mean(),s.drop('797').VUS.mean(),s.t99_fp_per10k.mean()/100,
                             s.t99_fp_points.sum()*100/den.sum()],5),int(s.t99_fp_points.sum()),
              int(s.false_alarms_in_budget.sum()),s.n_views.sum(min_count=1),s.index[s.hit>v.hit].tolist())
    print('Case details')
    for key in keys[:9]:
        print(key)
        print(t.loc[key].loc[['081','189','797','419','496','234'],['hit','budget','ath','t99_event_over','t99_fp_points','AUC','VUS']].round(6).to_string())


if __name__=='__main__':
    period_cells()
    t = ab_rows()
    fusion_cases(t)
    coverage()
    describe_ab(t)
    audit_extra(t)
    fixture()
    assess_c()
    if len(sys.argv)>2:
        replay(sys.argv[2])
