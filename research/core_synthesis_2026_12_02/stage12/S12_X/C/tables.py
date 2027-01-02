"""CPU only, no model, no raw series. Run from C/."""
import csv, json
from pathlib import Path
import numpy as np

root=Path('artifacts')
data={p.stem:json.loads(p.read_text()) for p in sorted(root.glob('*.json'))}
real=[k for k in data if k.isdigit()]
arms=sorted(data['alternate_0']['metrics'])


def write(name,rows):
    with open(name+'.csv','w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def avg(xs):
    v=[x for x in xs if x is not None]
    return round(float(np.mean(v)),6) if v else None


def summary():
    groups={g:[n for n in data if n.split('_')[0]==g] for g in
            ['alternate','missing','duplicate','stretch','compress','swap','normal','normalAB','jitter']}
    if real:
        assert len(real)==11
        groups.update(real=real,strict=['496','387','797','806'],supplement=['048','234','081','189'],
                      previous_hit=['001','419','780'])
        groups['shift']=[k+'_shift' for k in real]
    rows=[]
    for g,names in groups.items():
        for a in arms:
            keys=[n for n in names if a in data[n]['metrics']]
            if not keys:
                continue
            v=[data[n]['metrics'][a] for n in keys]
            rows.append(dict(group=g,arm=a,n=len(v),AP=avg([t.get('AP') for t in v]),
                VUS=avg([t.get('VUS') for t in v]),hits=sum(t['hit'] for t in v) if 'hit' in v[0] else None,
                gain=sum(t.get('delta_hit')==1 for t in v),loss=sum(t.get('delta_hit')==-1 for t in v),
                fp_points=sum(t['fp'] for t in v if t['fp'] is not None),
                calibrated=sum(t['fp'] is not None for t in v),delay=avg([t.get('delay') for t in v]),
                coverage=avg([t['coverage'] for t in v]),
                common=avg([(data[n]['hi']-data[n]['lo'])/(data[n]['T']-data[n]['cut']) for n in keys])))
    write('summary',rows)
    events=[]
    for n,d in data.items():
        if not d['event']:
            continue
        for a,t in d['metrics'].items():
            events.append(dict(id=n,group=d['group'],arm=a,lo=d['lo'],hi=d['hi'],event=d['event'],
                               candidates=d['candidates'],**{**t,'alerts':[i+d['lo'] for i in t['alerts']],
                               'nms_by':[i+d['lo'] for i in t['nms_by']]}))
    write('events',events)
    if real:
        pilot=json.loads(Path('pilot.json').read_text())
        paired=[]
        for n in real:
            base=pilot[n]['B0_common']
            for a,t in data[n]['metrics'].items():
                u=data[n+'_shift']['metrics'].get(a)
                paired.append(dict(id=n,arm=a,B0=base['hit'],delta_B0=t['hit']-base['hit'],
                    hit=t['hit'],shift_hit=u['hit'] if u else None,AP=t['AP'],
                    shift_AP=u['AP'] if u else None,VUS=t['VUS'],shift_VUS=u['VUS'] if u else None))
        write('anchor',paired)
    cost=[]
    for k in ['1','3','5']:
        for g in ['alternate','real','shift']:
            views=[data[n]['views'][k] for n in groups.get(g,[]) if k in data[n]['views']]
            if not views:
                continue
            count=sum(v['views'] for v in views)
            wall=sum(v['seconds'] for v in views)
            cost.append(dict(group=g,k=k,n=len(views),images=count,wall=wall,ips=count/wall,
                cpu=sum(v['cpu'] for v in views),gpu=sum(v['gpu_s'] for v in views),
                peak_gpu=max(v['peak_gpu'] for v in views),rss_kib=max(v['rss_kib'] for v in views),
                cache_bytes=sum(v['bytes'] for v in views)))
    write('cost',cost)
    pairs=[]
    for a in arms:
        for seed in range(4):
            x=np.load(root/f'alternate_{seed}.npz')[a]
            ref=np.load(root/f'normalAB_{seed}.npz')[a][12:].max()
            pairs.append(dict(arm=a,seed=seed,event=float(x[20]),control_max=float(ref),
                              exceeds=int(x[20]>ref),peak_lag=int(x[12:].argmax()-8)))
    write('paired',pairs)


def plots():
    import matplotlib.pyplot as plt
    ids=['alternate_0','stretch_1']+[n for n in ['496','387','081','189','797','806','048','419'] if n in real]
    fig,axs=plt.subplots(len(ids)//2,2,figsize=(12,len(ids)*1.5),squeeze=False,layout='constrained')
    for ax,n in zip(axs.flat,ids):
        d=data[n]
        a,b=d['event']
        p=d['p']
        ax.axvspan(a,b+1,color='orange',alpha=.35)
        ax.axvline(a,color='orange',lw=.8)
        f=np.load(root/(n+'.npz'))
        for arm in ['C0','C2','C3','L3']:
            v=f[arm].copy()
            v[:d['r']]=np.nan
            ax.stairs(v/np.nanmax(v),f['e'],label=arm,lw=1.35)
        ax.set(xlim=(max(d['lo'],a-4*p),min(d['hi'],b+6*p)),title=n+'   /   event '+str(a),
               ylim=(-.03,1.08),ylabel='score / test peak')
    axs[0,0].legend(ncol=4,fontsize=8)
    fig.savefig('traces.png',dpi=135)


if __name__=='__main__':
    summary()
    plots()
