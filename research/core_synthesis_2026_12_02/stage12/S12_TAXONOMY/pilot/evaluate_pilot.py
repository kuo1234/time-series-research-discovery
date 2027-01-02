import csv
from pathlib import Path
from multiprocessing import Pool
from freeze import digest, write, LEVELS
from profile_cpu import np, key, load, hits, events
from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve
from TSB_AD.utils.slidingWindows import find_length_rank


def plot(r,x,a,b):
    import matplotlib.pyplot as plt
    p=int(r['P0'])
    fig,(full,zoom,bar)=plt.subplots(3,1,figsize=(10,5.6),height_ratios=[1,1.45,1.1],
                                    layout='constrained')
    full.plot(x,color='#355575',lw=.65)
    full.axvline(int(r['train_end']),color='grey',ls='--')
    full.axvline(a,color='#bc342b',lw=1)
    full.set(xlim=(0,len(x)),title=f"{r['id']}   |   {r['class']}")
    left,right=max(0,a-3*p),min(len(x),b+3*p)
    zoom.plot(np.arange(left,right),x[left:right],lw=1,color='#355575')
    zoom.set(xticks=np.arange((left+p-1)//p*p,right,p),xlim=(left,right),
             xlabel=f"Sample index   /   grid = P0 ({p})   /   event [{a}, {b})")
    zoom.grid(axis='x',ls=':',color='grey')
    for ax in (full,zoom):
        ax.axvspan(a,b,color='#f16c42',alpha=.3)
    if b-a<3:
        zoom.scatter([a],[x[a]],c='#bc342b',zorder=5)
    for i,(v,name,color) in enumerate([('z','z-normalized','#176e72'),('raw','Euclidean','#ca7332')]):
        vals=[float(r[k+'_'+v]) for k in LEVELS]
        bars=bar.bar(np.arange(3)+(i-.5)*.34,vals,width=.33,label=name,color=color)
        bar.bar_label(bars,fmt='%.2f',fontsize=9,padding=2)
    bar.set(ylim=(0,125),xticks=range(3),xticklabels=[f"{k}   m={r[k+'_m']}" for k in LEVELS],
            ylabel='Novelty percentile')
    bar.axhline(99,ls=':',color='#bc342b')
    bar.legend(loc='center left',bbox_to_anchor=(1,0.5))
    fig.savefig(f"plots/{r['id'].split('::')[1][:3]}.png",dpi=135)
    plt.close(fig)


def evaluate(r):
    sid=r['id']
    x,y=load(sid)
    cut=int(r['train_end'])
    ev=events(y,cut)
    a,b=ev[0]
    assert (a,b)==(int(r['start']),int(r['end']))
    test=y[cut:]
    win=int(find_length_rank(x[cut:,None],rank=1))
    with np.load(key(sid)+'.npz') as data:
        r['fallback']=int(data['fallback'])
        r['max_error']=float(data['err'])
        for arm in ['B0','PHASE','RAND']:
            points=data[arm].astype(float)
            score=points[cut:]
            r[arm+'_VUS']=float(generate_curve(test,score,win,'opt',250)[7])
            r[arm+'_AUC']=float(basic_metricor().metric_PR(test,score))
            r[arm+'_hit']=hits(points,y,cut,ev)[0]
            r[arm+'_pct']=float(100*np.mean(score<points[a:b].max()))
    assert int(r['hit'])==r['B0_hit']
    plot(r,x,a,b)
    return r


if __name__=='__main__':
    assert digest('pilot_classes.csv')==Path('pilot_classes.sha256').read_text().split()[0]
    classes={r['id']:r for r in csv.DictReader(open('pilot_classes.csv'))}
    rows=[{**r,**classes[r['id']]} for r in csv.DictReader(open('selected.csv'))]
    Path('plots').mkdir(exist_ok=True)
    with Pool(4) as pool:
        write('events.csv',pool.map(evaluate,rows))
