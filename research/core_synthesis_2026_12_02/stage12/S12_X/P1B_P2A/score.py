import csv, hashlib, json, time
from pathlib import Path
import numpy as np


def unit(x):
    return x/np.maximum(1e-10,np.linalg.norm(x,axis=-1,keepdims=True))


def peak(z):
    g = z@z.T
    valid = np.diag(g)>.5
    scores = []
    for h in range(8,151):
        ok = valid[h:] & valid[:-h]
        scores.append(g.diagonal(h)[ok].mean() if ok.sum()>=50 else -2.)
    v = np.r_[-np.inf,scores,-np.inf]
    k = np.flatnonzero((v[1:-1]>=v[:-2]) & (v[1:-1]>=v[2:]) &
                       (v[1:-1]>=max(scores)-.05))[0]
    return (k+8)*4, float(scores[k])


def monitor(z, ready, lag, threshold):
    h = lag//4
    sim = (z[h:]*z[:-h]).sum(1)
    lost = recovered = None
    trace = []
    for end in range(1215,len(z)+1,15):
        value = float(sim[end-h-120:end-h].mean())
        at = int(ready[end-1])
        trace.append((at,value))
        if at<6000 and value<threshold and lost is None:
            lost = at
        if at>=6000 and lost and value>=threshold and recovered is None:
            recovered = at-6000
    return lost, recovered, trace


def recurrence(name,layer,c,s,arm):
    rng = np.random.default_rng(381)
    offset = 7 if arm=='shift' else 0
    use = (s-offset)%(240 if arm=='disjoint' else 60)==0
    if arm!='main':
        use &= s+240<=4800
    c,s = c[use],s[use]
    fit = s+240<=4800
    template = c[fit].mean(0)
    if arm=='position':
        c = rng.permutation(c)
    if arm=='template':
        c = np.broadcast_to(template,c.shape)
    # Keep the prefix frozen; never mix windows crossing 4800 into its fit.
    left = (s-offset)//4
    n = left[-1]+60
    z = np.zeros((n,896),np.float32)
    count = np.zeros(n,int)
    ready = np.full(n,-1)
    for i,start in enumerate(left):
        idx = start+np.arange(60)
        mask = (idx<1200)==fit[i]
        if arm=='odd':
            mask &= np.arange(60)//4%2==1
        dest = idx[mask]
        z[dest] += (c[i]-template)[np.arange(60)[mask]//4]
        count[dest] += 1
        ready[dest] = s[i]+239
    z = unit(z/np.maximum(count[:,None],1).astype('f'))
    if arm=='shuffle':
        rng.shuffle(z)
    prefix = z[:1200]
    estimates = [peak(block) for block in [prefix,prefix[:600],prefix[600:]]]
    lag,value = estimates[0]
    active = all(v>=.25 and abs(h-lag)<=max(8,.1*lag) for h,v in estimates)
    lost = recovery = None
    trace = []
    if active and len(z)>1200:
        assert np.all(np.diff(ready)>=0) and np.all(count>0)
        lost,recovery,trace = monitor(z,ready,lag,value/2)
    kind,p,_ = name.split('_')
    ratio = lag/int(p) if active and kind in ['base','harm'] else None
    return dict(name=name,layer=layer,arm=arm,lag=lag,peak=value,
                left=estimates[1][0],right=estimates[2][0],active=int(active),
                coverage=np.count_nonzero(count[:1200])/1200,
                effective=np.count_nonzero(np.linalg.norm(prefix,axis=1)>.5)/1200,
                ratio=ratio,lost=lost,recovery=recovery),count,ready,trace


def distances(q,bank):
    # Independent streams. Pair endpoints [1:] always refer to current window.
    center = unit(q[:,7])@unit(bank[:,7]).T
    sim = unit(q.mean(1))@unit(bank.mean(1)).T
    direct = (sim[:-1,:-1]+sim[1:,1:])/2
    reverse = (sim[:-1,1:]+sim[1:,:-1])/2
    return {k:1-v.max(1) for k,v in dict(single=center[1:,1:],mean=sim[1:,1:],direct=direct,
            reverse=reverse,bag=np.maximum(direct,reverse)).items()}


def transitions(name,layer,c):
    offset = int(name.split('_')[1])
    bank = c[:60]
    cal = distances(c[60:120],bank)
    variants = dict(zip(['original','redraw','rotate','jitter','illegal'],
                         c[120:].reshape(5,24,15,896)))
    token = variants['original'].copy()
    token[[12,13]] = token[[13,12]]
    variants['token'] = token
    a = 12*240+offset
    b = a+240
    starts = np.arange(1,24)*240
    inside = (starts<b)&(starts+240>a)
    for case,q in variants.items():
        for arm,d in distances(q,bank).items():
            top = int(starts[d.argmax()])
            cutoff = float(np.quantile(cal[arm],.99))
            alarm = d>cutoff
            stream = starts[alarm]+239
            when = starts[alarm&inside]+239
            first = int(when[0]) if len(when) else None
            yield dict(name=name,layer=layer,arm=arm,case=case,a=a,b=b,top=top,
                       point=int(top<=a<top+240),hit=int(top<b and top+240>a),
                       ready=top+239,decision=5759,threshold=cutoff,alerts=int(alarm.sum()),
                       stream_first=int(stream[0]) if len(stream) else None,
                       first=first,timely=int(first is not None and first<b),
                       scores=' '.join(map(str,d.tolist())))


def write(file,rows):
    with open(file,'w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    start = time.monotonic()
    periods, pairs, traces = [],[],[]
    for record in json.loads(Path('index.json').read_text())['records']:
        name = record['name']
        path = Path(name+'.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha']
        with np.load(path) as data:
            s = data['start']
            assert np.array_equal(data['ready'],s+239)
            assert np.array_equal(data['left'],s[:,None]+16*np.arange(15))
            assert np.array_equal(data['right'],data['left']+16)
            for layer,c in zip([6,12],data['col']):
                if name.startswith('pair'):
                    for r in transitions(name,layer,c):
                        if r['arm']!='mean':
                            del r['stream_first']
                            pairs.append(r)
                    continue
                for arm in ['main','shift','odd','disjoint','position','shuffle','template']:
                    row,count,ready,trace = recurrence(name,layer,c,s,arm)
                    periods.append(row)
                    if layer==6:
                        np.savez('grid_'+name+'_'+arm+'.npz',count=count,ready=ready)
                    for at,sim in trace:
                        traces.append(dict(name=name,layer=layer,at=at,sim=sim))
    write('periods.csv',periods)
    write('pairs.csv',pairs)
    write('monitor.csv',traces)
    print(len(periods),len(pairs),time.monotonic()-start)
