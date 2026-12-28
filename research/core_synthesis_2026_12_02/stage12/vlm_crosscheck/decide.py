"""Historical M2 and image evidence only. No roster or labels."""
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist
import sys

H = '169831fa449a30b2b98d0ebf31f6408c312186938bc05023db62b865735e63fa'
LOCAL = '688201e1e080cc9f9b2168a89241ce982dee95428bf09298b85a9cf670e2bfda'
BASE = '447127dea5180f1942bb14d5b16a4e731c0d6d5169d9fe3a5a2355cabfa0955a'
FREEZE = 'f4918ab3c02e4a9b2f62bfb7a88829ca0f1f5492ef942ed4eca7fe4284982a5b'
VETO = 'e5107b1a184d393439a1e344ce9ee7dca931d302b50d90b7b53f584dd66d1dd9'
FILTERS = ('NEG','SAME','ONE','BOTH','OFFSET')
PICKS = ('RAW','SMOOTH','POS','AGREE','SHIFT','FIRST','TOP_AGREE','TOP_POS')


def checked(path, pin):
    b = Path(path).read_bytes()
    if sha256(b).hexdigest() != pin:
        raise ValueError('input seal')
    return b


def decode(orders, answers):
    assert len(orders)==len(answers)==2 and orders[1]==orders[0][1:]+orders[0][:1]
    v = [o['ABC'.index(a)] if a in ('A','B','C') else a for o,a in zip(orders,answers)]
    if v[0]!=v[1]:
        return '?'
    return {'SAME':'S','Q':'D','UNSURE':'?'}.get(v[0],'other')


def gate(same, width, peak, refs):
    tags = ['NEG']
    if same:
        tags.append('SAME')
        aligned = [abs(x-peak)<=width//15 for x in refs]
        if any(aligned):
            tags.append('ONE')
        if all(aligned):
            tags.append('BOTH')
        if any(abs((x+width//2)%width-peak)<=width//15 for x in refs):
            tags.append('OFFSET')
    return tags


def external(a,b,parents):
    return all(z<=a or l>=b for l,z,_ in parents)


def choose(pool,name):
    order = sorted(range(len(pool)),key=lambda i:(-pool[i]['h' if name=='SMOOTH' else 'raw'],pool[i]['l']))
    if name in ('RAW','SMOOTH'):
        return order[:1]
    if name.startswith('TOP_'):
        order = order[:1]
    return [i for i in order if name.removeprefix('TOP_') in pool[i]['tags']][:1]


def decode_all(root,freeze):
    pins = json.loads(checked(freeze,FREEZE))['historical_queue_and_receipts']
    def read(s):
        return map(json.loads,checked(root/s,pins[s]).splitlines())
    tables = defaultdict(dict)
    cost = {}
    for stage in ('q1','retry','center','first'):
        answers = {}
        for v in read(stage+'/answers.jsonl'):
            assert v['http']==200 and v['finish']=='stop' and v['body'] not in answers
            answers[v['body']] = v['answer']
            cost[stage,v['body']] = v['prompt_tokens']+v['completion_tokens']
        used = set()
        for q in read(stage+'/queue.jsonl'):
            cell = tables[q['key'],q['W'],q['j']]
            assert stage not in cell
            vv = q['views']
            a = [answers[t['body']] for t in vv]
            used.update(t['body'] for t in vv)
            if not vv:
                ans = '-'
            elif stage=='first':
                ans = a[0] if len(a)==2 and a[0]==a[1] and a[0] in list('ABCDEFGHIJKL') else '?'
            else:
                ans = decode([t['order'] for t in vv],a)
            assert not vv or q.get('how') is not None
            cell[stage] = (ans,q['refs'],q.get('how'),[t['body'] for t in vv])
        assert used==answers.keys()
    return tables,cost


def augment(t,cell):
    w,j = t['W'],t['j']
    stage = 'retry' if cell['q1'][0] not in ('D','S') and 'retry' in cell else 'q1'
    v,ref,how,_ = cell[stage]
    c = cell.get('center',('-' ,))[0]
    if c!='-':
        assert ref==cell['center'][1]
    sign = int(v==c=='D')-int(v=='S' and how!='fallback' and c in ('S','?'))
    assert sign==t['sign'] and t['asked']==bool(cell['q1'][3])
    f = cell.get('first',('-',))[0]
    start = w*j+5*'ABCDEFGHIJKL'.index(f) if f in list('ABCDEFGHIJKL') else None
    assert start==t['start']
    return dict(w=w,l=w*j,r=w*(j+1),refs=ref,neg=sign==-1,same=sign==-1 and c=='S',
                pos=sign==1,asked=t['asked'],start=start)


def classify(d,l,r,peak,cells):
    import numpy as np
    relevant = [t for t in cells if t['l']<r and l<t['r']]
    seen = np.zeros(r-l,bool)
    for t in relevant:
        if t['asked']:
            seen[max(t['l'],l)-l:min(t['r'],r)-l]=True
    if not seen.all() or not all(t['neg'] for t in relevant):
        return bool(seen.all()),[]
    g = min((t for t in relevant if t['l']<=peak<t['r']),key=lambda t:t['w'])
    w = g['w']
    assert len(g['refs'])==2 and all(0<=a<=len(d)-3*w for a in g['refs'])
    refpeaks = [int(np.argmax(d[a+w:a+2*w])) for a in g['refs']]
    return True,gate(all(t['same'] for t in relevant),w,peak-g['l'],refpeaks)


def decide(row,d,cells):
    import numpy as np
    import pandas as pd
    p = row['parents']
    assert len(d)==row['n'] and np.isfinite(d).all()
    span = max(1,len(d)//100)
    if row['mode']=='CAP240':
        span = min(240,span)
    def ew(x):
        return pd.Series(x).ewm(span=span).mean().to_numpy()
    h = (ew(d)+ew(d[::-1])[::-1])/2
    mask = h>h.mean()+NormalDist().inv_cdf(.9)*h.std()
    edges = np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
    assert [[a,b,a+np.argmax(d[a:b])] for a,b in edges]==p
    for field,vec in [('d_hash',d),('H_hash',h),('mask_hash',mask)]:
        arr = np.ascontiguousarray(vec,dtype='?' if field=='mask_hash' else '<f8')
        assert sha256(f'{arr.shape}|{arr.dtype.str}|'.encode()+arr.tobytes()).hexdigest()==row['hashes'][field]
    def item(l,r,x,related):
        seen,tags = classify(d,l,r,x,related)
        return dict(l=l,r=r,x=x,raw=float(d[x]),h=float(h[l:r].max()),seen=seen,tags=tags)
    old = [item(l,r,x,cells) for l,r,x in p]
    out = []
    short = {t['l']:t for t in cells if t['w']==60}
    n = len(d)//60
    order = np.argsort(-d[:60*n].reshape(n,60).max(1),kind='stable')[:16]
    for j in order:
        l = 60*int(j)
        if not external(l,l+60,p):
            continue
        t = short[l]
        x = l+int(np.argmax(d[l:l+60]))
        box = item(l,l+60,x,[t])
        tags = box['tags']
        if t['pos']:
            tags.append('POS')
            if t['start'] is not None:
                tags.append('FIRST')
                z = (x-l)//5-(t['start']-l)//5
                if z==0:
                    tags.append('AGREE')
                if abs(z)==6:
                    tags.append('SHIFT')
        out.append(box)
    result = dict(key=row['key'],panel=row['mode'],old=old,out=out,pick={})
    for name in PICKS:
        pick = choose(out,name)
        result['pick'][name] = dict(selected=pick,raw=choose(out,'RAW')[:len(pick)],
                                     smooth=choose(out,'SMOOTH')[:len(pick)])
    for group,pool in [('old',old),('out',out)]:
        low = sorted((i for i,t in enumerate(pool) if t['seen']),key=lambda i:(pool[i]['raw'],pool[i]['l']))
        result[group+'_drop'] = {}
        for name in FILTERS:
            drop = [i for i,t in enumerate(pool) if name in t['tags']]
            assert set(drop)<=set(low)
            result[group+'_drop'][name] = dict(selected=drop,low=low[:len(drop)])
    return result


def main(base,local,hist,freeze,root,veto):
    import numpy as np
    localpins = json.loads(checked(local/'public/pred_seal.json',LOCAL))['files']
    basepins = json.loads(checked(base/'out/pred_seal.json',BASE))['files']
    rows = json.loads(checked(hist,H))['cases']
    old = {r['key']:r['modes']['all'] for r in json.loads(checked(veto,VETO))}
    tables,cost = decode_all(root,freeze)
    results = []
    charged = defaultdict(set)
    assert len(rows)==len({(r['mode'],r['key']) for r in rows})==700
    for row in rows:
        key = row['key']
        ev = json.loads(gzip.decompress(checked(local/'private'/(key+'.json.gz'),localpins[key])))['evidence']
        cells = [augment(t,tables[key,t['W'],t['j']]) for t in ev]
        path = base/'private'/(key+'.npz')
        checked(path,basepins[key])
        with np.load(path) as z:
            d = z['M2_NONE']
        result = decide(row,d,cells)
        assert result==decide(row,d,cells[::-1])
        if row['mode']=='Bi':
            assert result['old_drop']['NEG']['selected']==old[key]['negative']
            assert [i for i,t in enumerate(result['old']) if t['seen']]==old[key]['pool']
        for box in result['out']:
            for stage,(_,_,_,ids) in tables[key,60,box['l']//60].items():
                charged[row['mode'],stage].update(ids)
        results.append(result)
    with open('private/sealed.json','xb') as f:
        data = json.dumps(results,sort_keys=True).encode()
        f.write(data)
    print('predictions',sha256(data).hexdigest())
    for (mode,stage),ids in sorted(charged.items()):
        print(mode,stage,len(ids),sum(cost[stage,i] for i in ids))


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
