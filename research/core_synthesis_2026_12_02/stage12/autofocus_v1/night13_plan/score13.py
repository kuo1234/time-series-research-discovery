"""Original-machine score adapter. Run from night13_plan with the private sibling trees present."""
import argparse
import json
from pathlib import Path as P
import sys
import time
import numpy as np
from seal13 import check, sha, PIN, code, write
from judge13 import native, reads, event_table, paired, reviews, source_ci

N = P('../night11')
UPSTREAM = '1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707'
ORIGIN = 'd5301981b60f7d21f09b96cd5ff5e373b2595a9b94d2915009e06e8d37855f81'
TRUTH = '15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887'


def get(path, digest):
    return json.loads(check(path,digest).read_bytes())


def preflight(root,pin):
    s = get(root/'sealed.json',pin)
    cfg = get(root/'freeze.json',s['freeze'])
    m = get(N/'manifest.json',PIN)
    if (cfg['smoke'] or cfg['manifest']!=PIN or cfg['code']!=code() or
            cfg['at']>s['at'] or s['at']>time.time() or s['replay']!=396 or
            set(s['files'])!=set(m['files']) or len(m['files'])!=396):
        raise ValueError('not the frozen full run')
    for k,h in m['files'].items():
        check(N/'blind'/f'{k}.npz',h)
        check(root/'pred'/f'{k}.npz',s['files'][k]['sha'])
    return s['files'],m


def score_alarms(y, curves, evaluate):
    result = {}
    for mode in ('Bi','CAP240'):
        for alpha,equal in ((.1,False),(.01,False),(.001,False),(.1,True)):
            masks,peaks = reads(curves,mode,alpha,equal)
            counts = evaluate(y,masks,peaks)
            ref = event_table(y,masks['M2'],peaks['M2'])
            for arm,row in counts.items():
                row['paired'] = paired(ref,event_table(y,masks[arm],peaks[arm]))
                if row['paired']['long']['covered']['lost'] != row['lost_long']:
                    raise ValueError('independent long audit failed')
            result[f'{mode}_{alpha}_{"pts" if equal else "alpha"}'] = counts
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=P)
    p.add_argument('seal')
    p.add_argument('mode',choices=['alarm','single','vus'])
    p.add_argument('dest',type=P)
    p.add_argument('--arms',nargs='+',default=['M2','W2','R7','N2','U2','PERM','C_JOINT'])
    args = p.parse_args()
    if not __debug__ or len(set(args.arms))!=len(args.arms):
        raise ValueError('enable assertions and specify unique arms')
    files,manifest = preflight(args.root,args.seal)
    sys.path[:0] = [str(P(f'../{d}').resolve()) for d in ('night12','night11','scorecache02')]
    from score12 import labels
    from metrics11 import evaluate
    import score12,metrics11
    paths = [score12,metrics11]
    if args.mode=='vus':
        import cache
        check(P(cache.__file__),'f0c31b4201bb88f11f2fb66aa0b1d9eaf83ed770b7a0210aec60ba3a13338ca6')
        check(P(cache.basic_metrics.__file__),UPSTREAM)
        paths.extend([cache,cache.basic_metrics])
    args.dest.mkdir(mode=0o700,parents=True)
    opened = write(args.dest/'opened.json',dict(at=time.time(),seal=args.seal,
                   mode=args.mode,arms=args.arms,code=code(),
                   adapters={p.__name__:sha(P(p.__file__)) for p in paths}))
    keys = get(N/'links.json',manifest['links'])
    origin = get(P('../night10u/links.json'),ORIGIN)
    vp = P('../vit_parallel2')
    truth = get(vp/'out/REAL_opened.json',TRUTH)['truth']
    pilot = {j:k for k,(f,j) in keys.items() if f=='night10'}
    real = {j:k for k,(f,j) in keys.items() if f=='night10u'}
    if len(pilot)!=46 or len(real)!=350 or set(real)!=set(origin):
        raise ValueError('incorrect roster')
    # Check numerical identity independently of the zip container timestamps.
    def pred(k):
        return np.load(check(args.root/'pred'/f'{k}.npz',files[k]['sha']),allow_pickle=False)
    for j,v in origin.items():
        if v['pilot']:
            k,h = real[j],pilot[v['pilot']]
            with pred(k) as a,pred(h) as b:
                if (set(a.files)!=set(b.files) or files[k]['meta']!=files[h]['meta']
                        or any(not np.array_equal(a[f],b[f]) for f in a.files)):
                    raise ValueError('duplicate disagreement')
    done,rank = {},{}
    for k,prior,y in labels({k:v['meta'] for k,v in files.items()}):
        clean = prior['clean']
        if args.mode=='vus' and clean:
            continue
        meta = files[k]['meta']
        with pred(k) as z:
            if y.shape!=z['M2'].shape:
                raise ValueError('label shape mismatch')
            if args.mode=='single':
                with np.load(check(N/'blind'/f'{k}.npz',manifest['files'][k]),allow_pickle=False) as x:
                    mask = np.zeros(len(y),bool)
                    for a,b in x['boxes']:
                        mask[a:b] = True
                d0 = [] if clean else origin[keys[k][1]]['D']
                result = reviews(y,mask,meta['review'],d0)
            elif args.mode=='alarm':
                result = score_alarms(y,dict(z),evaluate)
            else:
                key = origin[keys[k][1]]['key']
                with np.load(check(vp/'private/REAL/labels'/f'{key}.npz',truth[key]),allow_pickle=False) as lab:
                    if not np.array_equal(y,lab['y']):
                        raise ValueError('truth mismatch')
                    w = lab['w'].item()
                result = {a:native(y,z[a],w,cache.basic_metrics.generate_curve) for a in args.arms}
                rank[k] = (prior['source'],result)
        record = {a:prior.get(a) for a in ('clean','source','outside','pilot')}
        record.update(result=result,diag=meta['diag'])
        done[k] = write(args.dest/f'{k}.json',record)
        if len(done)%25==0:
            print('SCORED',len(done),flush=True)
    if len(done)!=(350 if args.mode=='vus' else 366):
        raise ValueError('incomplete run')
    stats = {}
    if rank:
        sources = [s for s,_ in rank.values()]
        if len(set(sources))!=23:
            raise ValueError('expected 23 sources')
        vals = {a:np.array([v[a] for _,v in rank.values()]) for a in args.arms}
        stats = {a:dict(mean=float(v.mean()),vs={
            b:source_ci(sources,v-vals[b]) for b in ('W2','R7','M2') if b in vals and a!=b})
            for a,v in vals.items()}
    print('SCORED',write(args.dest/'receipt.json',dict(opening=opened,files=done,stats=stats)))


if __name__=='__main__':
    main()
