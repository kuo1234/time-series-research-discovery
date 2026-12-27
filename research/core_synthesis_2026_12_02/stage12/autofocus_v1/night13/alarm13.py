"""NIGHT13 authorized host: bash run.sh alarm13.py <cpu_sha>.

Export only alarm/*.csv, alarm/*.csv.gz and alarm/decision.md after review.
Never copy alarm/private: it contains the local audit and opening records.
"""
import csv
import gzip
import os
from pathlib import Path
import re
import sys
import time
import numpy as np
from scipy.special import ndtri

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/d) for d in ('night13','night13_plan','night11','night12')]
from rank13 import bi, runs
from metrics11 import _matches

ARMS = ('M2 W2 R7 N2 U2 CAP240 FILE90 LOCAL PERM NO_LOCK SHIFT PLACEBO SHUFFLE '
        'C_LONG C_SHORT C_JOINT S_ONLY C_SHIFT C_CLIP C_INK C_FONLY C_IONLY').split()
ALPHAS = {'a0.1':ndtri(.9),'a0.01':ndtri(.99),'a0.001':ndtri(.999)}
POLICIES = (*ALPHAS,'points','boxes_points')
GROUPS = ('single','short2','short','long')


def top(b,k):
    """Stable top-B in linear time, including ties at B."""
    if not k:
        return np.zeros(len(b),bool)
    cut = np.partition(b,len(b)-k)[len(b)-k]
    m = b > cut
    m[np.flatnonzero(b==cut)[:k-int(m.sum())]] = True
    return m


def equal_boxes(base,b,mask,k,count):
    for w in (1.,.5,.25,.125,.0625,0.):
        h = b if w==1 else base+w*(b-base)
        m = mask if w==1 else top(h,k)
        if len(runs(m))==count:
            return h,m,w
    raise ValueError('M2 budget did not reproduce M2')


def f1(tp,fp,fn):
    return 2*tp/(2*tp+fp+fn) if tp else 0.


class Truth:
    """Event IDs are half-open runs in a single file. Never pool IDs across files."""
    def __init__(self,y,d0=()):
        if y.ndim!=1 or not len(y) or not ((y==0)|(y==1)).all():
            raise ValueError('expected binary labels')
        self.y = y.astype(bool,copy=False)
        self.lo,self.hi = runs(self.y).T
        n = self.length = self.hi-self.lo
        self.group = dict(single=n==1,short2=(n>=2)&(n<=60),short=n<=60,long=n>=61)
        self.points = n.sum()
        d = np.sort(np.asarray(d0,dtype=int))
        if len(d) and (d[0]<0 or d[-1]>=len(y) or (np.diff(d)==0).any()):
            raise ValueError('invalid D0 centers')
        self.d0 = d.searchsorted(self.hi)>d.searchsorted(self.lo)
        self.centers = len(d)
        # Diagnostic: consecutive singleton events at most 60 indices apart.
        adjacent = (n[1:]==1)&(n[:-1]==1)&(np.diff(self.lo)<=60)
        self.dense = runs(adjacent)
        self.singles = p = self.lo[n==1]
        # W60, stride 60, first covering window, tail anchored at T-60.
        start = np.minimum(p//60*60,max(len(y)-60,0))
        patch = start+4*((p-start)//4)
        self.patch_l = np.maximum(patch,p//60*60)
        self.patch_r = patch+4

    def measure(self,b,m):
        lo,hi = self.lo,self.hi
        left,right = runs(m).T
        peaks = np.fromiter((l+b[l:r].argmax() for l,r in zip(left,right)),int,len(left))
        first = right.searchsorted(lo,side='right')
        stop = left.searchsorted(hi)
        pieces = stop-first
        hit = pieces>0
        exact = peaks.searchsorted(hi)>peaks.searchsorted(lo)
        # Expand only overlapping pairs, never the Cartesian product.
        ev = np.repeat(np.arange(len(lo)),pieces)
        box = np.arange(len(ev))+np.repeat(stop-pieces.cumsum(),pieces)
        overlap = np.minimum(hi[ev],right[box])-np.maximum(lo[ev],left[box])
        union = self.length[ev]+right[box]-left[box]-overlap
        iou = np.zeros(len(lo))
        np.maximum.at(iou,ev,overlap/union)
        covered = np.zeros_like(lo)
        np.add.at(covered,ev,overlap)
        start = np.zeros_like(lo)
        end = np.zeros_like(lo)
        start[hit] = left[first[hit]]-lo[hit]
        end[hit] = right[stop[hit]-1]-hi[hit]
        gap = np.where(hit,np.maximum(0,-end),self.length)
        before = np.where(first[ev]==box,lo[ev],right[box-1])
        np.maximum.at(gap,ev,left[box]-before)
        degree = lo.searchsorted(right)-hi.searchsorted(left,side='right')
        return dict(peaks=peaks,first=first,stop=stop,pieces=pieces,hit=hit,exact=exact,
                    iou=iou,covered=covered,start=start,end=end,gap=gap,degree=degree,
                    points=(right-left).sum(),mask=m)

    def compare(self,ref,r):
        p = r['peaks']
        boxes = len(p)
        tp = r['covered'].sum()
        edges = r['pieces'].sum()
        empty = np.count_nonzero(r['degree']==0)
        missed = np.count_nonzero(~r['hit'])
        matched = _matches(r['first'],r['stop'])
        peaks_hit = np.count_nonzero(self.y[p])
        normal = r['points']-tp
        fn = self.points-tp
        row = dict(total=len(self.y),truth_points=self.points,normal_total=len(self.y)-self.points,
                   events=len(self.lo),points=r['points'],normal=normal,tp_points=tp,fn_points=fn,
                   boxes=boxes,hit_boxes=boxes-empty,empty=empty,edges=edges,missed=missed,
                   tp11=matched,fp11=boxes-matched,fn11=len(self.lo)-matched,
                   peak_hits=peaks_hit,peak_normal=boxes-peaks_hit,
                   split_events=np.count_nonzero(r['pieces']>1),merged_boxes=np.count_nonzero(r['degree']>1),
                   extra_edges=edges-(boxes-empty),triggered=int(boxes>0),zero_den=int(not boxes and not len(self.lo)),
                   changed=int(not np.array_equal(r['mask'],ref['mask'])),
                   same_boxes=int(boxes==len(ref['peaks'])),same_points=int(r['points']==ref['points']),
                   point_f1=f1(tp,normal,fn),author_file=f1(edges,empty,missed),
                   one_file=f1(matched,boxes-matched,len(self.lo)-matched),d0_centers=self.centers)
        for name,g in self.group.items():
            row['truth_'+name] = np.count_nonzero(g)
            row['d0_'+name] = np.count_nonzero(g & self.d0)
            for prefix,key,old in [('', 'hit',ref['hit']),('peak_','exact',ref['exact']),
                                   ('vs_d0_','exact',self.d0)]:
                new = r[key]
                tag = prefix+name
                row[tag] = np.count_nonzero(g & new)
                row['gain_'+tag] = np.count_nonzero(g & new & ~old)
                row['lost_'+tag] = np.count_nonzero(g & old & ~new)
        g = self.group['long']
        length = self.length[g]
        covered = r['covered'][g]
        drops = np.maximum(0,ref['covered'][g]-covered)
        lost = g & ref['hit'] & ~r['hit']
        fragments = np.maximum(0,r['pieces'][g]-1)
        row.update(long_points=length.sum(),covered_long=covered.sum(),
                   sum_fraction_long=(covered/length).sum(),full_long=np.count_nonzero(covered==length),
                   less_long=np.count_nonzero(drops),drop_points_long=drops.sum(),
                   max_drop_points_long=drops.max(initial=0),max_drop_fraction_long=(drops/length).max(initial=0),
                   lost_long_points=self.length[lost].sum(),lost_long_covered=ref['covered'][lost].sum(),
                   max_lost_long=self.length[lost].max(initial=0),lost_files_long=int(lost.any()),
                   fragments_long=fragments.sum(),fragmented_long=np.count_nonzero(fragments),
                   more_fragments_long=np.count_nonzero(fragments>np.maximum(0,ref['pieces'][g]-1)),
                   start_abs_long=np.abs(r['start'][g]).sum(),end_abs_long=np.abs(r['end'][g]).sum(),
                   sum_iou_long=r['iou'][g].sum(),sum_gap_long=r['gap'][g].sum(),
                   max_gap_long=r['gap'][g].max(initial=0))
        for tol in (1,2,30):
            row[f'within{tol}_single'] = np.count_nonzero(
                p.searchsorted(self.singles+tol+1)>p.searchsorted(self.singles-tol))
        row['patch60_single'] = np.count_nonzero(p.searchsorted(self.patch_r)>p.searchsorted(self.patch_l))
        row.update(dense_groups=len(self.dense),dense_all=0,dense_one=0,dense_merged=0,
                   dense_exact_all=0,dense_exact_one=0,dense_gap_alarms=0,dense_gap_total=0)
        for i,j in self.dense:
            ids = slice(i,j+1)
            count = r['hit'][ids].sum()
            exact = r['exact'][ids].sum()
            row['dense_all'] += count==j-i+1
            row['dense_one'] += count==1
            row['dense_exact_all'] += exact==j-i+1
            row['dense_exact_one'] += exact==1
            row['dense_merged'] += (r['stop'][i:j]>r['first'][i+1:j+1]).any()
            row['dense_gap_alarms'] += r['mask'][self.lo[i]:self.hi[j]].sum()-count
            row['dense_gap_total'] += self.lo[j]-self.lo[i]-(j-i)
        return row


def score_file(y,curves,diag,d0,*,drops=None,prior=None,original=None):
    t = Truth(y,d0)
    rows = {}
    span = max(1,len(y)//100)
    for mode,s in [('Bi',span),('CAP240',min(240,span)),('RAW',None)]:
        refs = {}
        for arm in ['M2']+[a for a in curves if a!='M2']:
            x = curves[arm]
            if x.shape!=y.shape or not np.isfinite(x).all():
                raise ValueError('invalid score shape or values')
            b = bi(x,s) if s else x
            internal = (arm in ('CAP240','LOCAL','N2','U2') or
                        (arm=='FILE90' and diag.get('file90',False)))
            mean,std = b.mean(),b.std()
            for policy in (POLICIES if s else ALPHAS):
                h,w = b,1.
                if policy in ALPHAS:
                    mask = b > mean+ALPHAS[policy]*std
                elif policy=='points':
                    mask = top(b,k)
                else:
                    h,mask,w = equal_boxes(base,b,mask,k,count)
                r = t.measure(h,mask)
                if arm=='M2':
                    refs[policy] = r
                    if policy=='a0.1':
                        base,k,count = b,int(r['points']),len(r['peaks'])
                        if mode=='Bi':
                            if original is not None and not np.array_equal(runs(mask),original):
                                raise ValueError('M2 box regression')
                            if len(d0) and not mask[d0].all():
                                raise ValueError('D0 outside original boxes')
                    elif policy not in ALPHAS and not np.array_equal(mask,refs['a0.1']['mask']):
                        raise ValueError('M2 budget mismatch')
                ref = refs[policy]
                key = mode,policy,arm
                row = rows[key] = t.compare(ref,r)
                row.update(internal=int(internal),two_stage=int(internal and s is not None),
                           fallback=int(w<1),full_fallback=int(w==0),weight=w)
                if prior is not None and key==('Bi','a0.1','M2'):
                    for field in prior.keys() & row.keys():
                        if row[field]!=prior[field]:
                            raise ValueError('NIGHT11 M2 regression: '+field)
                if drops is not None and row['less_long']:
                    for j in np.flatnonzero(t.group['long'] & (ref['covered']>r['covered'])):
                        drops(key,j,t.length[j],ref['covered'][j],r['covered'][j],r['iou'][j])
    return rows


def verify_duplicates(files,manifest,links,origin):
    from seal13 import check
    pilot = {j:k for k,(folder,j) in links.items() if folder=='night10'}
    real = {j:k for k,(folder,j) in links.items() if folder=='night10u'}
    dup = {j:v['pilot'] for j,v in origin.items() if v['pilot']}
    if (len(pilot)!=46 or len(real)!=350 or set(real)!=set(origin) or set(files)!=set(links)
            or len(dup)!=30 or len(set(dup.values()))!=30):
        raise ValueError('invalid roster')
    for j,u in dup.items():
        a,b = real[j],pilot[u]
        if files[a]['meta']!=files[b]['meta']:
            raise ValueError('duplicate metadata drift')
        for path,pins in [(Path('../night11/blind'),manifest['files']),
                          (Path('cpu/pred'),{k:files[k]['sha'] for k in (a,b)})]:
            def load(k):
                return np.load(check(path/f'{k}.npz',pins[k]),allow_pickle=False)
            with load(a) as left,load(b) as right:
                if set(left.files)!=set(right.files) or any(
                        not np.array_equal(left[k],right[k]) for k in left.files):
                    raise ValueError('duplicate values drift')
    return set(real.values()) | {v for k,v in pilot.items() if k not in dup.values()}


def private_rows(stream,k,rows,first):
    for (mode,policy,arm),r in rows.items():
        d = dict(key=k,mode=mode,policy=policy,arm=arm,**r)
        for name,x,y,factor in [('false_per_10k','normal','normal_total',10000),
                                ('empty_per_10k','empty','total',10000),
                                ('box_precision','hit_boxes','boxes',1),('empty_rate','empty','boxes',1)]:
            d[name] = factor*r[x]/r[y] if r[y] else 'NA'
        if first:
            stream.writerow(d)
            first = False
        stream.writerow(d.values())


def main(pin):
    if not __debug__ or not re.fullmatch('[0-9a-f]{64}',pin):
        raise ValueError('expected pinned CPU digest with assertions enabled')
    import score13
    import seal13
    import alarm13_stats as stats
    import metrics11
    if Path.cwd().resolve()!=HERE:
        raise ValueError('run from night13')
    cpu = Path('cpu')
    files,manifest = score13.preflight(cpu,pin)
    os.umask(0o077)
    root = Path('alarm')
    private = root/'private'
    root.mkdir(mode=0o700)
    private.mkdir(mode=0o700)
    import score12
    import seal12
    scripts = [Path(__file__)]+[Path(m.__file__) for m in (stats,metrics11,score12,seal12)]
    def signature():
        return {p.name:seal13.sha(p) for p in scripts}
    code = signature()
    opened = seal13.write(private/'opened.json',dict(at=time.time(),seal=pin,arms=ARMS,code=code))
    print('ALARM OPEN',opened,flush=True)
    links = score13.get(score13.N/'links.json',manifest['links'])
    origin = score13.get(Path('../night10u/links.json'),score13.ORIGIN)
    expected = verify_duplicates(files,manifest,links,origin)
    seen,meta,cases = set(),[],[]
    with gzip.open(private/'files.csv.gz','xt',encoding='utf-8',newline='') as f, \
            gzip.open(private/'long_drops.csv.gz','xt',encoding='utf-8',newline='') as g:
        output,losses = csv.writer(f),csv.writer(g)
        losses.writerow(['key','mode','policy','arm','event','length','old','new','drop_fraction','iou'])
        def drops(key,j,length,old,new,iou):
            losses.writerow([k,*key,j,length,old,new,(old-new)/length,iou])
        for k,prior,y in score12.labels({k:v['meta'] for k,v in files.items()}):
            if k not in expected or k in seen or prior['clean']!=(links[k][0]=='night10'):
                raise ValueError('unexpected label key')
            seen.add(k)
            d0 = [] if prior['clean'] else origin[links[k][1]]['D']
            with np.load(seal13.check(cpu/'pred'/f'{k}.npz',files[k]['sha']),allow_pickle=False) as z:
                if len(z.files)!=len(ARMS) or set(z.files)!=set(ARMS):
                    raise ValueError('incomplete CPU arms')
                curves = {a:z[a] for a in ARMS}
            with np.load(seal13.check(score13.N/'blind'/f'{k}.npz',manifest['files'][k]),
                         allow_pickle=False) as x:
                if not np.array_equal(x['d'],curves['M2']):
                    raise ValueError('frozen M2 mismatch')
                original = x['boxes']
            rows = score_file(y,curves,files[k]['meta']['diag'],d0,drops=drops,
                              prior=prior['alarms']['M2'],original=original)
            if not prior['clean']:
                baseline = rows['Bi','a0.1','M2']
                if any(baseline['d0_'+s]!=prior['reviews']['L6']['D_'+s]
                       for s in ('single','short','long')):
                    raise ValueError('D0 regression')
            private_rows(output,k,rows,len(seen)==1)
            cases.append(stats.pack(rows))
            meta.append({field:prior.get(field) for field in ('clean','pilot','source','outside')})
            if len(seen)%25==0:
                print('ALARM SCORED',len(seen),flush=True)
    real = [r for r in meta if not r['clean']]
    if (seen!=expected or len(real)!=350 or len(meta)!=366 or len({r['source'] for r in real})!=23
            or sum(bool(r['pilot']) for r in real)!=30 or sum(bool(r['outside']) for r in real)!=279):
        raise ValueError('incomplete panels')
    results = stats.publish(root,meta,cases)
    valid = stats.regression(root,results['U350'])
    if signature()!=code:
        raise ValueError('score code changed')
    seal13.check(cpu/'sealed.json',pin)
    receipt = seal13.write(private/'receipt.json',dict(opening=opened,at=time.time(),valid=valid,
              public={p.name:seal13.sha(p) for p in root.iterdir() if p.is_file()},
              audit={p.name:seal13.sha(p) for p in private.glob('*.csv.gz')}))
    print('ALARM', 'OK' if valid else 'CHECK PREFLIGHT',receipt,flush=True)
    if not valid:
        raise SystemExit(2)


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('usage: bash run.sh alarm13.py <cpu_sha>')
    main(sys.argv[1])
