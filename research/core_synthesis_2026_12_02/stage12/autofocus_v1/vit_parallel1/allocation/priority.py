import os,io,tarfile,hashlib,json,time,subprocess as sp,multiprocessing as mp,sys
from pathlib import Path as P
for var in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[var]='1'
import numpy as np,pandas as pd
assert np.__version__=='1.26.4' and pd.__version__=='2.3.3'
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
# Original TSB-AD methods used in fastvus only (no sklearn needed).
class basic_metricor:
    def __init__(self, a = 1, probability = True, bias = 'flat', ):
        self.a = a
        self.probability = probability
        self.bias = bias
        self.eps = 1e-15
    def range_convers_new(self, label):
        '''
        input: arrays of binary values
        output: list of ordered pair [[a0,b0], [a1,b1]... ] of the inputs
        '''
        anomaly_starts = np.where(np.diff(label) == 1)[0] + 1
        anomaly_ends, = np.where(np.diff(label) == -1)
        if len(anomaly_ends):
            if not len(anomaly_starts) or anomaly_ends[0] < anomaly_starts[0]:
                # we started with an anomaly, so the start of the first anomaly is the start of the labels
                anomaly_starts = np.concatenate([[0], anomaly_starts])
        if len(anomaly_starts):
            if not len(anomaly_ends) or anomaly_ends[-1] < anomaly_starts[-1]:
                # we ended on an anomaly, so the end of the last anomaly is the end of the labels
                anomaly_ends = np.concatenate([anomaly_ends, [len(label) - 1]])
        return list(zip(anomaly_starts, anomaly_ends))

    def new_sequence(self, label, sequence_original, window):
        a = max(sequence_original[0][0] - window // 2, 0)
        sequence_new = []
        for i in range(len(sequence_original) - 1):
            if sequence_original[i][1] + window // 2 < sequence_original[i + 1][0] - window // 2:
                sequence_new.append((a, sequence_original[i][1] + window // 2))
                a = sequence_original[i + 1][0] - window // 2
        sequence_new.append((a, min(sequence_original[len(sequence_original) - 1][1] + window // 2, len(label) - 1)))
        return sequence_new

    def sequencing(self, x, L, window=5):
        label = x.copy().astype(float)
        length = len(label)

        for k in range(len(L)):
            s = L[k][0]
            e = L[k][1]

            x1 = np.arange(e + 1, min(e + window // 2 + 1, length))
            label[x1] += np.sqrt(1 - (x1 - e) / (window))

            x2 = np.arange(max(s - window // 2, 0), s)
            label[x2] += np.sqrt(1 - (s - x2) / (window))

        label = np.minimum(np.ones(length), label)
        return label
def vus_pr(score, y, w, thre=250):
    m = basic_metricor()
    y = np.asarray(y).astype(float)
    s = np.asarray(score, float)
    n = len(s)
    P = y.sum()
    seq = m.range_convers_new(y)
    l = m.new_sequence(y, seq, w)
    srt = -np.sort(-s)
    thr = srt[np.linspace(0, n - 1, thre).astype(int)]          # non-increasing
    # bin of a value v = first k with v >= thr[k]
    bin_of = lambda v: np.searchsorted(-thr, -v, side="left")
    npred = np.searchsorted(-srt, -thr, side="right").astype(float)
    pos = np.concatenate([np.arange(a, b + 1) for a, b in l])
    b = bin_of(s[pos])
    inseq = np.zeros(n, bool)
    for a, c in seq:
        inseq[a:c + 1] = True
    inq = inseq[pos]
    base = np.cumsum(np.bincount(b[inq], minlength=thre + 1)[:thre].astype(float))
    nseq = float(inq.sum())
    ap = 0.0
    pb, bb = pos[~inq], b[~inq]
    for win in range(w + 1):
        ext = m.sequencing(y, seq, win)
        L = m.new_sequence(ext, seq, win)
        soft = np.cumsum(np.bincount(bb, weights=ext[pb], minlength=thre + 1)[:thre])
        tp = base + soft
        nl = nseq + soft
        first = np.array([bin_of(s[a:c + 1].max()) for a, c in L])
        ex = np.cumsum(np.bincount(first, minlength=thre + 1)[:thre]) / len(L)
        pn = (P + nl) / 2
        rec = np.minimum(tp / pn, 1) * ex
        prec = tp / npred
        ap += np.dot(np.diff(np.r_[0.0, rec]), prec)
    return ap / (w + 1)
def hcurve(d,s):
 span=max(1,len(d)//100);span=min(span,240) if s=='CAP240' else span
 def ew(v):return pd.Series(v,dtype=float).ewm(span=span,adjust=True).mean().to_numpy()
 return (ew(d)+ew(d[::-1])[::-1])/2
def one(job):
 k,path,offset,size,dig=job
 with open(path,'rb') as f:f.seek(offset);b=f.read(size)
 assert hashlib.sha256(b).hexdigest()==dig
 with np.load(io.BytesIO(b),allow_pickle=False) as z:y=z['y'].astype(int);w=int(z['w']);a=z['M2'];b=z['V4_BOTH']
 assert len(y)==len(a)==len(b) and np.isfinite([a,b]).all();row={};known={}
 for name,x in [('M2',a),('V4_BOTH',b)]:
  for sm in ('NONE','Bi','CAP240'):
   curve=x if sm=='NONE' else hcurve(x,sm);h=hashlib.sha256(curve.astype('<f8').tobytes()).hexdigest()
   if h not in known:
    v=(curve-curve.min())/np.ptp(curve) if np.ptp(curve) else curve*0;known[h]=float(vus_pr(v,y,w,250)) if 0<y.sum()<len(y) else None
   row[name+'_'+sm]=dict(score=known[h],curve=h)
 return k,row
if __name__=='__main__':
 host=sys.argv[1]+':vit_parallel1/private/priority1/';root=P('priority1');src=root/'manifest.json';assert not src.exists();call=lambda *a:sp.run(['scp','-q','-oBatchMode=yes',*map(str,a)],check=True,timeout=300);call(host+src.name,src);assert sha(src)=='9f542a82461de4ec62825b377d60c5242d7143d6a106c32eb862f0fa0f83263a';m=json.loads(src.read_bytes());print('READY',sha(__file__))
 for tag in ['eva','rest']:
  r=m['parts'][tag];path=root/(tag+'.tar');call(host+path.name,path);assert sha(path)==r['sha'];items=r['items'];jobs=[];result={};start=time.time()
  with tarfile.open(path,'r:') as tar:
   for e in tar:
    k=e.name[:-4];assert e.isfile() and e.name==k+'.npz' and k in items and e.size<50000000;jobs.append((k,path,e.offset_data,e.size,items[k]))
  assert len(jobs)==len(set(t[0] for t in jobs))==len(items);print('VERIFIED',tag,len(items));jobs.sort(key=lambda t:-t[3])
  with mp.get_context('spawn').Pool(8) as pool:
   for k,row in pool.imap_unordered(one,jobs):
    result[k]=row
    if len(result)%20==0:print(tag,len(result))
  assert set(result)==set(items);p=root/(tag+'.json');p.write_text(json.dumps(dict(files=result,manifest=sha(src),code=sha(__file__),seconds=time.time()-start),sort_keys=True,allow_nan=False));call(p,host);print('DONE',tag,len(items),sha(p))
