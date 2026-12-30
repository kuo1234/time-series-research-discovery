"""C28 local causal probes. Original machine supplies render and frozen encoder.
Frames are uint8 HWC RGB. Tokens are CLS-free H x W x channels
as exported by the host (row, column, channel). No training or automatic rank edits.
"""
import numpy as np
from vision28 import vector


def drop_column(tracks,keys,t):
    """Deletion of an archived column vote, no re-encoding or percentile refit."""
    q = np.asarray(tracks,dtype=float)
    k = np.asarray(keys)
    if (q.ndim!=2 or q.shape[0]!=2 or k.shape!=q.shape or k.dtype.kind!='i'
            or np.isinf(q).any() or np.any((q<0)|(q>1))
            or not np.array_equal(k>=0,np.isfinite(q)) or not 0<=t<q.shape[1]):
        raise ValueError('geometry')
    out = q.copy()
    for z in range(2):
        if k[z,t]>=0:
            out[z,k[z]==k[z,t]] = np.nan
    return out


def grid(n,anchor,width):
    if width not in (60,240,960) or not 0<=anchor<n:
        raise ValueError('crop')
    left = anchor-width//2
    result = []
    for start in (left,left+width//30):
        if start<0 or start+width>n:
            return []
        j = (anchor-start)*15//width
        result.append((start,start+width,j))
    return result


def variants(frame, donor, j):
    """Fixed location for sham; the host checks that it avoids all original objects."""
    a,b = np.asarray(frame),np.asarray(donor)
    if (a.dtype!=np.uint8 or b.dtype!=np.uint8 or a.shape!=b.shape
            or a.shape!=(240,240,3) or j not in (6,7)):
        raise ValueError('expected two aligned RGB crops and center column')
    def paste(c,src):
        im = a.copy()
        im[:,16*c:16*(c+1)] = src[:,16*c:16*(c+1)]
        return im
    return dict(original=a.copy(),reinsert=paste(j,a),center=paste(j,b),
                sham=paste(j+4,b),white=paste(j,np.full_like(a,255)))


def column_vectors(tokens,blank):
    def feature(x):
        a = np.asarray(x,dtype=float)
        if a.shape!=(15,15,896) or not np.isfinite(a).all():
            raise ValueError('L4 shape')
        scale = np.linalg.norm(a,axis=-1,keepdims=True)
        if np.any(scale==0):
            raise ValueError('zero token')
        return a/scale
    return np.linalg.norm(feature(tokens)-feature(blank),axis=-1).T


def distance(columns,gallery):
    """Third-nearest comparison at same horizontal position, no query-dependent refit."""
    g = np.asarray(gallery,dtype=float)
    c = np.asarray(columns,dtype=float)
    if (c.shape!=(15,15) or g.ndim!=3 or g.shape[1:]!=c.shape or len(g)<8
            or not np.isfinite(g).all() or not np.isfinite(c).all()):
        raise ValueError('fixed gallery')
    d = np.linalg.norm(g-c,axis=-1)
    return np.partition(d,2,axis=0)[2]


def contrasts(scores,j):
    """Remote mean excludes center, sham and one neighboring column either side."""
    if set(scores)!={'original','reinsert','center','sham','white'} or j not in (6,7):
        raise ValueError('conditions')
    s = {k:vector(v,15) for k,v in scores.items()}
    if not np.array_equal(s['original'],s['reinsert']):
        raise ValueError('identity')
    k = np.arange(15)
    remote = (abs(k-j)>1)&(abs(k-j-4)>1)
    a,b,c = s['original'],s['center'],s['sham']
    return dict(center_drop=float(a[j]-b[j]),center_vs_sham=float(c[j]-b[j]),
                remote_drop=float((a-b)[remote].mean()),
                remote_vs_sham=float((c-b)[remote].mean()),
                remote_white=float((a-s['white'])[remote].mean()),
                remote_after=float(b[remote].mean()),remote_before=float(a[remote].mean()))


def probe(frame,donor,j,encode,blank,gallery):
    """encode accepts five frames in order, returns their five raw L4 grids.
    This adapter intentionally leaves normalization, padding and inference to the host.
    """
    images = variants(frame,donor,j)
    grids = list(encode(np.stack(list(images.values()))))
    if len(grids)!=len(images):
        raise ValueError('incomplete batch')
    scores = {name:distance(column_vectors(g,blank),gallery)
              for name,g in zip(images,grids)}
    return contrasts(scores,j),scores


def synthetic_schedule():
    """Blind host receives only rendered arrays. Hold labels and known centers separately."""
    sizes = (1,3,15,16,60,61,120,240,241,480,960,961)
    for seed in range(28000,28024):
        for bg in ('periodic','drift','two_states'):
            t = 7680 + (seed-28000)%9-4
            yield seed,bg,'normal',t,()
            yield seed,bg,'repeat_normal',t,()
            for k in sizes:
                start = t-k//2
                yield seed,bg,'plus'+str(k),t,((start,start+k,1),)
            yield seed,bg,'minus1',t,((t,t+1,-1),)
            for gap in (1,4,16):
                yield seed,bg,'pair'+str(gap),t,((t,t+1,1),(t+gap+1,t+gap+2,1))


def query_objects(objs):
    """Fixed C28_T/F cohort: one unresolved and one long, no replacement."""
    chosen = {}
    for kind in ('unresolved','long'):
        pool = [o for o in objs if o.kind==kind and
                all(abs(o.anchor-old.anchor)>=960 for old in chosen.values())]
        if pool:
            chosen[kind] = min(pool,key=lambda o:(-o.confidence,o.anchor))
    return chosen


def references(starts,width,grids):
    """Use regular first-grid same-width frames. Return donor and gallery indices."""
    a = np.asarray(starts)
    if (width not in (60,240,960) or a.ndim!=1 or a.dtype.kind not in 'iu' or
            np.any(a<0) or np.any(a[1:]<a[:-1]+width) or len(grids)!=2 or
            any(l<0 or r-l!=width or j not in (6,7) for l,r,j in grids)):
        raise ValueError('need regular disjoint reference crops and two queries')
    legal = [k for k,t in enumerate(a) if all(t+width<=l or r<=t for l,r,_ in grids)]
    if len(legal)<9:
        return None
    return legal[0],legal[1:]
