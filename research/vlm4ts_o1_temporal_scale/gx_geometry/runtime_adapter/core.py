"""Fixed job ownership, true-context rendering and source-time projection."""
from __future__ import annotations
from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path
import signal
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .. import p2_readiness as plan
from ..geometry import make_mapping, project_pixel_scores, GX_FULL_240, GX_PAD_28, GX_PARTIAL_120
from ..renderer import render_window, _fixed_render_rc

EPSILON=1e-6

class RuntimeBlocked(RuntimeError):
    pass


def atomic_json(path: Path, record: dict) -> None:
    # JSON never accepts tensors, numeric arrays or nonfinite values.
    def allowed(x):
        if isinstance(x,np.ndarray) or hasattr(x,'detach'):raise RuntimeBlocked('numeric payload export forbidden')
        if isinstance(x,dict):
            for v in x.values():allowed(v)
        elif isinstance(x,(list,tuple)):
            for v in x:allowed(v)
    allowed(record)
    data=json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n'
    temporary=path.with_name(path.name+'.partial')
    with temporary.open('w',encoding='utf-8') as out:
        out.write(data);out.flush();os.fsync(out.fileno())
    os.replace(temporary,path)


class Ledger:
    """One shared deadline,198/144/288 independent paid-attempt counters."""
    def __init__(self,matrix,*,clock=time.monotonic,save=None):
        if plan.canonical_hash(matrix)!=plan.canonical_hash(plan.build_matrix()):raise RuntimeBlocked('matrix drift')
        self.matrix=matrix;self.clock=clock;self.deadline=clock()+900;self.save=save
        self.rows={'image':{x['id']:x for x in matrix['images']},'pair':{x['id']:x for x in matrix['scoring_pairs']}}
        self.rows['native']={p['id']+'/'+side:{'pair':p['id'],'side':side} for p in matrix['scoring_pairs'] for side in ('SOURCE','ADAPTER')}
        self.events=[];self.states={k:{} for k in self.rows};self.stopped=False
    def snapshot(self):
        return {'schema':'o1-gx-runtime-paid-ledger-v1','stopped':self.stopped,'retry_allowed':False,
                'attempts':{k:len(v) for k,v in self.states.items()},'events':self.events}
    def persist(self):
        if self.save:self.save(self.snapshot())
    def check(self):
        if self.stopped:raise RuntimeBlocked('terminal STOP; no retry or further work')
        if self.clock()>=self.deadline:
            self.stopped=True;self.persist();raise TimeoutError('shared900s deadline')
    def call(self,kind,identity,callback):
        self.check()
        if kind not in self.rows or identity not in self.rows[kind] or identity in self.states[kind]:
            raise RuntimeBlocked('unowned/duplicate paid work')
        row=self.rows[kind][identity]
        if kind=='pair':
            dependencies=[row['query'],*self.matrix['reference_banks'][row['reference_bank']]]
            if any(self.states['image'].get(k)!='COMPLETE' for k in dependencies):raise RuntimeBlocked('unpaid query/M12')
        if kind=='native' and self.states['pair'].get(row['pair'])!='PAID':raise RuntimeBlocked('native path has no active paid pair')
        self.states[kind][identity]='PAID'
        event={'kind':kind,'id':identity,'status':'PAID','attempt':len(self.states[kind])}
        self.events.append(event);self.persist()  # durable BEFORE callback
        try:
            result=callback()
            self.check()
        except BaseException as exc:
            self.states[kind][identity]='FAILED';event.update(status='FAILED',error_type=type(exc).__name__)
            self.stopped=True;self.persist();raise
        self.states[kind][identity]='COMPLETE';event['status']='COMPLETE';self.persist()
        return result


@dataclass(frozen=True)
class RuntimeImage:
    rgb: np.ndarray
    mapping: object
    content_columns: np.ndarray
    mode: str
    composite_context: bool=False


def render_true_context(values,central_start):
    """Real240-point surrounding context, score only the unchanged central28.

    Central pixel stripe is copied from PAD to hold *all* ROI pixels fixed,
    including antialias/marker boundary contributions. This defines a named
    composite intervention; the cut seams are a limitation, not upstream w240.
    """
    x=np.asarray(values,dtype=np.float64)
    if x.shape!=(240,) or not np.isfinite(x).all() or (x<0).any() or (x>1).any():raise RuntimeBlocked('context needs240 global-normalized points')
    pad=render_window(x[106:134],mode=GX_PAD_28,window_start=central_start)
    buffer=BytesIO()
    with matplotlib.rc_context(_fixed_render_rc()):
        plt.figure(figsize=(2.4,2.4),dpi=100)
        try:
            plt.plot(np.arange(240),x,linestyle='-',linewidth=1,marker='*',markersize=0.1,color='black')
            plt.ylim((0,1));plt.xticks([]);plt.yticks([])
            plt.subplots_adjust(top=1,bottom=0,right=1,left=0,hspace=0,wspace=0);plt.margins(0,0)
            plt.xlim((-0.5,239.5));plt.savefig(buffer,format='png',pad_inches=0)
        finally:plt.close()
    buffer.seek(0)
    with Image.open(buffer) as image:rgb=np.asarray(image.convert('RGB')).copy()
    roi=pad.mapping.valid_pixel_columns;rgb[:,roi]=pad.image_rgb[:,roi]
    return RuntimeImage(rgb,pad.mapping,np.ones(240,dtype=bool),'TRUE_CONTEXT_COMPOSITE240',True)


def render_job(job,series):
    if not isinstance(series,np.ndarray) or series.ndim!=1 or not np.isfinite(series).all() or (series<0).any() or (series>1).any():raise RuntimeBlocked('only globally normalized numeric series')
    start=job['source_start'];n=job['source_length'];values=series[start:start+n]
    if len(values)!=n:raise RuntimeBlocked('source-window bounds')
    if job['geometry']=='TRUE_CONTEXT':return render_true_context(values,job['central28_start'])
    if job['intervention']=='REVERSED':values=values[::-1]
    elif job['intervention']!='FORWARD':raise RuntimeBlocked('unknown intervention')
    modes={'FULL':(GX_FULL_240,'CENTER'),'PAD_CENTER':(GX_PAD_28,'CENTER'),'PAD_LEFT':(GX_PAD_28,'LEFT'),
           'PAD_RIGHT':(GX_PAD_28,'RIGHT'),'PARTIAL_CENTER':(GX_PARTIAL_120,'CENTER')}
    if job['geometry'] not in modes:raise RuntimeBlocked('unowned renderer')
    mode,position=modes[job['geometry']]
    rendered=render_window(values,mode=mode,placement=position,window_start=job['central28_start'])
    return RuntimeImage(rendered.image_rgb,rendered.mapping,rendered.mapping.valid_pixel_columns,mode)


def numpy_to_tensor_format(rgb):
    if rgb.shape!=(240,240,3) or rgb.dtype!=np.uint8:raise RuntimeBlocked('RGB24 format mismatch')
    return np.ascontiguousarray(rgb.transpose(2,0,1).astype(np.float32)/255.0)


def admit_to_tensor(to_tensor):
    rgb=np.zeros((240,240,3),dtype=np.uint8);rgb[0,0]=[0,127,255];rgb[-1,-1]=[42,84,126]
    actual=to_tensor(Image.fromarray(rgb))
    if hasattr(actual,'detach'):actual=actual.detach().cpu().numpy()
    actual=np.asarray(actual);expected=numpy_to_tensor_format(rgb)
    if actual.shape!=(3,240,240) or actual.dtype!=np.float32 or not np.array_equal(actual,expected):
        raise RuntimeBlocked('PIL->ToTensor is not source RGB CHW float32/255')
    return {'shape':[3,240,240],'dtype':'float32','range_contract':'0..1 noCLIPnorm/resize','max_abs':0.0}


def project_native(vector,valid_columns,mapping):
    values=np.asarray(vector).copy()
    if values.shape!=(240,) or values.dtype.kind!='f' or not np.isfinite(values).all():raise RuntimeBlocked('native vector')
    mask=np.asarray(valid_columns,dtype=bool)&mapping.valid_pixel_columns
    values[~mask]=np.nan
    projected=project_pixel_scores(values,mask,mapping)
    if not projected.observed_mask.any():raise RuntimeBlocked('NOT_COMPARABLE: no supported original times')
    return projected
