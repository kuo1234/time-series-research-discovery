"""Independent frozen-source and adapter native paths; deferred real backend."""
from __future__ import annotations
import ast
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import socket
import types
from unittest.mock import patch

import numpy as np
from PIL import Image

from .core import RuntimeBlocked,EPSILON,numpy_to_tensor_format,project_native,admit_to_tensor

ROOT=Path(__file__).resolve().parents[4]
# __file__ .../research/vlm4ts_o1_temporal_scale/gx_geometry/runtime_adapter/backend.py
PROJECT=Path(__file__).resolve().parents[2]
P0=PROJECT/'g2/g2_p0_harness.py'
P0_SHA='8f66b96a61401f72873ece58b63a60d43d9d708db486e01f974b7dcbd54e0954'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def npof(x):
    if hasattr(x,'detach'):x=x.detach().cpu().numpy()
    return np.asarray(x).copy()


def frozen_helpers():
    path=PROJECT/'h5/h5_recovery_numerics.py'
    seal=json.loads((PROJECT/'h5/H5_NUMERICS_RECOVERY_SEAL.json').read_text())
    expected=seal['files']['research/vlm4ts_o1_temporal_scale/h5/h5_recovery_numerics.py']
    if digest(path)!=expected:raise RuntimeBlocked('frozen support helper hash')
    spec=importlib.util.spec_from_file_location('gx_runtime_frozen_support',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def source_functions():
    if digest(P0)!=P0_SHA:raise RuntimeBlocked('original P0 source changed')
    nodes=[n for n in ast.parse(P0.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('score_windows','window_vectors')]
    env={'np':np,'IMG':240,'PS':16};exec(compile(ast.Module(nodes,type_ignores=[]),str(P0),'exec'),env)
    return env


@dataclass
class Tokens:
    branches: dict
    lm: object
    mm: object


def validate_tokens(bundle,dimension):
    if set(bundle.branches)!={'large','mid','patch'}:raise RuntimeBlocked('token branch keys')
    for key,n in (('large',169),('mid',196),('patch',225)):
        a=npof(bundle.branches[key]);expected=(1,n,1,dimension) if key=='patch' else (1,n,dimension)
        if a.shape!=expected or a.dtype!=np.float32 or not np.isfinite(a).all():raise RuntimeBlocked('encoder token shape/dtype/finite')
    helper=frozen_helpers()
    for mask,shape in ((bundle.lm,(9,169)),(bundle.mm,(4,196))):
        if npof(mask).shape!=shape:raise RuntimeBlocked('source mask shape')
        helper.mask_support(npof(mask))


class CaptureMU:
    def __init__(self,mu):self.mu=mu;self.few=[];self.harm=[]
    def few_shot(self,*args,**kw):
        out=self.mu.few_shot(*args,**kw);self.few.append(npof(out));return out
    def harmonic_aggregation(self,*args,**kw):
        out=self.mu.harmonic_aggregation(*args,**kw);self.harm.append(npof(out));return out
    def __getattr__(self,k):return getattr(self.mu,k)


class CaptureTorch:
    def __init__(self,torch):
        self.base=torch;self.before=[];self.after=[]
        self.nn=types.SimpleNamespace(functional=types.SimpleNamespace(interpolate=self.interpolate))
    def interpolate(self,x,*args,**kwargs):
        self.before.append(npof(x));out=self.base.nn.functional.interpolate(x,*args,**kwargs);self.after.append(npof(out));return out
    def __getattr__(self,k):return getattr(self.base,k)


class NativeScorer:
    def __init__(self,backend):self.backend=backend;self.p0=source_functions();self.support=frozen_helpers()
    def cache(self,query,refs):
        if len(refs)!=12:raise RuntimeBlocked('M12 must own exactly12 reference images')
        masks=(npof(query.lm),npof(query.mm))
        for ref in refs:
            if not np.array_equal(npof(ref.lm),masks[0]) or not np.array_equal(npof(ref.mm),masks[1]):raise RuntimeBlocked('query/reference patch support mismatch')
        return {k:self.backend.torch.cat([x.branches[k] for x in [*refs,query]],dim=0) for k in ('large','mid','patch')}
    def _validate_raw(self,result,masks):
        supports={name:self.support.mask_support(npof(mask))[0] for name,mask in (('large',masks[0]),('mid',masks[1]))}
        supports['patch']=np.ones((15,15),dtype=bool)
        for name,values in result['raw'].items():
            if values.dtype!=(np.float32 if name=='patch' else np.float64):raise RuntimeBlocked('unexpected raw branch dtype')
            if not self.support.compare_raw_branch(values,values,supports[name],name,EPSILON)['pass']:raise RuntimeBlocked('unexpected raw branch NaN/Inf/support')
        return supports
    def source(self,cache,masks):
        mu=CaptureMU(self.backend.mu);torch=CaptureTorch(self.backend.torch)
        maps=self.p0['score_windows'](cache,*masks,list(range(12)),[12],torch,mu,cls='GX_NO_GT')
        if len(mu.harm)!=2 or len(mu.few)!=3 or len(torch.before)!=1 or len(torch.after)!=1:raise RuntimeBlocked('source capture incomplete')
        if any(not np.isfinite(x).all() for x in mu.few):raise RuntimeBlocked('unexpected few_shot intermediate nonfinite')
        out={'raw':{'large':mu.harm[0],'mid':mu.harm[1],'patch':mu.few[2].reshape(1,15,15)},
             'fused':torch.before[0],'maps':np.asarray(maps),'vector':self.p0['window_vectors'](maps,self.backend.mu)}
        self._validate_raw(out,masks);return out
    def adapter(self,cache,masks):
        t=self.backend.torch;mu=self.backend.mu
        mem={k:{'GX_NO_GT':cache[k][list(range(12))]} for k in cache}
        raw={k:mu.few_shot(mem[k],cache[k][[12]],['GX_NO_GT']) for k in cache}
        if any(not np.isfinite(npof(x)).all() for x in raw.values()):raise RuntimeBlocked('unexpected adapter few_shot nonfinite')
        large=mu.harmonic_aggregation((1,15,15),raw['large'],masks[0])
        mid=mu.harmonic_aggregation((1,15,15),raw['mid'],masks[1]);small=raw['patch'].reshape((1,15,15))
        fused=t.nan_to_num((large+mid+small)/3.0,nan=0.0,posinf=0.0,neginf=0.0).unsqueeze(1)
        maps=t.nn.functional.interpolate(fused,size=(240,240),mode='bilinear').squeeze(1).cpu()
        out={'raw':{'large':npof(large),'mid':npof(mid),'patch':npof(small)},'fused':npof(fused),
             'maps':npof(maps),'vector':self.p0['window_vectors'](npof(maps),mu)}
        self._validate_raw(out,masks);return out
    def compare_project(self,source,adapter,masks,image,*,export_projection=False):
        support=self._validate_raw(source,masks);self._validate_raw(adapter,masks);checks={}
        for name in source['raw']:
            checks[name]=self.support.compare_raw_branch(source['raw'][name],adapter['raw'][name],support[name],name,EPSILON)
        for key,shape in (('fused',(1,1,15,15)),('maps',(1,240,240)),('vector',(1,240))):
            a,b=source[key],adapter[key]
            # Original harmonic_aggregation explicitly calls .double(); fusion
            # and interpolate preserve float64, and aggregate allocates float64.
            expected_dtype=np.float64
            ok=a.shape==b.shape==shape and a.dtype==b.dtype==expected_dtype and np.isfinite(a).all() and np.isfinite(b).all()
            delta=float(np.max(np.abs(a-b))) if ok else None
            checks[key]={'pass':bool(ok and delta<=EPSILON),'max_abs':delta}
        if not all(x['pass'] for x in checks.values()):raise RuntimeBlocked('native parity before GX projection failed')
        columns=image.mapping.valid_pixel_columns.copy()
        for name in ('large','mid','patch'):
            columns &= self.support.bilinear_valid_support(support[name]).all(axis=0)
        src=project_native(source['vector'][0],columns,image.mapping)
        alt=project_native(adapter['vector'][0],columns,image.mapping)
        common=src.observed_mask&alt.observed_mask
        if not np.array_equal(src.observed_mask,alt.observed_mask) or not common.any():raise RuntimeBlocked('NOT_COMPARABLE projected support')
        delta=float(np.max(np.abs(src.values[common]-alt.values[common])))
        if delta>EPSILON:raise RuntimeBlocked('GX time projection parity')
        checks['time']={'pass':True,'max_abs':delta}
        record={'checks':checks,'max_abs':max(float(x['max_abs']) for x in checks.values()),'observed_time_count':int(common.sum()),
                'valid_pixel_count':int(columns.sum()),'native_median':float(np.median(source['vector'])),
                'supported_median':float(np.median(src.values[common])),'mask_sha256':hashlib.sha256(common.tobytes()).hexdigest(),
                'native_before_gx':True,'branch_diagnostics_official':False}
        if export_projection:
            record['projected_scores']=[float(v) if ok else None for v,ok in zip(src.values,common)]
            record['source_indices']=[int(v) for v in image.mapping.window_indices]
        return record


class ArrayTensor:
    """Synthetic NumPy tensor double, not PyTorch or a model."""
    def __init__(self,x):self.x=np.asarray(x)
    def __array__(self,dtype=None):return np.asarray(self.x,dtype=dtype)
    def __getitem__(self,k):return ArrayTensor(self.x[k])
    def __add__(self,x):return ArrayTensor(self.x+np.asarray(x))
    def __truediv__(self,x):return ArrayTensor(self.x/x)
    def reshape(self,s):return ArrayTensor(self.x.reshape(s))
    def unsqueeze(self,n):return ArrayTensor(np.expand_dims(self.x,n))
    def squeeze(self,n=None):return ArrayTensor(np.squeeze(self.x,axis=n))
    def cpu(self):return self
    def numpy(self):return self.x.copy()


def array_bilinear(x,size,mode):
    if mode!='bilinear':raise RuntimeBlocked('unowned interpolation')
    a=np.asarray(x);h,w=a.shape[-2:];oh,ow=size
    y=np.maximum((np.arange(oh)+0.5)*h/oh-0.5,0);xx=np.maximum((np.arange(ow)+0.5)*w/ow-0.5,0)
    lo=np.floor(y).astype(int);left=np.floor(xx).astype(int);hi=np.minimum(lo+1,h-1);right=np.minimum(left+1,w-1)
    fy=(y-lo)[None,None,:,None];fx=(xx-left)[None,None,None,:]
    b=(a[...,lo[:,None],left[None,:]]*(1-fx)+a[...,lo[:,None],right[None,:]]*fx)*(1-fy)
    b+=(a[...,hi[:,None],left[None,:]]*(1-fx)+a[...,hi[:,None],right[None,:]]*fx)*fy
    return ArrayTensor(b.astype(a.dtype))


class ArrayMU:
    def few_shot(self,mem,query,names):
        # Explicit positive synthetic stand-in, NOT frozen few_shot/model features.
        q=np.asarray(query).reshape(1,-1,4);m=np.asarray(next(iter(mem.values()))).reshape(12,-1,4)
        center=np.sort(m,axis=0)[5].mean(axis=0)
        return ArrayTensor(np.mean((q-center)**2,axis=-1)+0.01)
    def harmonic_aggregation(self,shape,values,mask):
        ids=np.arange(1,226)[:,None,None];membership=(ids==np.asarray(mask).T[None,:,:]).any(axis=-1)
        counts=membership.sum(axis=1)
        with np.errstate(divide='ignore',invalid='ignore'):
            denominator=(1/np.asarray(values).astype(np.float64))@membership.T
            result=counts[None,:]/denominator
        return ArrayTensor(result.reshape(shape).astype(np.float64))
    def aggregate_anomaly_map(self,a,fraction):
        return np.sort(np.asarray(a),axis=0)[-math.ceil(len(a)*fraction):].mean(axis=0).astype(np.float64)


class SyntheticBackend:
    synthetic=True;dimension=4
    def __init__(self):
        self.mu=ArrayMU();self.torch=types.SimpleNamespace(
            nn=types.SimpleNamespace(functional=types.SimpleNamespace(interpolate=array_bilinear)),
            cat=lambda xs,dim:ArrayTensor(np.concatenate([np.asarray(x) for x in xs],axis=dim)),
            nan_to_num=lambda x,**kw:ArrayTensor(np.nan_to_num(np.asarray(x),**kw)))
        board=np.arange(225,dtype=np.float32).reshape(15,15)
        self.masks=[]
        for k in (3,2):
            self.masks.append(np.stack([board[i:i+k,j:j+k].reshape(-1) for i in range(16-k) for j in range(16-k)],axis=1))
    def to_tensor(self,pil):return numpy_to_tensor_format(np.asarray(pil.convert('RGB')))
    def encode(self,image):
        chw=admitted_format(self,image.rgb)
        gray=chw.mean(axis=0).reshape(15,16,15,16).mean(axis=(1,3))
        y,x=np.indices((15,15));patch=np.stack([gray,gray**2,x/15,y/15],axis=-1).astype(np.float32)
        branches={}
        for name,k in (('large',3),('mid',2)):
            branches[name]=ArrayTensor(np.stack([patch[i:i+k,j:j+k].mean(axis=(0,1)) for i in range(16-k) for j in range(16-k)])[None])
        branches['patch']=ArrayTensor(patch.reshape(1,225,1,4))
        return Tokens(branches,*self.masks)


def admitted_format(backend,rgb):
    tensor=backend.to_tensor(Image.fromarray(rgb))
    actual=npof(tensor);expected=numpy_to_tensor_format(rgb)
    if actual.shape!=expected.shape or actual.dtype!=np.float32 or not np.array_equal(actual,expected):raise RuntimeBlocked('input format changed before encode')
    return tensor


def load_source_ast(path,names,env,expected):
    if digest(path)!=expected:raise RuntimeBlocked('external native source hash')
    nodes=[n for n in ast.parse(Path(path).read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    if len(nodes)!=len(names):raise RuntimeBlocked('native AST symbols absent')
    exec(compile(ast.Module(nodes,type_ignores=[]),str(path),'exec'),env)
    return env


class RealBackend:
    """Unexecuted until the runner's complete independent admission returns a permit."""
    synthetic=False;dimension=896
    def __init__(self,permit,source,checkpoint):
        from .safety import ExecutionPermit
        if not isinstance(permit,ExecutionPermit) or not permit.admitted:raise RuntimeBlocked('real encoder requires runner admission')
        import torch
        import torch.nn.functional as F
        import open_clip
        import open_clip.factory as factory
        from torchvision.transforms import ToTensor
        self.torch=torch;self.to_tensor=ToTensor()
        admit_to_tensor(self.to_tensor)  # CPU checkpoint-free, no image encode
        helpers=frozen_helpers()
        muenv=load_source_ast(source/'src/models/model_utils.py',{'few_shot','harmonic_aggregation','aggregate_anomaly_map','patch_scale'},
                              {'torch':torch,'F':F,'np':np,'math':math},'1a71411ce0a9ccfe67fb758161ed6060d4544cb5c62dc892134d80af1f25efc3')
        self.mu=types.SimpleNamespace(**{n:muenv[n] for n in ('few_shot','harmonic_aggregation','aggregate_anomaly_map')})
        env=load_source_ast(source/'src/models/clip_vision.py',{'CLIP_AD','multi_scale_aggregation'},
                            {'torch':torch,'nn':torch.nn,'F':F,'open_clip':open_clip,'patch_scale':muenv['patch_scale']},
                            '4bdedd3cc63b21b0c2f8735e7f46e8170a43a3fa9b2e3a23be11d890ea21313f')
        def local_only(cfg,*args,**kwargs):
            if cfg.get('hf_hub','').rstrip('/')!='timm/vit_base_patch16_plus_clip_240.laion400m_e31':raise RuntimeBlocked('unexpected pretrained source')
            return str(checkpoint)
        def denied(*args,**kwargs):raise RuntimeBlocked('network/download forbidden')
        # Source constructor and its pretrained tag remain unchanged. Intercept
        # only the verified factory downloader to use the pre-admitted exact file.
        if digest(factory.__file__)!=permit.openclip_factory_sha256:raise RuntimeBlocked('open_clip factory source differs from admission')
        with patch.object(factory,'download_pretrained',local_only),patch.object(factory,'download_pretrained_from_hf',denied),patch.object(socket.socket,'connect',denied):
            self.model=env['CLIP_AD'](model_name='ViT-B-16-plus-240',device=torch.device('cuda'),image_size=(240,240))
        self.model.eval()
    def encode(self,image):
        tensor=admitted_format(self,image.rgb)
        with self.torch.inference_mode():out=self.model.encode_image(tensor.unsqueeze(0),16)
        large,mid,small,_class,lm,mm=out
        return Tokens({k:x.detach().cpu().contiguous() for k,x in zip(('large','mid','patch'),(large,mid,small))},lm.detach().cpu(),mm.detach().cpu())
