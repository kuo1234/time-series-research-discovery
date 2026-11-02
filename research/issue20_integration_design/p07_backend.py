"""P07 backends. Real construction must occur only after pipeline authorization."""
from __future__ import annotations
import hashlib
import json
import importlib.util
from pathlib import Path
import pickle
import os
import sys
import warnings
import numpy as np

HERE = Path(__file__).resolve().parent
EXPECTED_MODEL = '68eb90baa63cf6473d761f070913c5fba92c97350292e9d30558ada040ef8483'


def local_module(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


contract = local_module('p07_contract_draft')
ScaleIneligible = contract.CustomScaleIneligible
AUXILIARY = ('legacy_local_hgb','legacy_local_global_hgb','legacy_continuous_max')


def _tie_summary(x):
    values = np.asarray(x, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ScaleIneligible('NONFINITE_INPUT', {'count': len(values)})
    _, count = np.unique(values, return_counts=True)
    return {'count': len(values), 'unique_count': len(count),
            'unique_fraction': len(count)/len(values),
            'max_equal_fraction': float(count.max()/len(values))}


def _audit(local, fusion, context):
    result = {}
    for name, raw in [('local',local),('fusion',fusion)]:
        z, numerical = contract.normalize(context['scales'][name], raw)
        result[name] = {'raw_common880': _tie_summary(raw[8:-8]),
                        'normalized_common880': _tie_summary(z[8:-8]),
                        'fitted_scale': context['scales'][name],
                        'numerical896': numerical}
    return result


def _normal_result(reference, feature_mean, feature_std, local_scale, fusion_scale,
                   local_alarm, fusion_alarm):
    context = contract.fit_operator_context(local_scale, fusion_scale)
    alarm = contract.score_operators(local_alarm, fusion_alarm, context)
    thresholds = {name:contract.joint_threshold(score) for name,score in alarm['scores'].items()}
    cache = {'reference':reference, 'feature_mean':feature_mean, 'feature_std':feature_std,
             'local_scale':local_scale, 'fusion_scale':fusion_scale,
             'local_alarm':local_alarm, 'fusion_alarm':fusion_alarm}
    return {'context':context, 'thresholds':thresholds, 'cache_payload':cache,
            'audits':{'scale_cal':_audit(local_scale,fusion_scale,context),
                      'alarm_cal':_audit(local_alarm,fusion_alarm,context)}}


class MockBackend:
    """Handmade numeric arrays/fake episode IDs; no generator or model is accessed."""
    scientific = False
    model_unpickled = False

    def __init__(self, bad_scale_seed=None):
        self.bad_scale_seed = bad_scale_seed
        self.normal_calls = []
        self.query_calls = 0
        self.query_ids = []

    def normal(self, spec):
        seed = int(spec['seed']); self.normal_calls.append(seed)
        l = np.linspace(.1,1.1,896,dtype=np.float64)
        f = np.linspace(.05,.95,896,dtype=np.float64)
        if seed == self.bad_scale_seed:
            f = np.zeros(896,dtype=np.float64)
        result = _normal_result(np.linspace(-1,1,2048),np.zeros(7),np.ones(7),
                              l,f,l[::-1].copy(),f[::-1].copy())
        for name, values in zip(AUXILIARY, [l[::-1],f[::-1],np.maximum(l[::-1],f[::-1])]):
            result['thresholds'][name] = contract.joint_threshold(values[8:-8])
        return result

    def query(self, spec, cache_payload, context):
        self.query_calls += 1; self.query_ids.append(int(spec['seed']))
        result = {}
        families = ('point','level','inversion','frequency','repeated','omission',
                    'clean','regime','unseen_regime','drift')
        for family in families:
            l = np.linspace(.1,1.1,896); f = np.linspace(.05,.95,896)
            labels = np.zeros(880,dtype=np.uint8)
            if family == 'point':
                l[448] = 3.; f[448] = .99; labels[440] = 1
            elif family in families[1:6]:
                spans = [(240,264),(400,424),(560,584)] if family=='repeated' else [(400,448)]
                for a,b in spans:
                    labels[a:b] = 1; l[a+8:b+8] += .2; f[a+8:b+8] += .4
            output = contract.score_operators(l,f,context)
            output['scores'].update(dict(zip(AUXILIARY, [l[8:-8],f[8:-8],np.maximum(l[8:-8],f[8:-8])])))
            edges=np.diff(np.r_[0,labels,0].astype(int))
            event_spans=[(int(a+72),int(b+72)) for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))]
            result[family] = {'scores':output['scores'], 'labels':labels,
                'D':output['D'], 'w':output['w'],
                'normalization_audit':_audit(l,f,context),
                'metadata':{'mode':'MOCK_ONLY','fake_episode_id':int(spec['seed']),
                            'handmade_numeric_fixture':True,'family':family,'event_spans':event_spans}}
        return result


class FrozenP06Backend:
    """No fitting; caller must validate scientific authorization BEFORE construction."""
    scientific = True

    def __init__(self, model_path):
        from sklearn.exceptions import InconsistentVersionWarning
        from threadpoolctl import threadpool_limits
        payload = Path(model_path).read_bytes()
        self.model_sha256 = hashlib.sha256(payload).hexdigest()
        if self.model_sha256 != EXPECTED_MODEL:
            raise ValueError('model SHA-256 mismatch before unpickle')
        with warnings.catch_warnings():
            warnings.simplefilter('error', InconsistentVersionWarning)
            self.heads = pickle.loads(payload)
        self.model_unpickled = True
        self.thread_limit = threadpool_limits(limits=int(os.environ.get('P07_THREADS','4')))
        self.gen = local_module('p07_generator_draft')
        self.fusion = self.gen.p06.fusion
        self.normal_calls = []; self.query_calls = 0; self.query_ids = []
        expected = {'local_only':(0,), 'local_global_head':(0,1,2,3),
                    'local_conditional_head':(0,4,5,6), 'full_head':tuple(range(7))}
        if set(self.heads) != set(expected) or any(tuple(self.heads[k][1])!=idx for k,idx in expected.items()):
            raise ValueError('Frozen head/feature schema mismatch')

    def _full_score(self, raw, mean, std):
        head,columns = self.heads['full_head']
        return head.predict_proba(self.fusion._transform(raw,mean,std)[:,columns])[:,1]

    def _engineering_scores(self, raw, mean, std):
        transformed = self.fusion._transform(raw, mean, std)
        result = {}
        for key, old in [('legacy_local_hgb','local_only'),('legacy_local_global_hgb','local_global_head')]:
            head, columns = self.heads[old]
            result[key] = head.predict_proba(transformed[:,columns])[:,1][8:-8]
        result['legacy_continuous_max'] = np.max(((raw-mean)/std)[:,:4],axis=1)[8:-8]
        return result

    def normal(self, spec):
        seed = int(spec['seed']); self.normal_calls.append(seed)
        self.fusion.sim._DESCRIPTOR_CACHE.clear()
        params = self.gen._parameters(spec)
        reference = self.gen.p06.make_background(params,seed+1_000_000,length=2048)
        scale = self.gen.p06.make_background(params,seed+2_000_000)
        alarm = self.gen.p06.make_background(params,seed+3_000_000)
        raw_scale = self.fusion._raw_channels(scale,reference)
        mean,std = self.fusion._calibration_params(raw_scale)
        raw_alarm = self.fusion._raw_channels(alarm,reference)
        result = _normal_result(reference,mean,std,raw_scale[:,0],
            self._full_score(raw_scale,mean,std),raw_alarm[:,0],self._full_score(raw_alarm,mean,std))
        result['thresholds'].update({name:contract.joint_threshold(values)
            for name,values in self._engineering_scores(raw_alarm,mean,std).items()})
        result['metadata'] = {'parameters':params,
            'parameters_sha256':hashlib.sha256(json.dumps(params,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            'stream_seeds':{
            'reference':seed+1_000_000,'scale_cal':seed+2_000_000,'alarm_cal':seed+3_000_000},
            'raw_stream_sha256':{name:hashlib.sha256(a.tobytes()).hexdigest()
                for name,a in [('reference',reference),('scale_cal',scale),('alarm_cal',alarm)]},
            'query_generated':False,'original_HGB_mean_std_signed_log':True}
        return result

    def query(self, spec, cache_payload, context):
        # This is the explicit activation point after the pipeline verifies all24 normal receipts.
        self.query_calls += 1; self.query_ids.append(int(spec['seed']))
        episode = self.gen._build_episode(spec)
        reference = np.asarray(cache_payload['reference'])
        if not np.array_equal(reference,episode['streams']['reference']):
            raise ValueError('Reference identity differs from normal eligibility')
        self.fusion.sim._DESCRIPTOR_CACHE.clear()
        mean,std = cache_payload['feature_mean'],cache_payload['feature_std']
        result = {}
        for family,item in episode['streams']['families'].items():
            values = item['values']
            raw = self.fusion._raw_channels(values,reference)
            f = self._full_score(raw,mean,std)
            output = contract.score_operators(raw[:,0],f,context)
            output['scores'].update(self._engineering_scores(raw,mean,std))
            result[family] = {'scores':output['scores'],
                'labels':np.asarray(item['labels'][72:952],dtype=np.uint8),
                'D':output['D'],'w':output['w'],
                'normalization_audit':_audit(raw[:,0],f,context),
                'metadata':{'parameters':episode['parameters'],
                    'parameters_sha256':hashlib.sha256(json.dumps(episode['parameters'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                    'event_spans':item['event_spans'],'family':family,
                    'stream_sha256':hashlib.sha256(values.tobytes()).hexdigest(),
                    'generator_spec':spec,'scientific_scope':'held-out artificial realizations only'}}
        return result
