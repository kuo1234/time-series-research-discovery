"""Same198/144/288 engine for synthetic fixtures and admitted real adapters."""
from __future__ import annotations
import numpy as np
import hashlib
from .. import p2_readiness as plan
from .core import Ledger,RuntimeBlocked,render_job,admit_to_tensor
from .backend import NativeScorer,validate_tokens,SyntheticBackend


def synthetic_series():
    result={}
    for i,(unit,n) in enumerate(plan.SERIES.items()):
        t=np.arange(n,dtype=np.float64)
        x=np.sin(t/(11+i))+0.3*np.cos(t/(31+i))+0.05*t/n
        result[unit]=(x-x.min())/(x.max()-x.min())
    return result


def run_pipeline(series,backend,ledger,*,emit_measurements=False,progress=None):
    if set(series)!=set(plan.SERIES):raise RuntimeBlocked('exact three source units required')
    for u,n in plan.SERIES.items():
        x=series[u]
        if not isinstance(x,np.ndarray) or x.shape!=(n,) or x.dtype!=np.float64 or not np.isfinite(x).all() or (x<0).any() or (x>1).any():raise RuntimeBlocked('normalized input contract')
    if not backend.synthetic and not getattr(backend,'execution_admitted',False):raise RuntimeBlocked('real backend not admitted')
    admit_to_tensor(backend.to_tensor)
    tokens={};geometry={};scorer=NativeScorer(backend);results=[]
    for job in ledger.matrix['images']:
        def encode(job=job):
            image=render_job(job,series[job['unit']])
            event=ledger.events[-1]
            event['render_receipt']={'rgb_sha256':hashlib.sha256(image.rgb.tobytes()).hexdigest(),
                'mapping_sha256':hashlib.sha256(image.mapping.window_indices.tobytes()+image.mapping.raw_point_x.tobytes()).hexdigest(),
                'content_columns_sha256':hashlib.sha256(image.content_columns.tobytes()).hexdigest(),
                'mode':image.mode,'composite_context':image.composite_context}
            ledger.persist()  # Render identity is durable before the encoder call.
            bundle=backend.encode(image);validate_tokens(bundle,backend.dimension)
            tokens[job['id']]=bundle;geometry[job['id']]=image
        ledger.call('image',job['id'],encode)
    for pair in ledger.matrix['scoring_pairs']:
        def score(pair=pair):
            query=tokens[pair['query']];refs=[tokens[x] for x in ledger.matrix['reference_banks'][pair['reference_bank']]]
            cache=scorer.cache(query,refs);masks=(query.lm,query.mm)
            source=ledger.call('native',pair['id']+'/SOURCE',lambda:scorer.source(cache,masks))
            adapter=ledger.call('native',pair['id']+'/ADAPTER',lambda:scorer.adapter(cache,masks))
            record=scorer.compare_project(source,adapter,masks,geometry[pair['query']],export_projection=emit_measurements)
            record.update(id=pair['id'],family=pair['family'],query=pair['query'],reference_bank=pair['reference_bank'])
            if not emit_measurements:
                record.pop('native_median');record.pop('supported_median')
            results.append(record)
            if progress:progress(results)
        ledger.call('pair',pair['id'],score)
    expected={'image':198,'pair':144,'native':288}
    if ledger.snapshot()['attempts']!=expected or any(v!='COMPLETE' for kind in ledger.states.values() for v in kind.values()):raise RuntimeBlocked('incomplete fixed matrix')
    return {'status':'SYNTHETIC_CODE_PATH_PASS_REAL_RUNTIME_NOT_ASSESSED' if backend.synthetic else 'BOUNDED_LABEL_FREE_SCORING_COMPLETE',
            'execution_kind':'NUMPY_SYNTHETIC_NOT_A_VIT_MODEL' if backend.synthetic else 'OWNER_ADMITTED_REAL_RUNTIME',
            'attempts':expected,'parity_pairs':len(results),'max_abs_native_and_projection':max(r['max_abs'] for r in results),
            'native_epsilon':1e-6,'shared_wall_cap_seconds':900,'new_real_image_encodes':0 if backend.synthetic else 198,
            'model_forwards':0 if backend.synthetic else 198,'gt_reads':0,'cache_file_reads':0,
            'source_path':'unchanged g2 score_windows/window_vectors AST; independent adapter native body; GX projection after native parity',
            'real_runtime_parity':'NOT_ASSESSED' if backend.synthetic else 'SOURCE_ADAPTER_NATIVE_PARITY_RECORDED',
            'context_definition':'COMPOSITE240: central28 ROI pixels exactly PAD; outside212 real context; seams are declared intervention',
            'shape_geometry_interaction':'NOT_ASSESSED','quality':'NOT_ASSESSED','pair_records':results}
