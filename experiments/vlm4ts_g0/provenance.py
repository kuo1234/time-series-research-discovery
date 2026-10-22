"""Model-free provenance checks for VLM4TS candidate windows.

Conservative support accounting: an aligned point score may depend on every
ViT4TS image window covering that point. This does not claim to reproduce the
official stitching implementation; it deliberately computes the full possible
input support for leakage auditing.
"""
from dataclasses import dataclass
from pathlib import Path
import importlib.util
import subprocess
import numpy as np


@dataclass(frozen=True)
class Support:
    start: int
    end: int  # exclusive


def image_windows(length: int, window: int = 224, stride: int = 56):
    return [Support(s, s + window) for s in range(0, length - window + 1, stride)]


def aligned_point_support(point: int, windows):
    covering = [w for w in windows if w.start <= point < w.end]
    if not covering:
        raise ValueError(f"point {point} is not covered by an image window")
    return Support(min(w.start for w in covering), max(w.end for w in covering))


def candidate_support(candidate_start: int, candidate_window: int, image_windows_used):
    """Union support for mean score over candidate points (end exclusive)."""
    points = range(candidate_start, candidate_start + candidate_window)
    supports = [aligned_point_support(p, image_windows_used) for p in points]
    return Support(min(s.start for s in supports), max(s.end for s in supports))


def guarded_event(event_start: int, event_length: int, guard: int):
    return Support(event_start + guard, event_start + event_length - guard)


def interval_starts(scores, threshold):
    """Simple half-open threshold intervals, for comparison fixtures only."""
    active = [i for i, x in enumerate(scores) if x > threshold]
    if not active:
        return []
    out, start, prev = [], active[0], active[0]
    for i in active[1:]:
        if i != prev + 1:
            out.append((start, prev + 1))
            start = i
        prev = i
    out.append((start, prev + 1))
    return out


def load_pinned_model_utils(official_root):
    """Load actual pinned CPU scoring utilities; caller checks checkout SHA."""
    expected='8ab8c16414eb2c1a861dfc3e76f458180035a879'
    actual=subprocess.check_output(['git','-C',str(official_root),'rev-parse','HEAD'],text=True).strip()
    if actual!=expected: raise ValueError(f'upstream SHA mismatch: {actual}')
    dirty=subprocess.run(['git','-C',str(official_root),'diff','--quiet','HEAD','--','src/models/model_utils.py'],check=False)
    if dirty.returncode!=0: raise ValueError('pinned model_utils.py has local changes')
    source=Path(official_root)/'src/models/model_utils.py'
    spec=importlib.util.spec_from_file_location('pinned_model_utils',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def official_dependency_tap(official_root, length=2048, candidate_start=576):
    """Keep candidate's own image map fixed; perturb a neighboring splice-crossing map."""
    official=load_pinned_model_utils(official_root)
    windows=image_windows(length)
    maps=np.zeros((len(windows),224,224),dtype=np.float32)
    base=official.align_anomaly_vector(official.stitch_anomaly_maps(maps,4.0,.25),length,224,56,len(windows))
    crossing=next(i for i,w in enumerate(windows) if w.start==448)
    # Image [448,672) crosses relation event start 512 and contributes to
    # candidate [576,800), despite being outside nominal 64-point guard.
    maps[crossing,:,:]=1
    changed=official.align_anomaly_vector(official.stitch_anomaly_maps(maps,4.0,.25),length,224,56,len(windows))
    return {'neighbor_start':windows[crossing].start,
            'candidate_delta':float(np.mean(changed[candidate_start:candidate_start+224])-np.mean(base[candidate_start:candidate_start+224])),
            'native_empty':official.compute_detection_intervals(base,.01)[0],
            'native_perturbed':official.compute_detection_intervals(changed,.01)[0]}


def observed_candidate_support(official_root, length, candidate_start, candidate_window=224):
    """Tap each image map through actual stitch/align; report contributing input union."""
    official=load_pinned_model_utils(official_root)
    windows=image_windows(length)
    maps=np.zeros((len(windows),224,224),dtype=np.float32)
    contributors=[]
    for i,w in enumerate(windows):
        maps[i,:,:]=1
        aligned=official.align_anomaly_vector(official.stitch_anomaly_maps(maps,4.0,.25),length,224,56,len(windows))
        if np.mean(aligned[candidate_start:candidate_start+candidate_window])>1e-12:
            contributors.append(w)
        maps[i,:,:]=0
    if not contributors: raise ValueError('no contributing image windows')
    return Support(min(w.start for w in contributors),max(w.end for w in contributors))
