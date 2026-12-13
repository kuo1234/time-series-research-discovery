"""P2 objective / residual / validation pieces (P2_PROTOCOL §4.3).  Needs torch + the P1 pilot code (adapter.py, pilot_events.py) on the path."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import adapter as ad
import pilot_events as pe

LOCAL_R = 240
HALO = pe.HALO
FAMILIES = ("WEAK", "STRONG", "WS", "FQT")

ARMS = {   # name: (objective, geometry-preserving, guide)
    "A1": ("P1O", False, None),
    "A2": ("EB", False, None),
    "A3": ("P1O", True, None),
    "A4": ("EB", True, None),
    "A5": ("EB", True, "MORLET"),
    "A6": ("EB", True, "STFT"),
}


def near_mask(spans, r, T=pe.T):
    m = np.zeros(T, bool)
    for a, b in spans:
        m[max(0, a - r):min(T, b + r)] = True
    return m


def event_index_sets(labels, T=pe.T):
    """per event: (pos idx, local-neg idx, far-neg idx) as numpy int arrays (EB loss / VAL_BAL local AP)"""
    spans = [(e["start"], e["end"]) for e in labels["events"]]
    halo_any = near_mask(spans, HALO, T)
    out = []
    for a, b in spans:
        pos = np.arange(a, b)
        loc = near_mask([(a, b)], LOCAL_R, T) & ~halo_any
        far = ~near_mask([(a, b)], LOCAL_R, T) & ~halo_any
        out.append((pos, np.flatnonzero(loc), np.flatnonzero(far)))
    return out


def _pair(s, pos, neg, kappa, scale):
    return F.softplus((s[neg][None, :] - s[pos][:, None]) * (kappa / scale)).mean()


def eb_rank_loss(s, sets, kappa=4.0):
    """event-balanced: mean over events of (1/2 local-negative pairs + 1/2 far-negative pairs); empty set -> the other one only"""
    sd = s.detach()
    scale = (torch.quantile(sd, 0.9) - torch.quantile(sd, 0.1)).clamp_min(1e-8)
    losses = []
    for pos, loc, far in sets:
        parts = [_pair(s, pos, n, kappa, scale) for n in (loc, far) if len(n)]
        losses.append(sum(parts) / len(parts))
    return sum(losses) / len(losses)


def centre_views(delta):
    """GP (a): remove the per-view common-mode component (mean over the 225 tokens of each view).  delta [21,225,D]"""
    return delta - delta.mean(dim=1, keepdim=True)


def token_dist(x):
    """P-scale OEWK token distance [21,225] (k=3), differentiable"""
    import i96_core as core
    return torch.nan_to_num(core.oewk(x, ad.SETS), nan=0.0, posinf=0.0, neginf=0.0)


def geo_loss(d_adapt, d_base):
    """GP (b): ((d_adapt - d_base) / IQR_10-90(d_base))^2, mean over tokens"""
    q = torch.quantile(d_base.flatten(), torch.tensor([0.1, 0.9], device=d_base.device, dtype=d_base.dtype))
    sc = (q[1] - q[0]).clamp_min(1e-8)
    return (((d_adapt - d_base) / sc) ** 2).mean()


def ap_tieaware(y, s):
    import i94_eval as ev
    return ev.ap_tieaware(np.asarray(y).astype(int), np.asarray(s, float))


def val_bal_series(s, labels):
    """1/2 point AP (all events vs rest) + 1/2 mean per-event local AP"""
    mask = np.zeros(pe.T, bool)
    for e in labels["events"]:
        mask[e["start"]:e["end"]] = True
    p_ap = ap_tieaware(mask, s)
    loc = []
    for pos, ln, _ in event_index_sets(labels):
        if len(ln) == 0:
            continue
        idx = np.concatenate([pos, ln])
        y = np.r_[np.ones(len(pos)), np.zeros(len(ln))]
        loc.append(ap_tieaware(y, s[idx]))
    return 0.5 * p_ap + 0.5 * (float(np.mean(loc)) if loc else p_ap)


def val_bal(scores, labels_list, families):
    per = {}
    for s, lab, f in zip(scores, labels_list, families):
        per.setdefault(f, []).append(val_bal_series(s, lab))
    return float(np.mean([np.mean(per[f]) for f in FAMILIES if f in per])), {f: float(np.mean(v)) for f, v in per.items()}
