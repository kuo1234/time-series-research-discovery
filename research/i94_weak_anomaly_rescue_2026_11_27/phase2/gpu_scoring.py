"""Compute the RCTR distance primitives on CUDA while retaining the original stitch."""
import numpy as np
import torch
from torch.nn import functional as F

from i94_rctr import RCTRScorer


class DeviceScorer(RCTRScorer):
    def _prims(self):
        if hasattr(self, "_device_prims"):
            return self._device_prims

        host = super()._prims()
        mask_l = self.MASK.make_mask(kernel_size=48, patch_size=16, stride_size=16).squeeze(0)
        mask_m = self.MASK.make_mask(kernel_size=32, patch_size=16, stride_size=16).squeeze(0)
        members = {"L": host["member"](mask_l), "M": host["member"](mask_m)}
        ids_l, ids_m = (mask.T.long().to(self.device) for mask in (mask_l, mask_m))

        def scales(P):
            P = P.to(self.device)
            return {"P": P, "L": P[:, ids_l, :].mean(2), "M": P[:, ids_m, :].mean(2)}, members, (mask_l, mask_m)

        def pairdist(Z):
            z = F.normalize(Z, dim=-1)
            n, patches, dim = z.shape
            flat = z.reshape(n * patches, dim)
            # Bound the temporary similarity matrix for longer series.
            distances = [
                0.5 * (1.0 - (views @ flat.T).view(len(views), patches, n, patches).amax(dim=3))
                for views in z.split(8)
            ]
            return torch.cat(distances)

        def fuse(values, masks):
            return host["fuse"]({scale: v.cpu() for scale, v in values.items()}, masks)

        self._device_prims = {**host, "scales": scales, "pairdist": pairdist, "fuse": fuse}
        return self._device_prims


def check_parity(scorer, tokens, trust):
    device = scorer._prims()
    arms = ("M0", "OEWK", "M0g", "OEWKg")
    actual = scorer.score_P(tokens, trust, which=arms)
    try:
        scorer._device_prims = scorer._p
        expected = scorer.score_P(tokens, trust, which=arms)
    finally:
        scorer._device_prims = device
    diff = {arm: float(np.max(np.abs(actual[arm] - expected[arm]))) for arm in arms}
    if max(diff.values()) > 1e-6:
        raise ValueError(f"CUDA/CPU score parity failed: {diff}")
    return diff
