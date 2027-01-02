"""Four night02 readouts, using the caller's FP32 model and rendered images."""

import numpy as np
import torch
from torch.nn.functional import normalize


class Features:
    def __init__(self, net, paper):
        self.net = net
        self.paper = paper
        self.views = self.masked = 0
        self._handles = []
        self._blocks = net.visual.transformer.resblocks
        if len(self._blocks) != 12:
            raise ValueError('expected 12 visual blocks')
        param = next(net.parameters(), None)
        self.device = param.device if param is not None else torch.device('cpu')
        if param is not None and param.dtype != torch.float32:
            raise ValueError('expected an FP32 model')

    def close(self):
        """Remove only our hooks. Safe to call again after automatic cleanup."""
        while self._handles:
            self._handles.pop().remove()

    @torch.inference_mode()
    def encode(self, batch):
        if self.device.type == 'cuda' and (torch.backends.cuda.matmul.allow_tf32
                                           or torch.backends.cudnn.allow_tf32):
            raise RuntimeError('disable matmul and cuDNN TF32 as in night02/run.py')
        x = torch.as_tensor(np.stack(batch), dtype=torch.float32, device=self.device)
        hidden = {}

        def capture(layer):
            def hook(module, inputs, output):
                hidden[layer] = output.detach().clone()
            return hook

        # Scope hooks to this forward; never retain another consumer's activations.
        try:
            for layer in (4, 8):
                self._handles.append(self._blocks[layer - 1].register_forward_hook(capture(layer)))
            with torch.autocast(device_type=self.device.type, enabled=False):
                last = self.net.encode_image(x[:, None].expand(-1, 3, -1, -1))[1]
        finally:
            self.close()

        tokens = {}
        for layer in (4, 8):
            y = hidden[layer]
            if y.shape[0] == 226:
                y = y.transpose(0, 1)
            if y.shape != (len(batch), 226, 896):
                raise ValueError(f'unexpected L{layer} shape: {y.shape}')
            tokens[f'L{layer}'] = y[:, 1:]
        tokens['L12'] = last  # encode_image already returns patch-only tokens.
        for name, y in tokens.items():
            if y.shape != (len(batch), 225, 896) or y.dtype != torch.float32:
                raise ValueError(f'unexpected {name} tokens: {y.shape}, {y.dtype}')
        return {name: normalize(y, dim=-1) for name, y in tokens.items()}

    @torch.inference_mode()
    def response(self, images, ask):
        result = []
        for offset in range(0, len(ask), 10):
            result.extend(self._chunk(images, ask[offset:offset + 10]))
        return result

    def _chunk(self, images, pairs):
        unique = sorted({i for i, _ in pairs})
        batch = [images[i] for i in unique]
        n = len(batch)
        cols, pixels = [], []
        for i, j in pairs:
            a = images[i]
            b = a.copy()
            center = min(239, int(j * 240 / 59))
            band = slice(max(0, center - 2), min(240, center + 2))
            b[:, band] = self.paper[:, band]
            batch.append(b)
            cols.append(center // 16)
            pixels.append(float(np.abs(a - b).sum()))

        feat = self.encode(batch)
        self.views += n
        self.masked += len(pairs)
        ids = [unique.index(i) for i, _ in pairs]
        r = torch.arange(len(pairs), device=self.device)
        col = torch.tensor(cols, device=self.device)
        scores = {}
        for name, tokens in feat.items():
            delta = (.5 * (tokens[ids] - tokens[n:]).square().sum(-1)).view(-1, 15, 15)
            scores[name] = delta[r, :, col].topk(3, 1).values.mean(1)
        rows = torch.stack(list(scores.values()), 1).cpu().numpy()
        if not np.isfinite(rows).all() or not np.isfinite(pixels).all():
            raise ValueError('non-finite compact response')
        return [dict(zip(scores, row), PIX=pix)
                for row, pix in zip(rows.tolist(), pixels, strict=True)]
