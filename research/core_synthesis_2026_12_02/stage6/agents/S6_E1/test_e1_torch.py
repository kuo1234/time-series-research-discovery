"""Torch/CUDA E1 tests on real model shapes (frozen CLIP ViT-B-16-plus-240).

Synthetic *series* are rendered with the real Stage 4 renderer; no study material is
used and no W1b'/E1 score of the study is produced.  Environment (see
run_e1_tests.sh): S4LAB_SP, S4LAB_DEVICE=cuda, S4LAB_WEIGHTS, S4LAB_CACHE,
S4LAB_LEDGER, PYTHONPATH containing lab.py.  Set E1_TEST_KUO_GUARD=1 on kuo to hold
a gpu_slot lock + the >=20 GiB RAM preflight while the tests run.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from e1_env import get_draw  # noqa: E402
from e1_probes import audit_group  # noqa: E402
from e1_reference import official_clearclip_tokens  # noqa: E402
from e1_scoring import prepare_group_images, reference_profile  # noqa: E402
from e1_variants import (  # noqa: E402
    KB_CONDITIONS,
    SPEC_VARIANTS,
    additive_attn_mask,
    attention_output,
    encode_variants,
    key_block_condition_masks,
    mask_for_key_columns,
    random_control_column_sets,
    raster_diff_columns,
)
from run_e1 import GroupInput, execute  # noqa: E402

DEVICE = os.environ.get("S4LAB_DEVICE", "cuda")
_STACK = contextlib.ExitStack()
LOG: dict = {}


def setUpModule():
    if os.environ.get("E1_TEST_KUO_GUARD") == "1":
        from e1_slots import slot_guard as kuo_gpu_slot_guard

        _STACK.enter_context(kuo_gpu_slot_guard(agent="S6_E1", purpose="E1 CUDA unit tests"))


def tearDownModule():
    _STACK.close()
    out = os.environ.get("E1_TEST_LOG")
    if out:
        Path(out).write_text(json.dumps(LOG, indent=2, sort_keys=True, default=str) + "\n")


def pulse_series(period: int = 80, seed: int = 0, length: int = 1740) -> np.ndarray:
    """ECG-like pulse train: steep edges keep the W1b seam-quality contract satisfiable."""
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float64)
    phase = ((t + 17 * seed) % period) - period / 2.0
    wave = np.exp(-0.5 * (phase / 3.0) ** 2) - 0.25 * np.exp(-0.5 * ((phase - 14) / 6.0) ** 2)
    return wave + 0.01 * rng.standard_normal(length)


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import lab

        cls.lab = lab
        cls.encoder = lab.enc()
        cls.visual = cls.encoder.visual
        cls.draw = staticmethod(get_draw())
        cls.clean = pulse_series(80, seed=1)
        audit = audit_group(cls.clean, cls.draw)
        cls.audit = audit
        named, cls.arm_keys, cls.info = prepare_group_images(
            cls.clean, 2, cls.draw, audit if audit["pixel_check_pass"] else None
        )
        cls.named = named
        keys = sorted(named)
        seen, uniq = set(), []
        for key in keys:
            h = np.ascontiguousarray(named[key]).tobytes()
            if h not in seen:
                seen.add(h)
                uniq.append(named[key])
        cls.images = np.stack(uniq)[:48]  # real 240x240 uint8 renderings, distinct; 48 = 6 full batches of 8

    def tok(self, variant="a", batch=8, images=None, **kw):
        imgs = self.images if images is None else images
        return encode_variants(
            self.visual, imgs, [variant], device=DEVICE, batch_size=batch, **kw
        )[variant].numpy()


class VariantRegressionTests(_Base):
    def test_images_are_real_shapes(self):
        self.assertEqual(self.images.shape[1:], (240, 240))
        self.assertEqual(len(self.images), 48)

    def test_a_equals_standard_clip_bitwise(self):
        import torch

        self.encoder.bs = 8
        standard = self.encoder.tokens(self.images, layers=(12,))[12].float().cpu().numpy()
        mine = self.tok("a", 8)
        self.assertEqual(mine.shape, standard.shape)
        diff = float(np.abs(mine - standard).max())
        LOG["a_vs_standard_encoder_max_abs"] = diff
        self.assertTrue(np.array_equal(mine, standard), diff)

    def test_a_equals_w0_clear_disabled_bitwise(self):
        import torch
        from clearclip import clearclip_visual_tokens

        with torch.inference_mode():  # as in run_s6_w1._clear_parity_check
            ref = clearclip_visual_tokens(
                self.visual, self.images, device=DEVICE, clear_last=False, batch_size=8
            ).float().numpy()
        mine = self.tok("a", 8)
        LOG["a_vs_w0_clear_disabled_max_abs"] = float(np.abs(mine - ref).max())
        self.assertTrue(np.array_equal(mine, ref))

    def test_d_equals_current_clear_bitwise(self):
        """Regression: variant (d) == S6_W0 clearclip_visual_tokens(clear_last=True)."""
        import torch
        from clearclip import _clearclip_visual_tokens_single_batch, clearclip_visual_tokens

        with torch.inference_mode():  # exactly how run_s6_w1 calls it
            ref = clearclip_visual_tokens(
                self.visual, self.images, device=DEVICE, clear_last=True, batch_size=8
            ).float().numpy()
        mine = self.tok("d", 8)
        LOG["d_vs_w0_clear_batch8_max_abs"] = float(np.abs(mine - ref).max())
        self.assertTrue(np.array_equal(mine, ref))
        # W1's actual CLEAR batch size (32): one full batch of 32 images
        with torch.inference_mode():
            ref32 = clearclip_visual_tokens(
                self.visual, self.images[:32], device=DEVICE, clear_last=True, batch_size=32
            ).float().numpy()
        mine32 = self.tok("d", 32, images=self.images[:32])
        LOG["d_vs_w0_clear_batch32_max_abs"] = float(np.abs(mine32 - ref32).max())
        self.assertTrue(np.array_equal(mine32, ref32))
        with torch.inference_mode():
            single = _clearclip_visual_tokens_single_batch(
                self.visual, self.images[:8], device=DEVICE, clear_last=True
            ).float().cpu().numpy()
        mine8 = self.tok("d", 8, images=self.images[:8])
        LOG["d_vs_w0_single_batch_max_abs"] = float(np.abs(mine8 - single).max())
        self.assertTrue(np.array_equal(mine8, single))

    def test_e_matches_official_clearclip_code(self):
        ref = official_clearclip_tokens(
            self.visual, self.images, device=DEVICE, with_proj=False, batch_size=8
        ).float().numpy()
        mine = self.tok("e", 8)
        scale = float(np.abs(ref).max())
        diff = float(np.abs(mine - ref).max())
        LOG["e_vs_official_max_abs"] = diff
        LOG["e_vs_official_token_max_abs_value"] = scale
        self.assertLess(diff, 1e-4 * max(1.0, scale))
        # cosine of every token pair
        a = mine.reshape(-1, mine.shape[-1])
        b = ref.reshape(-1, ref.shape[-1])
        cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
        LOG["e_vs_official_min_cosine"] = float(cos.min())
        self.assertGreater(float(cos.min()), 1.0 - 1e-6)

    def test_e_proj_matches_official_with_visual_proj(self):
        ref = official_clearclip_tokens(
            self.visual, self.images, device=DEVICE, with_proj=True, batch_size=8
        ).float().numpy()
        mine = self.tok("e_proj", 8)
        self.assertEqual(mine.shape[-1], 640)
        diff = float(np.abs(mine - ref).max())
        LOG["e_proj_vs_official_max_abs"] = diff
        self.assertLess(diff, 1e-4 * max(1.0, float(np.abs(ref).max())))

    def test_f_is_qq_with_residual_and_ffn_kept(self):
        """(f) = x1 + FFN(LN2(x1)) with x1 = x + official ClearCLIP q-q attention output,
        rebuilt from the OFFICIAL custom_attn (independent of ``last_block_output``)."""
        import torch
        from e1_reference import official_custom_attn
        from e1_variants import _embed

        block = self.visual.transformer.resblocks[-1]
        with torch.inference_mode():
            x = _embed(self.visual, self.images[:8], DEVICE)
            for b in self.visual.transformer.resblocks[:-1]:
                x = b(x)
            lnd = block.ln_1(x).permute(1, 0, 2)
            a_qq = official_custom_attn(block.attn, lnd, "ClearCLIP").permute(1, 0, 2)
            x1 = x + a_qq
            y = x1 + block.mlp(block.ln_2(x1))
            expected = self.visual.ln_post(y)[:, 1:].float().cpu().numpy()
        mine = self.tok("f", 8, images=self.images[:8]).reshape(8, 225, -1)
        diff = float(np.abs(mine - expected.reshape(8, 225, -1)).max())
        LOG["f_vs_official_qq_residual_ffn_max_abs"] = diff
        self.assertLess(diff, 1e-4)
        a = self.tok("a", 8, images=self.images[:8]).reshape(8, 225, -1)
        e = self.tok("e", 8, images=self.images[:8]).reshape(8, 225, -1)
        self.assertGreater(float(np.abs(mine - a).mean()), 1e-3)  # not the standard block
        self.assertGreater(float(np.abs(mine - e).mean()), 1e-3)  # not ClearCLIP either

    def test_f_equals_a_when_the_affinity_is_unchanged(self):
        """With K=Q projections the q-q and q-k attentions coincide, so (f) must equal
        (a): isolates the affinity as the only difference between the two."""
        import copy
        import torch
        from e1_variants import _embed, last_block_output

        block = copy.deepcopy(self.visual.transformer.resblocks[-1])
        with torch.no_grad():
            W, B = block.attn.in_proj_weight, block.attn.in_proj_bias
            d = W.shape[1]
            W[d : 2 * d].copy_(W[:d])
            B[d : 2 * d].copy_(B[:d])
        with torch.inference_mode():
            x = _embed(self.visual, self.images[:4], DEVICE)
            for b in self.visual.transformer.resblocks[:-1]:
                x = b(x)
            fa = last_block_output(block, x, "a")
            ff = last_block_output(block, x, "f")
            diff = float((fa - ff).abs().max())
        LOG["f_vs_a_when_k_equals_q_max_abs"] = diff
        self.assertLess(diff, 1e-3)

    def test_variants_are_distinct_and_nondegenerate(self):
        toks = {v: self.tok(v, 8) for v in SPEC_VARIANTS}
        for v in "bcdef":
            d = float(np.abs(toks[v] - toks["a"]).mean())
            LOG[f"mean_abs_token_diff_{v}_vs_a"] = d
            self.assertGreater(d, 1e-3, v)
        de = float(np.abs(toks["e"] - toks["d"]).mean())
        LOG["mean_abs_token_diff_e_vs_d"] = de
        self.assertGreater(de, 1e-3)

    def test_variant_c_equals_block_internal_skip_branch(self):
        """x + attn must equal (standard block output) - FFN-branch output, measured with
        hooks on the real last block (independent of ``last_block_output``)."""
        import torch

        block = self.visual.transformer.resblocks[-1]
        captured = {}

        def pre(module, args):
            captured["x"] = args[0].detach()

        def post_mlp(module, args, output):
            captured["mlp_out"] = output.detach()

        h1 = block.register_forward_pre_hook(pre)
        h2 = block.mlp.register_forward_hook(post_mlp)
        try:
            with torch.inference_mode():
                from e1_variants import _embed

                x = _embed(self.visual, self.images[:4], DEVICE)
                for b in self.visual.transformer.resblocks[:-1]:
                    x = b(x)
                standard = block(x)
        finally:
            h1.remove()
            h2.remove()
        x1 = standard - captured["mlp_out"]
        with torch.inference_mode():
            from e1_variants import last_block_output

            c = last_block_output(block, x, "c")
            b_out = last_block_output(block, x, "b")
            a_attn = attention_output(block, x, affinity="qk")
            ffn = block.mlp(block.ln_2(a_attn))
            diffs = (
                float((c - x1).abs().max()),
                float((c - (x + a_attn)).abs().max()),
                float((b_out - (a_attn + ffn)).abs().max()),
            )
        LOG["variant_c_vs_hooked_skip_branch_max_abs"] = diffs[0]
        self.assertLess(diffs[0], 1e-4)
        self.assertEqual(diffs[1], 0.0)
        self.assertLess(diffs[2], 1e-6)

    def test_batch_equivalence_independent_of_n_and_batch_mates(self):
        """With fixed-size (padded) batches an image's tokens do not depend on how many
        images were encoded together or on its batch mates (bitwise)."""
        rng = np.random.default_rng(1)
        perm = rng.permutation(len(self.images))
        for v in SPEC_VARIANTS:
            ref = self.tok(v, 8)
            shuffled = self.tok(v, 8, images=self.images[perm])[np.argsort(perm)]
            self.assertTrue(np.array_equal(ref, shuffled), v)
            for n in (1, 3, 11):  # partial final batch -> padded
                alone = self.tok(v, 8, images=self.images[:n])
                self.assertTrue(np.array_equal(alone, ref[:n]), (v, n))
            tail = self.tok(v, 8, images=self.images[40:45])
            self.assertTrue(np.array_equal(tail, ref[40:45]), v)

    def test_batch_size_dependence_is_measured_not_assumed(self):
        """Different *batch sizes* may use different CUDA kernels; record how far apart
        the tokens are (informational; the formal runs fix batch_size = 8)."""
        import torch

        LOG["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
        LOG["float32_matmul_precision"] = torch.get_float32_matmul_precision()
        result = {}
        for v in SPEC_VARIANTS:
            ref = self.tok(v, 8)
            for batch in (1, 4, 16, 32):
                alt = self.tok(v, batch)
                result[f"{v}_bs{batch}_vs_bs8_max_abs"] = float(np.abs(alt - ref).max())
        LOG.update(result)
        for value in result.values():
            self.assertTrue(np.isfinite(value))

    def test_shared_pass_equals_single_variant_calls(self):
        together = encode_variants(
            self.visual, self.images, list(SPEC_VARIANTS), device=DEVICE, batch_size=8
        )
        for v in SPEC_VARIANTS:
            self.assertTrue(np.array_equal(together[v].numpy(), self.tok(v, 8)), v)


class QQAttentionHandExampleTests(unittest.TestCase):
    """q-q attention on a tiny CPU block against a float64 hand/loop implementation."""

    def _block(self, d=4, heads=2, seed=0):
        import torch

        torch.manual_seed(seed)
        attn = torch.nn.MultiheadAttention(d, heads, batch_first=True)
        return types.SimpleNamespace(ln_1=torch.nn.Identity(), attn=attn)

    def test_matches_loop_implementation(self):
        import torch

        block = self._block()
        x = torch.randn(1, 3, 4)
        with torch.no_grad():
            mine = attention_output(block, x, affinity="qq").double().numpy()[0]
            W = block.attn.in_proj_weight.double().numpy()
            b = block.attn.in_proj_bias.double().numpy()
            Wo = block.attn.out_proj.weight.double().numpy()
            bo = block.attn.out_proj.bias.double().numpy()
        xs = x.double().numpy()[0]
        q = xs @ W[:4].T + b[:4]
        v = xs @ W[8:].T + b[8:]
        out = np.zeros((3, 4))
        for h in range(2):
            sl = slice(2 * h, 2 * h + 2)
            logits = np.zeros((3, 3))
            for i in range(3):
                for j in range(3):
                    logits[i, j] = (q[i, sl] @ q[j, sl]) / np.sqrt(2.0)
            weights = np.exp(logits - logits.max(1, keepdims=True))
            weights /= weights.sum(1, keepdims=True)
            out[:, sl] = weights @ v[:, sl]
        expected = out @ Wo.T + bo
        np.testing.assert_allclose(mine, expected, atol=1e-6)

    def test_pure_numbers_two_tokens_one_head(self):
        """Fully hand-solvable: identity-like projections, 2 tokens, 1 head, d=2."""
        import torch

        attn = torch.nn.MultiheadAttention(2, 1, batch_first=True)
        with torch.no_grad():
            attn.in_proj_weight.copy_(torch.cat([torch.eye(2), 5 * torch.eye(2), 2 * torch.eye(2)]))
            attn.in_proj_bias.zero_()
            attn.out_proj.weight.copy_(torch.eye(2))
            attn.out_proj.bias.zero_()
        block = types.SimpleNamespace(ln_1=torch.nn.Identity(), attn=attn)
        x = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])
        # q = x, v = 2x (k = 5x is unused by q-q).  logits = q q^T / sqrt(2):
        # [[1, 0], [0, 4]] / sqrt 2  -> row0 softmax(1/sqrt2, 0), row1 softmax(0, 4/sqrt2)
        s = np.sqrt(2.0)
        r0 = np.exp([1 / s, 0.0])
        r0 /= r0.sum()
        r1 = np.exp([0.0, 4 / s])
        r1 /= r1.sum()
        v = 2 * np.array([[1.0, 0.0], [0.0, 2.0]])
        expected = np.stack([r0 @ v, r1 @ v])
        with torch.no_grad():
            got = attention_output(block, x, affinity="qq").numpy()[0]
            qk = attention_output(block, x, affinity="qk").numpy()[0]
        np.testing.assert_allclose(got, expected, atol=1e-6)
        self.assertGreater(float(np.abs(got - qk).max()), 1e-3)  # k != q, so qk differs

    def test_qq_equals_torch_mha_when_key_projection_equals_query_projection(self):
        import torch

        block = self._block(d=8, heads=2, seed=3)
        with torch.no_grad():
            W = block.attn.in_proj_weight
            B = block.attn.in_proj_bias
            W[8:16].copy_(W[0:8])
            B[8:16].copy_(B[0:8])
        x = torch.randn(2, 5, 8)
        with torch.no_grad():
            qq = attention_output(block, x, affinity="qq")
            qk = attention_output(block, x, affinity="qk")  # torch's own MHA with k == q
        self.assertLess(float((qq - qk).abs().max()), 1e-6)

    def test_additive_mask_is_applied_to_qq_logits(self):
        import torch

        block = self._block(d=4, heads=2, seed=5)
        x = torch.randn(1, 4, 4)
        blocked = np.zeros((1, 4, 4), dtype=bool)
        blocked[0, 0, 3] = True
        mask = additive_attn_mask(blocked, 2, dtype=x.dtype, device=x.device)
        with torch.no_grad():
            masked = attention_output(block, x, affinity="qq", attn_mask=mask)
            x2 = x.clone()
            x2[0, 3] += 10.0  # a change at the blocked key must not move query 0's attention input
            masked2 = attention_output(block, x2, affinity="qq", attn_mask=mask)
        # query 0's output depends on key 3 only through softmax weights (zero) -> identical
        self.assertLess(float((masked[0, 0] - masked2[0, 0]).abs().max()), 1e-6)
        with torch.no_grad():
            free2 = attention_output(block, x2, affinity="qq")
            free = attention_output(block, x, affinity="qq")
        self.assertGreater(float((free[0, 0] - free2[0, 0]).abs().max()), 1e-3)


class KeyBlockTorchTests(_Base):
    def _query_images(self):
        keys = [self.arm_keys[t][a]["query"] for t in ("normal", "weak") for a in ("A", "C")]
        return np.stack([self.named[k] for k in keys])  # order: normal Q0,Q1, weak Q0,Q1

    def _columns(self, images):
        return [
            raster_diff_columns(images[0], images[1]),
            raster_diff_columns(images[0], images[1]),
            raster_diff_columns(images[2], images[3]),
            raster_diff_columns(images[2], images[3]),
        ]

    def test_all_false_mask_equals_standard(self):
        images = self._query_images()
        blocked = np.zeros((len(images), 226, 226), dtype=bool)
        free = self.tok("a", 8, images=images)
        masked = self.tok("a", 8, images=images, blocked=blocked)
        d = float(np.abs(free - masked).max())
        LOG["kb_noop_mask_vs_free_max_abs"] = d
        # nn.MultiheadAttention takes a different (non-fused) kernel when attn_mask is given
        self.assertLess(d, 2e-3 * max(1.0, float(np.abs(free).max())))

    def test_blocked_attention_weights_are_exactly_zero(self):
        import torch

        images = self._query_images()
        cols = self._columns(images)
        blocked, keys = key_block_condition_masks(cols, "KB_S2_ALL", control=False)
        from e1_variants import _embed

        with torch.inference_mode():
            x = _embed(self.visual, images, DEVICE)
            block = self.visual.transformer.resblocks[0]
            heads = block.attn.num_heads
            mask = additive_attn_mask(blocked, heads, dtype=x.dtype, device=x.device)
            normed = block.ln_1(x)
            _, weights = block.attn(
                normed, normed, normed, need_weights=True, attn_mask=mask, average_attn_weights=False
            )
        w = weights.cpu().numpy()  # [B,H,L,L]
        for b in range(len(images)):
            self.assertTrue(np.all(w[b][:, blocked[b]] == 0.0))
            np.testing.assert_allclose(w[b].sum(-1), 1.0, atol=1e-5)
            self.assertGreater(int(blocked[b].sum()), 0)

    def test_spike_keyblock_isolates_outside_tokens_but_control_does_not(self):
        images = self._query_images()
        cols = self._columns(images)
        keys_cols = {int(c) for c in cols[0]}
        outside_cols = [c for c in range(15) if c not in keys_cols]
        free = self.tok("a", 8, images=images).reshape(4, 15, 15, -1)
        # target columns 6-8 differ between Q0/Q1 without blocking (the halo)
        halo = float(np.abs(free[1][:, 6:9] - free[0][:, 6:9]).mean())
        LOG["kb_free_target_token_shift_normal"] = halo
        self.assertGreater(halo, 1e-4)
        shifts = {}
        for condition in KB_CONDITIONS:
            for control in (False, True):
                if control:  # first of the K=8 random matched sets (S6-A8 item 2)
                    ctrl = random_control_column_sets(cols[0], group_id="TORCHTEST")[0]
                    blocked = mask_for_key_columns([ctrl] * 4, condition)
                else:
                    blocked, _ = key_block_condition_masks(cols, condition, control=False)
                t = self.tok("a", 8, images=images, blocked=blocked).reshape(4, 15, 15, -1)
                shift = float(np.abs(t[1][:, outside_cols] - t[0][:, outside_cols]).max())
                target = float(np.abs(t[1][:, 6:9] - t[0][:, 6:9]).mean())
                shifts[(condition, control)] = (shift, target)
                LOG[f"kb_{condition}_{'control' if control else 'spike'}_outside_max_shift"] = shift
                LOG[f"kb_{condition}_{'control' if control else 'spike'}_target_mean_shift"] = target
        # Stage 2 KB_ALL: every outside token is independent of the keys -> identical
        self.assertLess(shifts[("KB_S2_ALL", False)][0], 1e-4)
        # matched control columns leave the spike path open
        self.assertGreater(shifts[("KB_S2_ALL", True)][1], 0.2 * halo)
        # literal target-only scope reduces but need not zero the shift
        self.assertTrue(np.isfinite(shifts[("KB_TARGET", False)][1]))  # informational (CLS row open)

    def test_matched_blocked_pair_counts_in_torch_masks(self):
        images = self._query_images()
        cols = self._columns(images)
        for condition in KB_CONDITIONS:
            spike, _ = key_block_condition_masks(cols, condition, control=False)
            for ctrl in random_control_column_sets(cols[0], group_id="TORCHTEST"):
                control = mask_for_key_columns([ctrl] * 4, condition)
                self.assertEqual(spike.sum(axis=(1, 2)).tolist(), control.sum(axis=(1, 2)).tolist())

    def test_kb_target_leaves_cls_and_other_patch_queries_open(self):
        """Cross-review fix: with KB_TARGET the real attention weights of the CLS query and
        of every non-scored patch query onto the key tokens are strictly positive (open),
        while the scored-column queries get exactly zero; same for the 8 control sets."""
        import torch
        from e1_variants import _embed

        images = self._query_images()
        cols = self._columns(images)
        scored = {r * 15 + c for r in range(15) for c in (6, 7, 8)}
        with torch.inference_mode():
            x = _embed(self.visual, images, DEVICE)
            block = self.visual.transformer.resblocks[0]
            normed = block.ln_1(x)
            keysets = [cols[0]] + list(random_control_column_sets(cols[0], group_id="TORCHTEST"))
            for key_cols in keysets:
                blocked = mask_for_key_columns([key_cols] * 4, "KB_TARGET")
                mask = additive_attn_mask(blocked, block.attn.num_heads, dtype=x.dtype, device=x.device)
                _, w = block.attn(normed, normed, normed, need_weights=True, attn_mask=mask, average_attn_weights=False)
                w = w.cpu().numpy()  # [B,H,226,226]
                key_tokens = np.asarray([r * 15 + int(c) + 1 for r in range(15) for c in key_cols])
                for b in range(4):
                    cls_to_keys = w[b][:, 0, key_tokens]
                    self.assertTrue((cls_to_keys > 0).all(), "CLS query must still see the keys")
                    others = [q + 1 for q in range(225) if q not in scored]
                    self.assertTrue((w[b][:, others][:, :, key_tokens] > 0).all())
                    scored_rows = [q + 1 for q in sorted(scored)]
                    self.assertTrue((w[b][:, scored_rows][:, :, key_tokens] == 0).all())
                    self.assertFalse(blocked[b][0].any())

    def test_all_eight_control_sets_block_exactly_zero_weights(self):
        import torch
        from e1_variants import _embed

        images = self._query_images()
        cols = self._columns(images)
        with torch.inference_mode():
            x = _embed(self.visual, images, DEVICE)
            block = self.visual.transformer.resblocks[0]
            normed = block.ln_1(x)
            for ctrl in random_control_column_sets(cols[0], group_id="TORCHTEST"):
                blocked = mask_for_key_columns([ctrl] * 4, "KB_TARGET")
                mask = additive_attn_mask(blocked, block.attn.num_heads, dtype=x.dtype, device=x.device)
                _, w = block.attn(normed, normed, normed, need_weights=True, attn_mask=mask, average_attn_weights=False)
                w = w.cpu().numpy()
                for b in range(4):
                    self.assertTrue(np.all(w[b][:, blocked[b]] == 0.0))
                    self.assertGreater(int(blocked[b].sum()), 0)


class ReadoutLocalityTests(_Base):
    def test_w1bp_zone_depends_only_on_columns_6_to_8(self):
        from s6_scoring import readout_point_scores

        rng = np.random.default_rng(0)
        grid = rng.random(225).astype(np.float32)
        base = readout_point_scores(grid, self.lab.readout)
        for column in range(15):
            changed = grid.copy().reshape(15, 15)
            changed[:, column] += 0.5
            scores = readout_point_scores(changed.reshape(-1), self.lab.readout)
            same = np.array_equal(scores[104:136], base[104:136])
            self.assertEqual(same, column not in (6, 7, 8), column)
        # the original W1b zone [108,132) is also supported by columns 6-8 only
        changed = grid.copy().reshape(15, 15)
        changed[:, 5] += 0.5
        self.assertTrue(
            np.array_equal(readout_point_scores(changed.reshape(-1), self.lab.readout)[108:132], base[108:132])
        )
        # and the W1a zone [105,135)
        changed = grid.copy().reshape(15, 15)
        changed[:, 9] += 0.5
        self.assertTrue(
            np.array_equal(readout_point_scores(changed.reshape(-1), self.lab.readout)[105:135], base[105:135])
        )

    def test_interpolation_weights_quoted_by_r10_for_old_zone(self):
        from s6_scoring import readout_point_scores

        # score = one-hot column: mean over zone of the readout is the column's weight
        weights = {}
        for column in (5, 6, 7, 8, 9):
            grid = np.zeros((15, 15), dtype=np.float32)
            grid[:, column] = 1.0
            weights[column] = float(
                readout_point_scores(grid.reshape(-1), self.lab.readout)[108:132].mean()
            )
        LOG["old_zone_108_132_column_weights_one_hot"] = weights
        self.assertAlmostEqual(weights[6], 0.1875, places=3)
        self.assertAlmostEqual(weights[7], 0.625, places=3)
        self.assertAlmostEqual(weights[8], 0.1875, places=3)
        self.assertEqual(weights[5], 0.0)


class ProfileTests(_Base):
    def test_reference_profile_k3_equals_scored_k3_grid(self):
        from s6_scoring import apply_pcw_state, fit_pcw_state, k3_patch_grid

        toks = self.tok("a", 8)
        refs = toks[:22].reshape(22, 225, -1)
        state = fit_pcw_state(refs)
        q = apply_pcw_state(toks[30:31].reshape(1, 225, -1), state)[0]
        r = apply_pcw_state(refs, state)
        grid = k3_patch_grid(q, r, device="cpu")[0]
        for device in ("cpu", DEVICE):
            prof = reference_profile(q, r, device=device)
            np.testing.assert_allclose(prof["d3"], grid[prof["patch_ids"]], atol=2e-6)
            self.assertTrue((prof["d1"] <= prof["d3"] + 1e-9).all())
            self.assertTrue(((prof["k1_ref"] >= 0) & (prof["k1_ref"] < 22)).all())
            self.assertEqual(len(prof["patch_ids"]), 45)


class AnchorZoneTests(_Base):
    def test_two_zone_anchors_equal_score_common_anchors_per_zone(self):
        from e1_scoring import group_anchors, group_anchors_two_zones
        from s6_scoring import apply_pcw_state, fit_pcw_state, score_common_anchors
        from w1_probes import REFERENCE_STARTS

        toks = self.tok("a", 8)[:22].reshape(22, 225, -1)
        state = fit_pcw_state(toks)
        two = group_anchors_two_zones(toks, state, self.lab.readout, device=DEVICE)
        refs = apply_pcw_state(toks, state)
        for name, zone in (("w1a", (105, 135)), ("w1bp", (104, 136))):
            ref = score_common_anchors(
                refs, REFERENCE_STARTS, self.lab.readout, zone=zone, device=DEVICE
            )["scores"]
            self.assertEqual(len(two[name]), 11)
            np.testing.assert_allclose(two[name], ref, rtol=0, atol=1e-12)
        self.assertEqual(two["w1a"], group_anchors(toks, state, self.lab.readout, device=DEVICE))
        self.assertNotEqual(two["w1a"], two["w1bp"])


class PipelineIntegrationTests(_Base):
    """Run ``execute`` on three synthetic pulse-train groups end to end and compare the
    (a)/(d) pipeline-contract W1a scores with S6_W0's own ``_score_method_group``."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.groups = [
            GroupInput(f"SYN{i}", "UCR", i + 1, pulse_series(period, seed=i + 3))
            for i, period in enumerate((80, 100, 64))
        ]
        tmp = Path(tempfile.mkdtemp(prefix="e1_ledger_")) / "ledger.jsonl"
        cls.ledger = tmp
        import time as _time

        _t0 = _time.perf_counter()
        cls.report = execute(
            cls.groups,
            visual=cls.visual,
            readout=cls.lab.readout,
            draw=cls.draw,
            device=DEVICE,
            ledger=tmp,
            replicates=200,
            expected_groups=3,
            return_internal=True,
        )
        LOG["integration_execute_wall_seconds_3_groups"] = _time.perf_counter() - _t0
        rows = [json.loads(line) for line in tmp.read_text().splitlines() if line.strip()]
        LOG["integration_ledger_forward_images"] = int(sum(r["n_forward"] for r in rows))
        LOG["integration_ledger_gpu_seconds"] = float(sum(r["gpu_seconds"] for r in rows))
        LOG["integration_ledger_calls"] = len(rows)

    def test_report_is_json_serializable_and_complete(self):
        report = {k: v for k, v in self.report.items() if k != "_internal"}
        text = json.dumps(report, sort_keys=True, allow_nan=False)
        self.assertGreater(len(text), 1000)
        self.assertEqual(set(report["analysis"]), {"pipeline", "attribution"})
        self.assertEqual(
            set(report["analysis"]["pipeline"]), {"a", "b", "c", "d", "e", "f", "e_proj"}
        )
        self.assertEqual(report["batch_size"], 8)
        self.assertIn("a|pipeline", report["calibration_w1bp"])
        self.assertNotIn("e_proj", report["analysis"]["attribution"])
        for variant in "abcdef":
            w1a = report["analysis"]["attribution"][variant]["w1a"]
            self.assertEqual(set(w1a["targets"]), {"normal", "weak"})
        clip_kb = report["key_block"]["backbones"]["clip"]
        self.assertEqual(set(clip_kb["conditions"]), {"KB_TARGET", "KB_S2_ALL"})
        target = clip_kb["conditions"]["KB_TARGET"]
        for version in ("query_only", "symmetric"):
            rep = target["versions"][version]["report"]
            self.assertIsNotNone(rep)
            sr = rep["specific_reduction"]["normal_dq"]
            self.assertEqual(len(sr["control_set_reductions"]), 8)
            self.assertIn("specific_reduction", sr)
        sanity = clip_kb["sanity_checks"]["KB_S2_ALL"]
        self.assertTrue(sanity["scored_columns_delta_q_is_zero"])
        self.assertTrue(sanity["scored_column_tokens_bitwise_equal"])
        self.assertEqual(clip_kb["contract"]["control_seed"], 20261216)
        LOG["integration_w1bp_eligible"] = {
            g: d["w1bp_eligible"] for g, d in report["group_diagnostics"].items()
        }

    def test_key_block_unblocked_scores_equal_variant_a_pipeline(self):
        """The key-block study's own 'none' scores are the (a)/pipeline scores."""
        internal = self.report["_internal"]
        study = internal["key_block_studies"]["clip"]["_records"]["none"]
        main = internal["w1a_records"][("a", "pipeline")]
        self.assertEqual(len(study), len(main))
        for x, y in zip(study, main):
            self.assertEqual((x["group_id"], x["target"]), (y["group_id"], y["target"]))
            for arm, value in x["raw_scores"].items():
                self.assertEqual(value, y["raw_scores"][arm], arm)

    def test_batch_lock_released_and_mixing_is_rejected(self):
        from e1_variants import assert_batch_size, lock_batch_size, release_batch_size_lock

        assert_batch_size(4)  # lock was released after execute()
        lock_batch_size(8)
        try:
            with self.assertRaises(RuntimeError):
                encode_variants(self.visual, self.images[:2], ["a"], device=DEVICE, batch_size=4)
            encode_variants(self.visual, self.images[:2], ["a"], device=DEVICE, batch_size=8)
        finally:
            release_batch_size_lock()

    def test_w1bp_primary_scale_uses_its_own_anchor_zone(self):
        internal = self.report["_internal"]
        cal_a = internal["calibrations"][("a", "pipeline")]
        cal_bp = internal["calibrations_w1bp"][("a", "pipeline")]
        g = self.groups[0].group_id
        self.assertNotEqual(cal_a["groups"][g]["anchor_scores"], cal_bp["groups"][g]["anchor_scores"])
        records = internal["w1bp_records"][("a", "pipeline")]
        baseline = float(np.mean(cal_bp["groups"][g]["anchor_scores"]))
        scale = max(cal_bp["groups"][g]["iqr"], cal_bp["epsilon_m"])
        record = next(r for r in records if r["group_id"] == g)
        for cell, raw in record["raw_cells"].items():
            self.assertAlmostEqual(record["z_cells"][cell], (raw - baseline) / scale, places=12)

    def test_variant_a_contracts_coincide_exactly(self):
        internal = self.report["_internal"]
        left = internal["w1a_records"][("a", "pipeline")]
        right = internal["w1a_records"][("a", "attribution")]
        for x, y in zip(left, right):
            self.assertEqual(x["raw_scores"], y["raw_scores"])

    def test_pipeline_matches_s6_w0_pcw_and_clear_scores(self):
        """Feed S6_W0's own ``_score_method_group`` the same tokens (a: standard CLIP,
        d: CLEAR) and require the same W1a raw scores as the E1 scoring path."""
        import run_s6_w1 as w1

        internal = self.report["_internal"]
        group = self.groups[0]
        worst = {}
        for variant, method in (("a", "pcw_k3"), ("d", "clear_pcw_k3")):
            calibration = internal["calibrations"][(variant, "pipeline")]
            state, state_hash = internal["states"][(variant, "pipeline", group.group_id)]

            def encode(images, variant=variant):
                tokens = encode_variants(
                    self.visual, images, [variant], device=DEVICE, batch_size=8
                )[variant].numpy()
                return tokens.reshape(len(images), 15, 15, -1)

            records, _w1b, _diag = w1._score_method_group(
                method=method,
                clean=group.clean,
                group_index=group.group_index,
                group_id=group.group_id,
                draw=self.draw,
                readout=self.lab.readout,
                encode=encode,
                state=state,
                expected_state_hash=state_hash,
                calibration=calibration,
            )
            mine = {
                r["target"]: r
                for r in internal["w1a_records"][(variant, "pipeline")]
                if r["group_id"] == group.group_id
            }
            for record in records:
                for arm, value in record["raw_scores"].items():
                    delta = abs(value - mine[record["target"]]["raw_scores"][arm])
                    worst[(variant, record["target"], arm)] = delta
                    self.assertLess(delta, 1e-6, (variant, record["target"], arm))
        LOG["pipeline_vs_s6_w0_max_abs_score_difference"] = max(worst.values())

    def test_nearest_reference_identity_is_recorded(self):
        identity = self.report["nearest_reference_identity_w1a"]["a|pipeline"]["SYN0"]
        weak = identity["weak"]
        self.assertIn("B", weak["arms"])
        self.assertIn("A->B", weak["switches"])
        self.assertEqual(len(weak["arms"]["A"]["k3_hist"]), 22)

    def test_w1bp_primary_or_applicable_records_flow_through_analysis(self):
        internal = self.report["_internal"]
        records = internal["w1bp_records"][("a", "pipeline")]
        analysis = self.report["analysis"]["pipeline"]["a"]
        if records:
            self.assertIsNotNone(analysis["w1bp"])
            self.assertIn("summary_w1bp", analysis)
            for record in records:
                self.assertEqual(set(record["raw_cells"]), {"u0_c0", "u0_c1", "u1_c0", "u1_c1"})
                for feature, cells in record["local_cells"].items():
                    if feature.startswith("local48_"):
                        c = (cells["u0_c1"] - cells["u0_c0"] + cells["u1_c0"] - cells["u1_c1"]) / 2
                        self.assertEqual(c, 0.0)


class KbRerunTests(_Base):
    def test_rerun_matches_main_unblocked_and_uses_the_fixed_condition(self):
        import run_e1
        import run_e1_kb_rerun as rr

        groups = [
            run_e1.GroupInput(f"SYN{i}", "UCR", i + 1, pulse_series(p, seed=i + 3))
            for i, p in enumerate((80, 100, 64))
        ]
        main = run_e1.execute(
            groups, visual=self.visual, readout=self.lab.readout, draw=self.draw, device=DEVICE,
            variants=("a",), kb_conditions=("KB_TARGET",), replicates=100, expected_groups=3,
        )
        rerun = rr.rerun(
            groups, visual=self.visual, readout=self.lab.readout, draw=self.draw, device=DEVICE,
            replicates=100, expected_groups=3,
        )
        rerun.pop("_studies")
        json.dumps(rerun, allow_nan=False)
        self.assertEqual(rerun["conditions"], ["KB_TARGET"])
        cmp = rr.compare_with_main(rerun, main)
        self.assertTrue(cmp["clip"]["identical"], cmp)
        # the fixed KB_TARGET scores differ from the CLS-blocking variant's (CLS path open)
        from e1_keyblock import run_key_block_study
        from e1_backbones import ClipBackbone
        from e1_variants import lock_batch_size, release_batch_size_lock

        images = rr.build_images(groups, self.draw)
        lock_batch_size(8)
        try:
            old = run_key_block_study(
                groups, images, ClipBackbone(self.visual, DEVICE), readout=self.lab.readout,
                device=DEVICE, conditions=("KB_TARGET_CLSBLOCK",), replicates=100, expected_groups=3,
            )
        finally:
            release_batch_size_lock()
        new_mean = rerun["backbones"]["clip"]["conditions"]["KB_TARGET"]["versions"]["query_only"]["report"]["summary"]["spike"]["normal_dq"]["raw"]["estimate"]
        old_mean = old["conditions"]["KB_TARGET_CLSBLOCK"]["versions"]["query_only"]["report"]["summary"]["spike"]["normal_dq"]["raw"]["estimate"]
        LOG["kb_target_fixed_vs_clsblock_normal_dq_spike_mean"] = [new_mean, old_mean]
        self.assertNotEqual(new_mean, old_mean)
        rec = rerun["backbones"]["clip"]["conditions"]["KB_TARGET"]["versions"]["query_only"]["report"]["specific_reduction"]["normal_dq"]
        self.assertIn("ratio_interpretation", rec)
        self.assertIn("raw_difference", rec)


class BackboneFactoryTests(_Base):
    def test_factories_are_built_lazily_one_at_a_time_and_released(self):
        import types as _types
        from unittest import mock

        import run_e1
        from e1_backbones import ClipBackbone

        events = []

        class Probe:
            def __init__(self, name):
                self.name = name
                events.append(("built", name))

            def __del__(self):
                events.append(("freed", self.name))

        def fake_study(groups, images, backbone, **kwargs):
            events.append(("study", backbone.name))
            return {"backbone": backbone.name, "_records": {}}

        group = run_e1.GroupInput("SYN0", "UCR", 1, pulse_series(80, seed=3))
        with mock.patch.object(run_e1, "run_key_block_study", fake_study):
            report = run_e1.execute(
                [group],
                visual=self.visual,
                readout=self.lab.readout,
                draw=self.draw,
                device=DEVICE,
                variants=("a",),
                kb_backbones=[ClipBackbone(self.visual, DEVICE), lambda: Probe("p1"), lambda: Probe("p2")],
                replicates=50,
                expected_groups=1,
            )
        self.assertEqual(set(report["key_block"]["backbones"]), {"clip", "p1", "p2"})
        order = [e for e in events if e[0] in ("built", "study")]
        self.assertEqual(
            order,
            [("study", "clip"), ("built", "p1"), ("study", "p1"), ("built", "p2"), ("study", "p2")],
        )
        self.assertLess(events.index(("freed", "p1")), events.index(("built", "p2")))


if __name__ == "__main__":
    unittest.main()
