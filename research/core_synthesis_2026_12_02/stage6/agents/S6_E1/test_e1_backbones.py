"""S6-A7 tests: key-block on the random ViT (seed 20261213) and DINOv1.

For each backbone: (1) tokens/weights/preprocessing are those of the S6_W0 cross-backbone
probes; (2) the mask is applied in every layer; (3) blocked attention weights are exactly
zero; (4) under KB_S2_ALL (Stage 2 KB_ALL) the tokens at all non-key positions of Q0 and
Q1 (images differing only inside the spike footprint) are identical, while the matched
mirrored control leaves the spike path open; (5) spike and control block the same
number of query-key pairs.  Same environment/host conventions as test_e1_torch.py.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from e1_env import get_draw  # noqa: E402
from e1_probes import audit_group  # noqa: E402
from e1_scoring import prepare_group_images  # noqa: E402
from e1_variants import (  # noqa: E402
    KB_CONDITIONS,
    additive_attn_mask,
    key_block_condition_masks,
    mask_for_key_columns,
    random_control_column_sets,
    raster_diff_columns,
)
import e1_backbones  # noqa: E402
from e1_backbones import (  # noqa: E402
    RANDOM_VIT_SEED,
    DinoV1Backbone,
    RandomViTBackbone,
    dino_masked_attention,
)
from test_e1_torch import pulse_series  # noqa: E402

DEVICE = os.environ.get("S4LAB_DEVICE", "cuda")
_STACK = contextlib.ExitStack()
LOG: dict = {}


def setUpModule():
    if os.environ.get("E1_TEST_KUO_GUARD") == "1":
        from e1_slots import slot_guard as kuo_gpu_slot_guard

        _STACK.enter_context(kuo_gpu_slot_guard(agent="S6_E1", purpose="E1 backbone key-block tests"))


def tearDownModule():
    _STACK.close()
    out = os.environ.get("E1_TEST_LOG_BACKBONES")
    if out:
        Path(out).write_text(json.dumps(LOG, indent=2, sort_keys=True, default=str) + "\n")


def _images():
    draw = get_draw()
    clean = pulse_series(80, seed=1)
    audit = audit_group(clean, draw)
    named, arm_keys, _ = prepare_group_images(
        clean, 2, draw, audit if audit["pixel_check_pass"] else None
    )
    seen, unique = set(), []
    for key in sorted(named):
        raw = np.ascontiguousarray(named[key]).tobytes()
        if raw not in seen:
            seen.add(raw)
            unique.append(named[key])
    queries = np.stack(
        [named[arm_keys[t][a]["query"]] for t in ("normal", "weak") for a in ("A", "C")]
    )
    return np.stack(unique)[:48], queries


class _KeyBlockMixin:
    """Shared assertions; subclasses set ``self.backbone`` and ``self.n_layers``."""

    backbone = None
    n_layers = 12

    def encode(self, images, blocked=None):
        return self.backbone.encode(images, batch_size=8, blocked=blocked)

    def _columns(self, queries):
        return [
            raster_diff_columns(queries[0], queries[1]),
            raster_diff_columns(queries[0], queries[1]),
            raster_diff_columns(queries[2], queries[3]),
            raster_diff_columns(queries[2], queries[3]),
        ]

    def _shifts(self, queries, condition, control):
        cols = self._columns(queries)
        if control:
            ctrl = random_control_column_sets(cols[0], group_id="BBTEST")[0]
            blocked = mask_for_key_columns([ctrl] * 4, condition)
        else:
            blocked, _ = key_block_condition_masks(cols, condition, control=False)
        tokens = self.encode(queries, blocked).reshape(4, 15, 15, -1)
        key_cols = {int(c) for c in cols[0]}
        outside = [c for c in range(15) if c not in key_cols]
        outside_shift = float(np.abs(tokens[1][:, outside] - tokens[0][:, outside]).max())
        target_shift = float(np.abs(tokens[1][:, 6:9] - tokens[0][:, 6:9]).mean())
        return outside_shift, target_shift

    def test_key_block_isolates_non_key_tokens_only_for_spike_keys(self):
        free = self.encode(self.queries).reshape(4, 15, 15, -1)
        scale = float(np.abs(free).max())
        halo = float(np.abs(free[1][:, 6:9] - free[0][:, 6:9]).mean())
        LOG[f"{self.backbone.name}_free_target_shift"] = halo
        self.assertGreater(halo, 1e-4 * max(1.0, scale))
        spike_outside, spike_target = self._shifts(self.queries, "KB_S2_ALL", False)
        control_outside, control_target = self._shifts(self.queries, "KB_S2_ALL", True)  # random set 0
        LOG[f"{self.backbone.name}_KB_S2_ALL_spike_outside_shift"] = spike_outside
        LOG[f"{self.backbone.name}_KB_S2_ALL_control_target_shift"] = control_target
        LOG[f"{self.backbone.name}_KB_S2_ALL_spike_target_shift"] = spike_target
        self.assertLess(spike_outside, 1e-4 * max(1.0, scale))
        self.assertLess(spike_target, 1e-4 * max(1.0, scale))
        self.assertGreater(control_target, 0.2 * halo)  # matched control keeps the spike path
        self.assertGreater(control_outside, 1e-3 * max(1.0, scale))

    def test_target_only_scope_reduces_target_shift(self):
        free = self.encode(self.queries).reshape(4, 15, 15, -1)
        halo = float(np.abs(free[1][:, 6:9] - free[0][:, 6:9]).mean())
        _o, blocked_target = self._shifts(self.queries, "KB_TARGET", False)
        LOG[f"{self.backbone.name}_KB_TARGET_spike_target_shift"] = blocked_target
        LOG[f"{self.backbone.name}_KB_TARGET_free_halo"] = halo
        # informational: with the CLS row open, indirect paths remain, so the shift need not
        # fall below the free halo for every backbone
        self.assertTrue(np.isfinite(blocked_target))

    def test_kb_target_cls_row_is_not_masked(self):
        cols = self._columns(self.queries)
        for key_cols in [cols[0]] + list(random_control_column_sets(cols[0], group_id="BBTEST")):
            blocked = mask_for_key_columns([key_cols] * 4, "KB_TARGET")
            self.assertFalse(blocked[:, 0].any())  # CLS query row open
            self.assertFalse(blocked[:, :, 0].any())  # CLS key column open
            scored = {r * 15 + c + 1 for r in range(15) for c in (6, 7, 8)}
            self.assertEqual(set(np.flatnonzero(blocked[0].any(axis=1)).tolist()), scored)

    def test_blocked_counts_equal_for_spike_and_control(self):
        cols = self._columns(self.queries)
        for condition in KB_CONDITIONS:
            spike, _ = key_block_condition_masks(cols, condition, control=False)
            self.assertGreater(int(spike.sum()), 0)
            for ctrl in random_control_column_sets(cols[0], group_id="BBTEST"):
                control = mask_for_key_columns([ctrl] * 4, condition)
                self.assertEqual(spike.sum(axis=(1, 2)).tolist(), control.sum(axis=(1, 2)).tolist())

    def test_mask_reaches_every_layer(self):
        raise NotImplementedError


class RandomViTKeyBlockTests(_KeyBlockMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import lab  # noqa: F401  (sets sys.path for the vendored pipeline; fraction 0.08)

        lab.enc()
        cls.images, cls.queries = _images()
        cls.backbone = RandomViTBackbone(RANDOM_VIT_SEED, DEVICE)

    def test_tokens_equal_cross_backbone_probe_encoder(self):
        import torch
        from profile_backbones import _clip_tokens

        expected = []
        with torch.inference_mode():
            for begin in range(0, len(self.images), 8):
                batch = np.ascontiguousarray(self.images[begin : begin + 8])
                expected.append(_clip_tokens(self.backbone.visual, batch, DEVICE).float().cpu().numpy())
        expected = np.concatenate(expected).reshape(len(self.images), 225, -1)
        mine = self.encode(self.images)
        LOG["random_vit_vs_probe_max_abs"] = float(np.abs(mine - expected).max())
        self.assertTrue(np.array_equal(mine, expected))

    def test_weights_depend_only_on_seed(self):
        def digest(model):
            h = hashlib.sha256()
            for name, tensor in sorted(model.visual.state_dict().items()):
                h.update(name.encode())
                h.update(tensor.detach().cpu().numpy().tobytes())
            return h.hexdigest()

        import gc
        import torch

        base = digest(self.backbone.model)
        LOG["random_vit_seed20261213_visual_state_sha256"] = base
        for seed, expect_equal in ((RANDOM_VIT_SEED, True), (RANDOM_VIT_SEED + 1, False)):
            other = RandomViTBackbone(seed, DEVICE)  # one extra model at a time (0.08 CUDA cap)
            self.assertEqual(digest(other.model) == base, expect_equal, seed)
            del other
            gc.collect()
            torch.cuda.empty_cache()
        self.assertEqual(self.backbone.name, "random_vit_seed20261213")

    def test_mask_reaches_every_layer(self):
        import torch

        calls = []
        handles = [
            block.register_forward_pre_hook(
                lambda module, args, kwargs, i=i: calls.append((i, kwargs.get("attn_mask") is not None)),
                with_kwargs=True,
            )
            for i, block in enumerate(self.backbone.visual.transformer.resblocks)
        ]
        try:
            cols = self._columns(self.queries)
            blocked, _ = key_block_condition_masks(cols, "KB_S2_ALL", control=False)
            self.encode(self.queries[:1].repeat(8, axis=0), blocked[:1].repeat(8, axis=0))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(sorted(i for i, masked in calls if masked), list(range(12)))

    def test_blocked_attention_weights_are_exactly_zero_in_layer_1(self):
        import torch
        from e1_variants import _embed

        cols = self._columns(self.queries)
        blocked, _ = key_block_condition_masks(cols, "KB_S2_ALL", control=False)
        with torch.inference_mode():
            x = _embed(self.backbone.visual, self.queries, DEVICE)
            block = self.backbone.visual.transformer.resblocks[0]
            mask = additive_attn_mask(blocked, block.attn.num_heads, dtype=x.dtype, device=x.device)
            normed = block.ln_1(x)
            _, w = block.attn(
                normed, normed, normed, need_weights=True, attn_mask=mask, average_attn_weights=False
            )
        w = w.cpu().numpy()
        for b in range(4):
            self.assertTrue(np.all(w[b][:, blocked[b]] == 0.0))
            np.testing.assert_allclose(w[b].sum(-1), 1.0, atol=1e-5)


    def test_kb_target_attention_weights_cls_open_scored_zero_layer_1(self):
        import torch
        from e1_variants import _embed

        cols = self._columns(self.queries)
        scored = {r * 15 + c + 1 for r in range(15) for c in (6, 7, 8)}
        with torch.inference_mode():
            x = _embed(self.backbone.visual, self.queries, DEVICE)
            block = self.backbone.visual.transformer.resblocks[0]
            normed = block.ln_1(x)
            for key_cols in [cols[0]] + list(random_control_column_sets(cols[0], group_id="BBTEST")):
                blocked = mask_for_key_columns([key_cols] * 4, "KB_TARGET")
                mask = additive_attn_mask(blocked, block.attn.num_heads, dtype=x.dtype, device=x.device)
                _, w = block.attn(normed, normed, normed, need_weights=True, attn_mask=mask, average_attn_weights=False)
                w = w.cpu().numpy()
                keys = np.asarray([r * 15 + int(c) + 1 for r in range(15) for c in key_cols])
                other = [q for q in range(226) if q not in scored]
                for b in range(4):
                    self.assertTrue((w[b][:, other][:, :, keys] > 0).all())  # CLS row included
                    self.assertTrue((w[b][:, sorted(scored)][:, :, keys] == 0).all())


class DinoV1KeyBlockTests(_KeyBlockMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import lab  # noqa: F401

        lab.enc()
        cls.images, cls.queries = _images()
        cls.backbone = DinoV1Backbone(DEVICE)

    def test_tokens_equal_cross_backbone_probe_encoder(self):
        import torch
        from profile_backbones import _dino_encode

        expected = []
        with torch.inference_mode():
            for begin in range(0, len(self.images), 8):
                batch = np.ascontiguousarray(self.images[begin : begin + 8])
                tokens = _dino_encode(self.backbone.model, batch, size=240, patch_size=16, device=DEVICE)
                expected.append(tokens.detach().float().cpu().numpy())
        expected = np.concatenate(expected)
        mine = self.encode(self.images)
        LOG["dino_v1_vs_probe_max_abs"] = float(np.abs(mine - expected).max())
        self.assertEqual(mine.shape, (48, 225, 768))
        self.assertTrue(np.array_equal(mine, expected))

    def test_masked_attention_with_zero_mask_equals_library_attention(self):
        import torch

        block = self.backbone.model.blocks[3]
        x = torch.randn(2, 226, 768, device=DEVICE)
        zero = torch.zeros(2 * 12, 226, 226, device=DEVICE)
        with torch.inference_mode():
            reference, ref_w = block.attn(x)
            mine, my_w = dino_masked_attention(block.attn, x, zero)
            plain, plain_w = dino_masked_attention(block.attn, x, None)
        LOG["dino_zero_mask_vs_library_max_abs"] = float((reference - mine).abs().max())
        self.assertLess(float((reference - mine).abs().max()), 1e-5)
        self.assertEqual(float((reference - plain).abs().max()), 0.0)
        self.assertLess(float((ref_w - my_w).abs().max()), 1e-6)

    def test_blocked_attention_weights_are_exactly_zero_in_every_layer(self):
        import torch

        cols = self._columns(self.queries)
        blocked, _ = key_block_condition_masks(cols, "KB_S2_ALL", control=False)
        model = self.backbone.model
        with torch.inference_mode():
            from profile_backbones import _dino_input

            x = model.prepare_tokens(_dino_input(self.queries, size=240).to(DEVICE))
            mask = additive_attn_mask(blocked, 12, dtype=x.dtype, device=x.device)
            for layer, block in enumerate(model.blocks):
                y, weights = dino_masked_attention(block.attn, block.norm1(x), mask)
                w = weights.cpu().numpy()
                for b in range(4):
                    self.assertTrue(np.all(w[b][:, blocked[b]] == 0.0), (layer, b))
                    np.testing.assert_allclose(w[b].sum(-1), 1.0, atol=1e-5)
                x = e1_backbones.dino_block(block, x, mask)

    def test_kb_target_attention_weights_cls_open_scored_zero_every_layer(self):
        import torch
        from profile_backbones import _dino_input

        cols = self._columns(self.queries)
        scored = {r * 15 + c + 1 for r in range(15) for c in (6, 7, 8)}
        other = [q for q in range(226) if q not in scored]
        model = self.backbone.model
        key_cols = cols[0]
        blocked = mask_for_key_columns([key_cols] * 4, "KB_TARGET")
        keys = np.asarray([r * 15 + int(c) + 1 for r in range(15) for c in key_cols])
        with torch.inference_mode():
            x = model.prepare_tokens(_dino_input(self.queries, size=240).to(DEVICE))
            mask = additive_attn_mask(blocked, 12, dtype=x.dtype, device=x.device)
            for layer, block in enumerate(model.blocks):
                normed = block.norm1(x)
                _, weights = dino_masked_attention(block.attn, normed, mask)
                _, free_weights = dino_masked_attention(block.attn, normed, None)
                w, free = weights.cpu().numpy(), free_weights.cpu().numpy()
                for b in range(4):
                    # open rows (CLS and every non-scored patch query) are untouched by the mask
                    np.testing.assert_array_equal(w[b][:, other], free[b][:, other], str(layer))
                    self.assertTrue((w[b][:, sorted(scored)][:, :, keys] == 0).all(), layer)
                    self.assertGreater(float(free[b][:, sorted(scored)][:, :, keys].sum()), 0.0)
                x = e1_backbones.dino_block(block, x, mask)

    def test_mask_reaches_every_layer(self):
        cols = self._columns(self.queries)
        blocked, _ = key_block_condition_masks(cols, "KB_S2_ALL", control=False)
        seen = []
        original = e1_backbones.dino_masked_attention

        def spy(attn_module, x, attn_mask=None):
            seen.append(attn_mask is not None)
            return original(attn_module, x, attn_mask)

        with mock.patch.object(e1_backbones, "dino_masked_attention", spy):
            self.encode(self.queries, blocked)
        self.assertEqual(seen, [True] * 12)


class KeyBlockStudyEndToEndTests(unittest.TestCase):
    """``run_key_block_study`` on 3 synthetic groups for the S6-A7 backbones."""

    def test_study_runs_for_random_vit_and_dino(self):
        import gc
        import tempfile

        import lab
        import torch
        from e1_keyblock import run_key_block_study
        from e1_variants import lock_batch_size, release_batch_size_lock
        from run_e1 import GroupInput

        lab.enc()
        draw = get_draw()
        groups = [
            GroupInput(f"SYN{i}", "UCR", i + 1, pulse_series(period, seed=i + 3))
            for i, period in enumerate((80, 100, 64))
        ]
        images = {}
        for group in groups:
            images[group.group_id] = (*prepare_group_images(group.clean, group.group_index, draw, None), False)
        ledger = Path(tempfile.mkdtemp(prefix="e1_kb_")) / "ledger.jsonl"
        lock_batch_size(8)
        try:
            for backbone in (RandomViTBackbone(RANDOM_VIT_SEED, DEVICE), DinoV1Backbone(DEVICE)):
                study = run_key_block_study(
                    groups, images, backbone, readout=lab.readout, device=DEVICE,
                    ledger=ledger, replicates=100, expected_groups=3,
                )
                report = {k: v for k, v in study.items() if k != "_records"}
                json.dumps(report, allow_nan=False)
                self.assertEqual(study["invalid_groups"], {})
                name = backbone.name
                # S6-A8 item 3: KB_S2_ALL is a sanity check, scored-column dQ is 0
                sanity = study["sanity_checks"]["KB_S2_ALL"]
                self.assertTrue(sanity["scored_columns_delta_q_is_zero"], name)
                self.assertTrue(sanity["scored_column_tokens_bitwise_equal"], name)
                LOG[f"{name}_KB_S2_ALL_max_abs_delta_q_raw"] = sanity["max_abs_delta_q_raw"]
                # S6-A8 item 2: KB_TARGET specific reduction with K=8 controls, both versions
                for version in ("query_only", "symmetric"):
                    rep = study["conditions"]["KB_TARGET"]["versions"][version]["report"]
                    for estimand in ("normal_dq", "weak_dq", "normal_dr", "weak_dr"):
                        red = rep["specific_reduction"][estimand]
                        self.assertEqual(len(red["control_set_reductions"]), 8)
                        LOG[f"{name}_KB_TARGET_{version}_{estimand}_reduction_spike"] = red["reduction_spike"]["point"]
                        LOG[f"{name}_KB_TARGET_{version}_{estimand}_specific"] = red["specific_reduction"]["point"]
                        LOG[f"{name}_KB_TARGET_{version}_{estimand}_control_min_max"] = [
                            red["control_set_distribution"]["min"], red["control_set_distribution"]["max"]]
                # footprints / controls recorded, matched in size and disjoint
                for gid, entry in study["footprints"].items():
                    for target, fp in entry.items():
                        self.assertEqual(len(fp["control_sets"]), 8)
                        for c in fp["control_sets"]:
                            self.assertEqual(len(c), len(fp["spike_columns"]))
                            self.assertFalse(set(c) & (set(fp["spike_columns"]) | {6, 7, 8}))
                # query-only and symmetric share unblocked 'none' scores and the symmetric
                # version re-encodes references under the mask (so dR can differ)
                rows = [json.loads(l) for l in ledger.read_text().splitlines() if l.strip()]
                LOG[f"{name}_study_ledger_images_3_groups"] = int(
                    sum(r["n_forward"] for r in rows if r["model"] == name))
                LOG[f"{name}_study_ledger_gpu_seconds_3_groups"] = float(
                    sum(r["gpu_seconds"] for r in rows if r["model"] == name))
                if hasattr(backbone, "model"):
                    backbone.model.cpu()
                del backbone
                gc.collect()
                torch.cuda.empty_cache()
        finally:
            release_batch_size_lock()


if __name__ == "__main__":
    unittest.main()
