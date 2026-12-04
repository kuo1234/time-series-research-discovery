"""Stream to the approved remote venv via stdin. No weights, ViT, or CUDA."""
import ast
import csv
import hashlib
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import numpy as np
import torch
from open_clip.transformer import ResidualAttentionBlock

home = Path.home()
agent = home / "core2612/S2_S2C_forkenc"
core_path = home / "i96_r1/code_v5"
sys.path[:0] = [str(agent), str(core_path), str(core_path / "vendor_i94")]
fork = importlib.import_module("s2_fork_encoder")


def production_mask_expression():
    """Run exactly the mask-packing statements from _forward, without a tower."""
    tree = ast.parse((agent / "s2_fork_encoder.py").read_text())
    forward, = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                and n.name == "_forward"]
    assignments = [
        n for n in ast.walk(forward) if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "attn_mask"
    ]
    assert len(assignments) == 2
    return compile(ast.Module(body=assignments, type_ignores=[]), "mask-packing", "exec")


def test_distinct_per_image_masks():
    torch.manual_seed(49163)
    torch.set_num_threads(1)
    batch, heads, rows, cols = 3, 2, 2, 3
    keys = [{0}, {1, 5}, {2, 3, 4}, {5}]
    rule = fork.Intervention(mode="key_block", key_tokens=keys, cls_mode="both")
    mask = fork.build_forbidden_mask(rule.for_batch(1, 4), batch, rows, cols)
    # Independent oracle for CLS=0 and the row-major patch-token IDs +1.
    expected = np.zeros_like(mask)
    for i, key_set in enumerate(keys[1:]):
        for q in range(rows * cols + 1):
            for k in range(rows * cols + 1):
                expected[i, q, k] = ((q == 0 or q - 1 not in key_set) and k - 1 in key_set
                                     or q > 0 and q - 1 not in key_set and k == 0)
    np.testing.assert_array_equal(mask, expected)
    tokens = torch.randn(batch, 1 + rows * cols, 8, device="cpu")
    pack = production_mask_expression()
    blocked_t = torch.from_numpy(mask)
    for batch_first in (True, False):
        block = ResidualAttentionBlock(8, heads, batch_first=batch_first).eval()
        x = tokens if batch_first else tokens.transpose(0, 1)
        scope = dict(torch=torch, x=x, heads=heads, blocked_t=blocked_t)
        exec(pack, scope)
        actual_mask = scope["attn_mask"]
        for b in range(batch):
            for h in range(heads):
                assert torch.equal(actual_mask[b * heads + h].isneginf(), blocked_t[b])
        additive = torch.zeros(blocked_t.shape).masked_fill_(blocked_t, float("-inf"))
        with torch.inference_mode():
            actual = block(x, attn_mask=actual_mask)
            singles = [block(tokens[b:b + 1] if batch_first else tokens[b:b + 1].transpose(0, 1),
                             attn_mask=additive[b]) for b in range(batch)]
            expected_output = torch.cat(singles, dim=0 if batch_first else 1)
            wrong_order = additive.repeat(heads, 1, 1)  # deliberately head-major
            wrong = block(x, attn_mask=wrong_order)
        torch.testing.assert_close(actual, expected_output, rtol=1e-5, atol=1e-6)
        err = (actual - expected_output).abs().max().item()
        wrong_err = (wrong - expected_output).abs().max().item()
        assert wrong_err > 1e-3
        print(f"batch_first={batch_first}: max |batch-single|={err:.8g}; "
              f"head-major negative control={wrong_err:.8g}")


def test_renderer():
    own = fork.core.pl.Own()
    raw = 0.2 + 0.06 * np.sin(np.arange(480) / 9)
    raw[112] = 2.0
    mask = np.zeros(raw.shape, dtype=bool)
    mask[112] = True
    fit = own.fit(raw)
    repaired = fork.repair_render(raw, fit, mask, own=own, starts=(0, 60, 240))
    assert repaired.view_indices == (0, 1)
    for index, start in enumerate((0, 60)):
        fixed = fork.core.pl.draw(own.apply(repaired.series, fit)[start:start + 240], start)
        refitted = fork.core.pl.draw(own.apply(repaired.series, own.fit(repaired.series))[start:start + 240], start)
        np.testing.assert_array_equal(repaired.images_by_view[index], fixed)
        assert not np.array_equal(repaired.images_by_view[index], refitted)
    print("Own fixed-fit exact on both views; refit negative control differs")

    baseline = 0.35 + 0.12 * np.sin(np.arange(240) / 7.3)
    gold = fork.core.pl.draw(baseline, 60)
    cases = []
    for point in (13, 14, 15, 16, 29, 30, 45, 61, 109, 110, 111, 112, 223, 236):
        original = baseline.copy()
        original[point] = 0.80
        time_mask = np.zeros(300, dtype=bool)
        time_mask[60 + point] = True
        footprint = fork.footprint(time_mask, 60)
        changed = np.flatnonzero(np.any(fork.core.pl.draw(original, 60) != gold, axis=0))
        missed = sorted(set(changed // 16) - set(footprint.patch_columns))
        if missed:
            cases.append((point, changed.tolist(), footprint.patch_columns.tolist(), missed))
    assert cases
    print("Raster changes outside spill_px=1 (point, changed_px, footprint_patch, missed_patch):", cases[:3])

    edge_mask = np.zeros(480, dtype=bool)
    edge_mask[239] = True
    assert fork.footprint(edge_mask, 240, spill_px=1).pixel_columns.size == 0
    no_spill = fork.repair_render(raw, fit, edge_mask, own=own, starts=(0, 240), spill_px=0)
    wide_spill = fork.repair_render(raw, fit, edge_mask, own=own, starts=(0, 240), spill_px=16)
    assert no_spill.view_indices == wide_spill.view_indices == (0,)
    print("Changing repair_render spill_px 0→16 leaves redraw list unchanged")


def test_ledger_failure():
    pilot = importlib.import_module("gpu_pilot")
    enc = Mock()
    enc.tokens.side_effect = RuntimeError("simulated batch failure")
    with patch.object(pilot.torch.cuda, "synchronize"), patch.object(pilot, "append_ledger") as ledger:
        try:
            pilot.encode_logged(enc, np.zeros((1, 2, 2)), "test", "code")
        except RuntimeError as error:
            assert str(error) == "simulated batch failure"
        else:
            raise AssertionError("simulated failure should propagate")
        enc.tokens.assert_called_once()
        ledger.assert_not_called()
    print("Simulated failure reaches tokens without creating a ledger row")


def test_parity_artifacts():
    p1 = home / "i96_r1/p1/run"
    i1 = home / "i102/out/i1/ledger.jsonl"
    plan = {f"{r['base']}|{r['cond']}": r for r in json.loads((p1 / "plan.json").read_text())["cases"]}
    manifest = {f"{r['base']}|{r['cond']}": r for r in json.loads((p1 / "cache_manifest.json").read_text())["entries"]}
    i1_rows = {r["key"]: r for r in map(json.loads, i1.read_text().splitlines()) if r["key"] != "smoke"}
    with (agent / "verified_raw_inputs.csv").open() as handle:
        expected_raw = {r["key"]: r["raw_sha256"] for r in csv.DictReader(handle)}
    with (agent / "raw_render_parity_by_case.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len({r["key"] for r in rows}) == 252
    assert {r["key"] for r in rows} == set(plan) | {f"I1|{key}" for key in i1_rows}
    assert set(plan) == set(manifest) == set(expected_raw)
    for r in rows:
        key = r["key"]
        if key.startswith("I1|"):
            assert r["i1_render_sha256"] == r["i1_render_expected"] == i1_rows[key[3:]]["render_sha256"]
            assert r["i1_render_match"] == "True"
            continue
        assert r["raw_sha256"] == r["h1_raw_sha256"] == r["plan_raw_sha256"]
        assert r["raw_sha256"] == expected_raw[key] == plan[key]["raw_sha256"] == manifest[key]["raw_sha256"]
        assert r["raw_match_h1"] == r["raw_match_plan"] == "True"
        for kind in ("global", "tile"):
            assert r[f"{kind}_render_sha256"] == r[f"{kind}_render_expected"] == manifest[key][f"{kind}_render_sha256"]
            assert r[f"{kind}_render_match"] == "True"
    print(f"Case CSV against archived expected hashes: P1={len(plan)}, I1={len(i1_rows)}; 0 mismatches")
    for name in ("verified_raw_inputs.csv", "ledger.jsonl"):
        print(name, hashlib.sha256((agent / name).read_bytes()).hexdigest())

    parity = importlib.import_module("parity_replay")
    base = "AR2_202612010001"
    cond = "WS|SPIKE4_a0.4|SHIFT128_a3|NEAR"
    key = f"{base}|{cond}"
    fixture = next(b for b in parity.fx.bases("DEV", n_per_gen=2) if b.name == base)
    cases = parity.fx.conditions(fixture, parity.fx.WEAK_CORE, parity.STRONG, parity.fx.POS_CORE)
    raw = cases[cond]["x"]
    partner = cases[parity.partner(cond)]["x"]
    own = parity.core.pl.Own()
    fit = own.fit(raw)
    z = own.apply(partner, fit)
    global_views = np.stack(parity.core.pl.render_series(raw, own))
    tiles = np.stack([tile for view in global_views for tile in parity.core.tiles_of(view)])
    tilde_views = np.stack([parity.core.pl.draw(z[s:s + 240], s) for s in parity.core.STARTS60])
    assert parity.raw_sha(raw) == expected_raw[key]
    assert parity.array_sha(global_views) == manifest[key]["global_render_sha256"]
    assert parity.array_sha(tiles) == manifest[key]["tile_render_sha256"]
    assert parity.array_sha(tilde_views) == i1_rows[key]["render_sha256"]
    time_mask = np.zeros(len(raw), dtype=bool)
    strong, = [e for e in cases[cond]["labels"]["events"] if e["cls"] == "strong"]
    time_mask[strong["start"]:strong["end"]] = True
    misses = []
    for i, s in enumerate(parity.core.STARTS60):
        footprint = fork.footprint(time_mask, s)
        changed = np.flatnonzero(np.any(global_views[i] != tilde_views[i], axis=0))
        missed = sorted(set(changed // 16) - set(footprint.patch_columns))
        if missed:
            misses.append((i, missed))
    print(f"Direct rerender: {key} raw/global/tile/I1 hashes match; "
          f"pixel-change patch columns outside gold footprint: {misses}")


test_distinct_per_image_masks()
test_renderer()
test_ledger_failure()
test_parity_artifacts()
