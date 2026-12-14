"""P4-A7.3(b,c): synthetic ROUTE checks. No access to real training data."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"S7_P4"))
import p4_route as route
import p4_synthetic as synth

SEED = 202712142355
OLD_SHA = "85f237d148b93b5e8433ef1827e65770b57afe44060336ed87de527c10c820b9"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original():
    # Supply the pre-change source beside this test or via P4_BEFORE.
    path = Path(os.environ.get("P4_BEFORE", HERE/"original.py"))
    assert sha(path) == OLD_SHA
    spec = importlib.util.spec_from_file_location("route_before", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def case(tmp_path):
    synth.prepare(tmp_path)
    rows, tokens, labels, _, scores, recipe = synth.fixture()
    receipt = json.loads((tmp_path/"upstream/s7_p2_nested_training_receipt.json").read_bytes())

    def inputs(module):
        return {s: module.series(tokens[s], scores[s]) for s in tokens}
    return rows, labels, receipt, recipe, inputs


def test_targets_only_for_current_training_ids(case):
    rows, labels, receipt, recipe, inputs = case
    names = {id(y): s for s, y in labels.items()}
    calls, checked = [], []
    window_targets = route.p2.window_targets
    positive_weight = route.p2._positive_weight

    def targets(y, starts):
        calls.append(names[id(y)])
        return window_targets(y, starts)

    def weight(ids, groups, targets, cap):
        assert calls == list(ids) == list(targets)
        checked.append(set(calls))
        calls.clear()
        return positive_weight(ids, groups, targets, cap)

    with patch.object(route.p2, "window_targets", targets), \
            patch.object(route.p2, "_positive_weight", weight):
        splits = route.partitions(rows, inputs(route), labels, receipt, recipe)
    assert not calls and len(checked) == len(splits) == 5
    for actual, split in zip(checked, splits):
        assert actual == set(labels) - set(split["test_ids"])


def bits(x):
    a = np.ascontiguousarray(x)
    return a.dtype.str, a.shape, a.tobytes()


def compare(a, b):
    for left, right in zip(a[:2], b[:2]):
        assert left.keys() == right.keys()
        for sid in left:
            assert bits(left[sid]) == bits(right[sid])
    assert set(a[2]) == set(b[2]) == set(route.pipe.SEEDS)
    for seed in route.pipe.SEEDS:
        paths = [Path(run[2][seed]) for run in (a, b)]
        ca, cb = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
        sa, sb = ca.pop("state_dict"), cb.pop("state_dict")
        assert ca == cb and sa.keys() == sb.keys()
        for key in sa:
            assert bits(sa[key].numpy()) == bits(sb[key].numpy())
        with np.load(paths[0].parent/f"oof_{seed}.npz", allow_pickle=False) as za, \
                np.load(paths[1].parent/f"oof_{seed}.npz", allow_pickle=False) as zb:
            assert set(za.files) == set(zb.files) == set(a[0])
            for sid in za.files:
                assert bits(za[sid]) == bits(zb[sid])


def train(module, root, rows, labels, inputs, split, recipe):
    name = f"fold_{split['fold']}"
    return module.fit_split(root/name, name, rows, split["test_ids"], labels, inputs(module),
                            recipe, torch.device("cpu"), lambda: None, module.ARM)


def test_random_heldout_permutation(case, tmp_path):
    rows, labels, receipt, recipe, inputs = case
    rng = np.random.default_rng(SEED)
    splits = route.partitions(rows, inputs(route), labels, receipt, recipe)
    for split in splits:
        changed = dict(labels)
        for sid in sorted(split["test_ids"]):
            changed[sid] = rng.permutation(labels[sid])
            assert not np.array_equal(changed[sid], labels[sid])
        a = train(route, tmp_path/"base", rows, labels, inputs, split, recipe)
        b = train(route, tmp_path/"permuted", rows, changed, inputs, split, recipe)
        compare(a, b)


@pytest.mark.skipif(not os.environ.get("P4_BEFORE") and not (HERE/"original.py").exists(),
                    reason="supply pre-change p4_route.py via P4_BEFORE for the historical replay")
def test_before_after(case, tmp_path):
    rows, labels, receipt, recipe, inputs = case
    before = original()
    old = before.partitions(rows, inputs(before), labels, receipt, recipe)
    new = route.partitions(rows, inputs(route), labels, receipt, recipe)
    assert old == new
    for a, b in zip(old, new):
        compare(train(before, tmp_path/"old", rows, labels, inputs, a, recipe),
                train(route, tmp_path/"new", rows, labels, inputs, b, recipe))
