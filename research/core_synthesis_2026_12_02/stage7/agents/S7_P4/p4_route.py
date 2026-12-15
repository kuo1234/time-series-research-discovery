"""P4-ROUTE: P2's APP and training recipe with six fixed evidence streams."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("S7_P2", "S7_P3")]
import p2_data as data
import p2_model as p2
import p2_pipeline as pipe
import p2_eval
import p3_eval
import p4_pt
import s7_p1 as s7

ARM = "P4-ROUTE"
SERIES = "P4-SERIES"
LEN = "P4-LEN"
DB = "database_diagnostic"
FIXED = ("B0", "R1a", "R1b-x30", "R1b-k3", "R2", "B0__T7_k3")
EXPERTS = (*FIXED, "APP")
PT_EXPERTS = (*FIXED, "PT", "APP")
SEED = 202712132101


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Route(nn.Module):
    def __init__(self, arm=ARM):
        super().__init__()
        require(arm in (ARM, SERIES, p4_pt.ARM), "unknown trained arm")
        self.arm = arm
        self.experts = PT_EXPERTS if arm == p4_pt.ARM else EXPERTS
        self.n_fixed = len(self.experts) - 1
        self.app = p2.P5_MODELS.APPPointModel()
        self.context_proj = nn.Linear(128, 32)
        self.gate = nn.Sequential(nn.Linear(128 + 32 + 3*self.n_fixed, 64), nn.GELU(),
                                  nn.Linear(64, len(self.experts)))

    def encode_features(self, token):
        return torch.relu(self.app.proj(self.app.norm(token)))

    def forward(self, token, fixed, stats, hidden_mean, *, return_gate=False, sequence_ids=None):
        b = len(token)
        require(token.shape == (b, 15, 896) and fixed.shape == (b, 15, self.n_fixed)
                and stats.shape == (b, 3*self.n_fixed) and hidden_mean.shape == (b, 128),
                "misaligned P4 inputs")
        hidden = self.encode_features(token)
        appearance = self.app(token).reshape(b, 15, 16).mean(-1, keepdim=True)
        context = torch.cat((stats, self.context_proj(hidden_mean)), dim=-1)
        if self.arm == SERIES:
            # Pool only same-series windows in this forward; ctx32 stays as in ROUTE.
            if sequence_ids is None:
                sequence_ids = [0] * b
            require(len(sequence_ids) == b, "wrong series membership")
            first, inverse = np.unique(sequence_ids, return_index=True, return_inverse=True)[1:]
            membership = torch.as_tensor(inverse, device=hidden.device)
            pooled = hidden.new_zeros(len(first), 128).index_add(0, membership, hidden.mean(1))
            pooled = pooled / hidden.new_tensor(np.bincount(inverse))[:, None]
            # P4-A6 straight-through: forward value is the full-series cached mean
            # (as at inference and in ROUTE's ctx32); gradient still flows to APP.
            require(torch.equal(hidden_mean, hidden_mean[first][membership]),
                    "one cached mean per series")
            pooled = hidden_mean[first] + (pooled - pooled.detach())
            gate_input = torch.cat((pooled, context[first]), dim=-1)
            weights = self.gate(gate_input).softmax(-1)[membership, None, :].expand(-1, 15, -1)
        else:
            gate_input = torch.cat((hidden, context[:, None, :].expand(-1, 15, -1)), dim=-1)
            weights = self.gate(gate_input).softmax(-1)
        experts = torch.cat((fixed, appearance), dim=-1)
        logits = (weights * experts).sum(-1)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite P4 logits")
        return (logits, weights, experts) if return_gate else logits


def counts():
    def count(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    base, route = count(p2.P2EGRModel(2)), count(Route())
    require(base == 530212 and route - base == 12 * 64 + 4 * 65, "unexpected capacity")
    series_count = count(Route(SERIES))
    require(series_count == route, "capacity mismatch")
    return {"P2": base, ARM: route, SERIES: series_count, "delta": route - base}


def series(token, scores):
    starts, length = token["starts"], token["length"]
    require(np.array_equal(starts, np.arange(0, length - 239, 60))
            and token["tokens"].shape == (len(starts), 15, 896)
            and np.isfinite(token["tokens"]).all(), "bad token or starts")
    grids, logits = [], []
    for name in FIXED:
        values = scores[name]
        require(values.shape == (length,) and np.isfinite(values).all(), f"invalid {name}")
        grids.append(data.point_scores_to_grid_max(values, starts))
        logits.append(data.point_scores_to_column_rank_logits(values, starts))
    # P2 computes three independent statistics per slot and accepts pairs.
    stats = np.concatenate([data.grid_context_stats(grids[i:i+2]) for i in (0, 2, 4)])
    return data.P2SeriesInput(token["tokens"], np.stack(logits, axis=-1), starts,
                              length, stats, token["token_sha256"], FIXED)


def scale(train_ids, items):
    # Same train-only float64 reduction / float32 transformation as P2.
    ids = sorted(train_ids)
    stats = np.stack([items[s].sequence_stats for s in ids])
    mean = stats.mean(0, dtype=np.float64).astype(np.float32)
    std = stats.std(0, dtype=np.float64).astype(np.float32)
    std[std < 1e-8] = 1
    ctx = {s: (item.sequence_stats - mean) / std for s, item in items.items()}
    require(np.isfinite(list(ctx.values())).all(), "nonfinite scaled context")
    return ctx, dict(fit_ids=ids, mean=mean.tolist(), scale=std.tolist())


def partitions(records, items, labels, receipt, recipe, *, phase1_store=None, phase1=None):
    """Verify every split and reconstruct P2's two columns before any P4 fit."""
    ids = [r["id"] for r in records]
    require(len(set(ids)) == len(ids) and set(ids) == set(items) == set(labels),
            "invalid common cohort")
    for s in ids:
        require(labels[s].shape == (items[s].length,) and np.isin(labels[s], [0, 1]).all()
                and 0 < labels[s].sum() < items[s].length, f"invalid label {s}")
    require(receipt["recipe"] == recipe.receipt() and receipt["seeds"] == list(pipe.SEEDS)
            and receipt["cohort_ids"] == sorted(ids) and len(receipt["folds"]) == 5,
            "P2 recipe/seeds/cohort mismatch")
    groups = {r["id"]: r["group_id"] for r in records}
    audit = []
    for k, held in s7.make_outer_folds(records).items():
        test = set(held)
        train = sorted(set(ids) - test)
        row, = [r for r in receipt["folds"] if r["fold"] == k]
        require(test and train and row["test_ids"] == sorted(test) and row["train_ids"] == train
                and row["context_scaler"]["fit_ids"] == train, f"fold {k} split mismatch")
        ordered = [s for s in ids if s not in test]
        targets = {s: p2.window_targets(labels[s], items[s].starts) for s in ordered}
        positive = p2._positive_weight(ordered, groups, targets, recipe.pos_weight_cap)
        fits = [r for r in receipt["training"] if r["outer_fold"] == k and r["mode"] == "P2"]
        steps = len({groups[s] for s in ordered})
        require([r["seed"] for r in fits] == list(pipe.SEEDS) and all(
            r["train_ids"] == ordered and sorted(r["test_ids"]) == sorted(test)
            and r["positive_weight"] == positive and r["steps_per_epoch"] == steps
            and r["epochs"] == recipe.epochs for r in fits), f"fold {k} P2 training mismatch")
        choice = row["phase1_selection_applied_to_train_and_test"]["selection"]
        if phase1_store is None:
            require(choice in (dict(R=None, T=None, H=None), dict(R=None, T="T7", H=None)),
                    "unexpected P2 fixed expert")
            offset = 15 if choice["T"] else 0
            common = {s: np.r_[v.sequence_stats[offset:offset+3], v.sequence_stats[:3]]
                      for s, v in items.items()}
        else:
            # Recut folds can select any registered R/T/H combination.
            oof = data.validate_phase1_oof(phase1, records)
            require(choice == data.phase1_outer_selection(phase1, k, oof, records),
                    f"fold {k} Phase 1 choice mismatch")
            expected = phase1["a8_inputs"][str(k)]
            require(row["a8_inputs"] == expected and set(expected) == set(ids),
                    f"fold {k} P2 input receipt mismatch")
            common = {}
            for s, v in items.items():
                pair = (phase1_store.combination_score(s, choice), phase1_store.b0(s))
                require([data.array_sha256(a) for a in pair] == expected[s],
                        f"fold {k} {s} Phase 1 score mismatch")
                common[s] = data.grid_context_stats(
                    [data.point_scores_to_grid_max(a, v.starts) for a in pair])
        scaler = data.SequenceStatsScaler.fit(train, common).receipt()
        for key in ("mean", "scale", "fit_ids_sha256"):
            require(scaler[key] == row["context_scaler"][key], f"fold {k} P2 {key} mismatch")
        _, fitted = scale(train, items)
        audit.append(dict(fold=k, train_ids=train, test_ids=sorted(test), scaler=fitted,
                          p2_choice=choice, p2_shared_context_verified=True,
                          positive_weight=positive, steps_per_epoch=steps))
    require(len(audit) == 5, "missing outer fold")
    return audit


@torch.no_grad()
def sequence_prediction(model, item, ctx, device, *, window_mean=False):
    """Pool across all windows, including when a series spans multiple batches.

    ``window_mean`` (SERIES only, P4-A6 plan-B control): each window's gate reads
    its own column-mean feature; the series weight is the mean of those softmaxes.
    """
    require(not window_mean or model.arm == SERIES, "window-mean control requires SERIES")
    mean = torch.as_tensor(item.hidden_mean, device=device)
    context = torch.cat((torch.as_tensor(ctx, device=device), model.context_proj(mean)))
    if model.arm == SERIES and not window_mean:
        # fit_once freshly computed the exact full-series feature mean with
        # the final model, not the epoch-start training cache.
        weights = model.gate(torch.cat((mean, context))).softmax(-1)
    elif model.arm != SERIES:
        require(model.arm == ARM, "mean gate requires ROUTE")
    outputs, gates = [], []
    for i in range(0, len(item.starts), 64):
        sl = slice(i, i+64)
        tok = torch.as_tensor(item.tokens[sl], dtype=torch.float32, device=device)
        fixed = torch.as_tensor(item.expert_logits[sl], device=device)
        if model.arm == SERIES:
            app = model.app(tok).reshape(-1, 15, 16).mean(-1, keepdim=True)
            experts = torch.cat((fixed, app), -1)
            if window_mean:
                own = model.encode_features(tok).mean(1)
                gate = model.gate(torch.cat((own, context.expand(len(tok), -1)), -1))
                gates.append(gate.softmax(-1)[:, None, :])
        else:
            _, gate, experts = model(tok, fixed, torch.as_tensor(ctx, device=device).expand(len(tok), -1),
                                     mean.expand(len(tok), -1), return_gate=True)
            gates.append(gate)
        outputs.append(experts)
    if gates:
        weights = torch.cat(gates).double().mean((0, 1)).float()
    logits = (torch.cat(outputs) * weights).sum(-1)
    windows = logits.repeat_interleave(16, dim=1).sigmoid().cpu().numpy()
    return p2.stitch_window_probabilities(windows, item.starts, item.length), weights.cpu().numpy()


def fit_once(train, test, labels, items, ctx, seed, recipe, device, guard, arm, controls=None):
    ids = [r["id"] for r in train]
    require(set(labels) == set(ids) and not set(ids).intersection(test), "held-out leakage")
    p2._set_seed(seed, device)
    targets = {s: p2.window_targets(labels[s], items[s].starts) for s in ids}
    groups = {r["id"]: r["group_id"] for r in train}
    pos = p2._positive_weight(ids, groups, targets, recipe.pos_weight_cap)
    refs = {}
    for s in ids:
        refs.setdefault(groups[s], []).extend((s, j) for j in range(len(items[s].tokens)))
    model = Route(arm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate,
                                  weight_decay=recipe.weight_decay)
    rng = np.random.default_rng(seed)
    for epoch in range(recipe.epochs):
        model.eval()
        for s in ids:
            guard()
            items[s].hidden_mean = p2._model_hidden_mean(model, items[s].tokens, device)
        samples, weights = p2._sample_group_epoch(refs, rng, recipe.windows_per_group_per_epoch)
        model.train()
        for start in range(0, len(samples), recipe.batch_size):
            guard()
            batch = samples[start:start+recipe.batch_size]
            token, fixed, target, stats = [
                torch.from_numpy(a).to(device) for a in p2._batch_arrays(batch, items, targets, ctx)]
            means = torch.from_numpy(np.stack([items[s].hidden_mean for s, _ in batch])).to(device)
            loss = F.binary_cross_entropy_with_logits(
                model(token, fixed, stats, means, sequence_ids=[s for s, _ in batch]),
                target, reduction="none",
                pos_weight=torch.tensor(pos, dtype=torch.float32, device=device)).mean(1)
            loss = (loss * torch.as_tensor(weights[start:start+len(batch)], device=device)).sum() * len(refs)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), recipe.gradient_clip_norm)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite gradient")
            optimizer.step()
    model.eval()
    scores, gates = {}, {}
    for s in test:
        guard()
        items[s].hidden_mean = p2._model_hidden_mean(model, items[s].tokens, device)
        if arm == p4_pt.ARM:
            scores[s], gates[s] = p4_pt.predict(model, items[s], ctx[s], device,
                                                controls=controls, sid=s)
        elif arm == SERIES:
            scores[s], gates[s] = sequence_prediction(model, items[s], ctx[s], device)
        else:
            scores[s], gates[s] = p2._predict_one(model, "P2", items[s], ctx[s], device)
        validate_gate(gates[s], model.experts)
    return model.cpu().state_dict(), scores, gates


def validate_gate(g, experts=EXPERTS):
    require(g.shape == (len(experts),) and np.isfinite(g).all() and (g >= 0).all()
            and abs(float(g.sum()) - 1) < 1e-6, "invalid gate")


def fit_split(root, name, records, held, labels, items, recipe, device, guard, arm=ARM, controls=None):
    train = [r for r in records if r["id"] not in held]
    y = {r["id"]: labels[r["id"]] for r in train}
    ctx, scaler = scale(y, items)
    predictions, gates, files = {}, {}, {}
    variants = {}
    root.mkdir(parents=True)
    for seed in pipe.SEEDS:
        print("fit", arm, name, seed, flush=True)
        for attempt in range(2):
            try:
                extra = {} if controls is not None else None
                state, pred, gate = fit_once(train, held, y, items, ctx, seed, recipe, device, guard, arm, extra)
                break
            except FloatingPointError:
                if attempt:
                    raise
                print("numerical retry", name, seed, flush=True)
        path = root / f"route_{seed}.pt"
        experts = PT_EXPERTS if arm == p4_pt.ARM else EXPERTS
        torch.save(dict(state_dict=state, arm=arm, experts=experts, seed=seed, split=name,
                        scaler=scaler, recipe=recipe.receipt(), numerical_retry_count=attempt), path)
        files[seed] = str(path)
        predictions[seed], gates[seed] = pred, gate
        if held:
            pipe._save_score(root / f"oof_{seed}.npz", pred)
            for key, values in (extra or {}).items():
                variants.setdefault(key, {})[seed] = values
                pipe._save_score(root / f"{key}_{seed}.npz", values)
    for key, values in variants.items():
        controls.setdefault(key, {}).update(p2.mean_seed_probabilities(values))
    return p2.mean_seed_probabilities(predictions), p2.mean_seed_probabilities(gates), files


def select_references(records, phase1):
    """Review R13 appendix: preserve outer.oof order and expert tie order."""
    import pandas as pd
    import sklearn
    from sklearn.tree import DecisionTreeRegressor

    arms = ["R1a", "R1b-x30", "R1b-k3", "R2", "T7", "B0"]
    x = pd.DataFrame(phase1["outer"]["oof"]).set_index("id", verify_integrity=True)
    meta = pd.DataFrame(records).set_index("id", verify_integrity=True)
    require(set(x.index) == set(meta.index) and set(x.fold) == set(range(1, 6))
            and x.group_id.equals(meta.loc[x.index, "group_id"])
            and x.groupby("group_id").fold.nunique().max() == 1, "reference cohort mismatch")
    x = x.join(meta[["T", "dataset"]])
    rows = pd.DataFrame(phase1["single_component_rows"])
    q = rows.pivot(index="id", columns="component", values="delta_VUS-PR")
    q = q.loc[x.index, arms[:-1]].copy()
    q["B0"] = 0.
    require(np.isfinite(q.values).all() and np.isfinite(x["B0_VUS-PR"]).all()
            and (x["T"] > 0).all(), "invalid Phase 1 reference data")
    choices = {LEN: {}, DB: {}}
    for fold in range(1, 6):
        tr = x.fold != fold
        w = 1 / x[tr].groupby("group_id").fold.transform("size")
        tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=30, random_state=104)
        tree.fit(x.loc[tr, ["T"]], q[tr], sample_weight=w)
        pick = tree.predict(x.loc[~tr, ["T"]]).argmax(axis=1)
        choices[LEN].update(zip(x.index[~tr], (arms[i] for i in pick)))
        for db, test in x[~tr].groupby("dataset"):
            train = tr & (x.dataset == db)
            require(train.any(), "unseen database")
            best = q[train].groupby(x.loc[train, "group_id"]).mean().mean().idxmax()
            choices[DB].update(dict.fromkeys(test.index, best))
    base = x["B0_VUS-PR"]
    metrics = {"B0": {s: {"VUS-PR": float(v)} for s,v in base.items()}}
    for name, picked in choices.items():
        metrics[name] = {s: {"VUS-PR": float(base.at[s] + q.at[s, picked[s]])} for s in x.index}
    return dict(metrics=metrics, choices=choices, sklearn=sklearn.__version__)


def contrast(metrics, records, right, metric, left=ARM, seed=SEED):
    result = dict(left=left, right=right, metric=metric, strata={})
    for scope in ("overall", *p3_eval.STRATA):
        groups = {r["id"]: r["group_id"] for r in records
                  if scope == "overall" or r["stratum"] == scope}
        delta = {s: metrics[left][s][metric] - metrics[right][s][metric] for s in groups}
        summary, _ = p3_eval._group_bootstrap_summary(
            delta, {s: {"group_id": g} for s, g in groups.items()}, name=scope, seed=seed)
        if scope == "overall":
            result["overall"] = summary
        else:
            result["strata"][scope] = summary
    return result


def classify(primary):
    # Identical harm-first thresholds, but no multiplicity gate for this single arm.
    return p3_eval.classify_p3_effect(primary["overall"], primary["strata"],
                                      holm_passed=True).replace("P3_", "P4_")


def gate_summary(records, gates, labels, experts=EXPERTS):
    require(set(gates) == set(labels), "incomplete gate coverage")
    for gate in gates.values():
        validate_gate(gate, experts)
    means = {}
    for scope in ("overall", *p3_eval.STRATA):
        rows = [gates[r["id"]] for r in records if scope == "overall" or r["stratum"] == scope]
        require(rows, f"empty {scope}")
        means[scope] = dict(zip(experts, np.mean(rows, axis=0, dtype=np.float64).tolist()))
    return means


def evaluate(records, scores, gates, labels, raw, harness, references):
    means = {arm: gate_summary(records, gates[arm], labels) for arm in (ARM, SERIES)}
    metrics = p2_eval.official_metrics_by_id(records=records, scores_by_method=scores,
        labels_by_id=labels, raw_x_by_id=raw, s4_metrics=harness)
    refs = references["metrics"]
    for sid in labels:
        require(abs(metrics["B0"][sid]["VUS-PR"] - refs["B0"][sid]["VUS-PR"]) < 1e-12,
                "Phase 1 B0 mismatch")
    joined = {**metrics, LEN: refs[LEN]}
    pairs = [(ARM, "P2"), (ARM, SERIES), (ARM, LEN), (SERIES, "P2"),
             (ARM, "B0"), (SERIES, "B0"), (LEN, "B0"), ("P2", "B0")]
    contrasts = {f"{a}_minus_{b}": contrast(joined, records, b, "VUS-PR", a) for a,b in pairs}
    primary = contrasts[f"{ARM}_minus_P2"]
    secondary = contrasts[f"{ARM}_minus_B0"]
    ap = {b: contrast(metrics, records, b, "AUC-PR") for b in ("P2", "B0", SERIES)}
    ap["series_minus_P2"] = contrast(metrics, records, "P2", "AUC-PR", SERIES)
    ap["series_minus_B0"] = contrast(metrics, records, "B0", "AUC-PR", SERIES)
    budget = p2_eval.descriptive_candidate_budget(scores_by_method=scores,
                                                  labels_by_id=labels, records=records)
    primary["decision"] = classify(primary)
    return dict(schema="s7-p4-oof-evaluation-v1", arm=ARM, cohort_n=len(records),
                primary_P4_minus_P2=primary, secondary_P4_minus_B0=secondary,
                AP=ap, per_id_metrics=joined, gate_weights=means[ARM], candidate_budget_p1=budget,
                parameters=counts(), gates_by_arm=means, vus_pr_contrasts=contrasts,
                length_choices=references["choices"][LEN], sklearn=references["sklearn"],
                database_diagnostic=dict(choices=references["choices"][DB],
                    versus_B0=contrast(refs, records, "B0", "VUS-PR", DB)),
                multiple_comparison_adjustment="none; separate single-arm comparison after Phase 1",
                incart_guard="NOT_MET_UNAVAILABLE", claim_scope="exposed DEV nested estimates")
