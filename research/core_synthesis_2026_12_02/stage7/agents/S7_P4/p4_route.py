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
import s7_p1 as s7

ARM = "P4-ROUTE"
FIXED = ("B0", "R1a", "R1b-x30", "R1b-k3", "R2", "B0__T7_k3")
EXPERTS = (*FIXED, "APP")
SEED = 202712132101


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Route(nn.Module):
    def __init__(self):
        super().__init__()
        self.app = p2.P5_MODELS.APPPointModel()
        self.context_proj = nn.Linear(128, 32)
        self.gate = nn.Sequential(nn.Linear(128 + 50, 64), nn.GELU(), nn.Linear(64, 7))

    def encode_features(self, token):
        return torch.relu(self.app.proj(self.app.norm(token)))

    def forward(self, token, fixed, stats, hidden_mean, *, return_gate=False):
        b = len(token)
        require(token.shape == (b, 15, 896) and fixed.shape == (b, 15, 6)
                and stats.shape == (b, 18) and hidden_mean.shape == (b, 128),
                "misaligned P4 inputs")
        hidden = self.encode_features(token)
        appearance = self.app(token).reshape(b, 15, 16).mean(-1, keepdim=True)
        context = torch.cat((stats, self.context_proj(hidden_mean)), dim=-1)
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
    return {"P2": base, ARM: route, "delta": route - base}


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


def partitions(records, items, labels, receipt, recipe):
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
    targets = {s: p2.window_targets(labels[s], items[s].starts) for s in ids}
    audit = []
    for k, held in s7.make_outer_folds(records).items():
        test = set(held)
        train = sorted(set(ids) - test)
        row, = [r for r in receipt["folds"] if r["fold"] == k]
        require(test and train and row["test_ids"] == sorted(test) and row["train_ids"] == train
                and row["context_scaler"]["fit_ids"] == train, f"fold {k} split mismatch")
        ordered = [s for s in ids if s not in test]
        positive = p2._positive_weight(ordered, groups, targets, recipe.pos_weight_cap)
        fits = [r for r in receipt["training"] if r["outer_fold"] == k and r["mode"] == "P2"]
        steps = len({groups[s] for s in ordered})
        require([r["seed"] for r in fits] == list(pipe.SEEDS) and all(
            r["train_ids"] == ordered and sorted(r["test_ids"]) == sorted(test)
            and r["positive_weight"] == positive and r["steps_per_epoch"] == steps
            and r["epochs"] == recipe.epochs for r in fits), f"fold {k} P2 training mismatch")
        choice = row["phase1_selection_applied_to_train_and_test"]["selection"]
        require(choice in (dict(R=None, T=None, H=None), dict(R=None, T="T7", H=None)),
                "unexpected P2 fixed expert")
        offset = 15 if choice["T"] else 0
        common = {s: np.r_[v.sequence_stats[offset:offset+3], v.sequence_stats[:3]]
                  for s, v in items.items()}
        scaler = data.SequenceStatsScaler.fit(train, common).receipt()
        for key in ("mean", "scale", "fit_ids_sha256"):
            require(scaler[key] == row["context_scaler"][key], f"fold {k} P2 {key} mismatch")
        _, fitted = scale(train, items)
        audit.append(dict(fold=k, train_ids=train, test_ids=sorted(test), scaler=fitted,
                          p2_choice=choice, p2_shared_context_verified=True,
                          positive_weight=positive, steps_per_epoch=steps))
    require(len(audit) == 5, "missing outer fold")
    return audit


def fit_once(train, test, labels, items, ctx, seed, recipe, device, guard):
    ids = [r["id"] for r in train]
    require(set(labels) == set(ids) and not set(ids).intersection(test), "held-out leakage")
    p2._set_seed(seed, device)
    targets = {s: p2.window_targets(labels[s], items[s].starts) for s in ids}
    groups = {r["id"]: r["group_id"] for r in train}
    pos = p2._positive_weight(ids, groups, targets, recipe.pos_weight_cap)
    refs = {}
    for s in ids:
        refs.setdefault(groups[s], []).extend((s, j) for j in range(len(items[s].tokens)))
    model = Route().to(device)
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
                model(token, fixed, stats, means), target, reduction="none",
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
        scores[s], gates[s] = p2._predict_one(model, "P2", items[s], ctx[s], device)
        validate_gate(gates[s])
    return model.cpu().state_dict(), scores, gates


def validate_gate(g):
    require(g.shape == (7,) and np.isfinite(g).all() and (g >= 0).all()
            and abs(float(g.sum()) - 1) < 1e-6, "invalid seven-way gate")


def fit_split(root, name, records, held, labels, items, recipe, device, guard):
    train = [r for r in records if r["id"] not in held]
    y = {r["id"]: labels[r["id"]] for r in train}
    ctx, scaler = scale(y, items)
    predictions, gates, files = {}, {}, {}
    root.mkdir(parents=True)
    for seed in pipe.SEEDS:
        print("fit", name, seed, flush=True)
        for attempt in range(2):
            try:
                state, pred, gate = fit_once(train, held, y, items, ctx, seed, recipe, device, guard)
                break
            except FloatingPointError:
                if attempt:
                    raise
                print("numerical retry", name, seed, flush=True)
        path = root / f"route_{seed}.pt"
        torch.save(dict(state_dict=state, arm=ARM, experts=EXPERTS, seed=seed, split=name,
                        scaler=scaler, recipe=recipe.receipt(), numerical_retry_count=attempt), path)
        files[seed] = str(path)
        predictions[seed], gates[seed] = pred, gate
        if held:
            pipe._save_score(root / f"oof_{seed}.npz", pred)
    return p2.mean_seed_probabilities(predictions), p2.mean_seed_probabilities(gates), files


def contrast(metrics, records, right, metric):
    result = dict(left=ARM, right=right, metric=metric, strata={})
    for scope in ("overall", *p3_eval.STRATA):
        groups = {r["id"]: r["group_id"] for r in records
                  if scope == "overall" or r["stratum"] == scope}
        delta = {s: metrics[ARM][s][metric] - metrics[right][s][metric] for s in groups}
        summary, _ = p3_eval._group_bootstrap_summary(
            delta, {s: {"group_id": g} for s, g in groups.items()}, name=scope, seed=SEED)
        if scope == "overall":
            result["overall"] = summary
        else:
            result["strata"][scope] = summary
    return result


def classify(primary):
    # Identical harm-first thresholds, but no multiplicity gate for this single arm.
    return p3_eval.classify_p3_effect(primary["overall"], primary["strata"],
                                      holm_passed=True).replace("P3_", "P4_")


def evaluate(records, scores, gates, labels, raw, harness):
    require(set(gates) == set(labels), "incomplete gate coverage")
    for gate in gates.values():
        validate_gate(gate)
    means = {}
    for scope in ("overall", *p3_eval.STRATA):
        rows = [gates[r["id"]] for r in records if scope == "overall" or r["stratum"] == scope]
        require(rows, f"empty {scope}")
        means[scope] = dict(zip(EXPERTS, np.mean(rows, axis=0, dtype=np.float64).tolist()))
    metrics = p2_eval.official_metrics_by_id(records=records, scores_by_method=scores,
        labels_by_id=labels, raw_x_by_id=raw, s4_metrics=harness)
    primary = contrast(metrics, records, "P2", "VUS-PR")
    secondary = contrast(metrics, records, "B0", "VUS-PR")
    ap = {b: contrast(metrics, records, b, "AUC-PR") for b in ("P2", "B0")}
    budget = p2_eval.descriptive_candidate_budget(scores_by_method=scores,
                                                  labels_by_id=labels, records=records)
    primary["decision"] = classify(primary)
    return dict(schema="s7-p4-oof-evaluation-v1", arm=ARM, cohort_n=len(records),
                primary_P4_minus_P2=primary, secondary_P4_minus_B0=secondary,
                AP=ap, per_id_metrics=metrics, gate_weights=means, candidate_budget_p1=budget,
                multiple_comparison_adjustment="none; separate single-arm comparison after Phase 1",
                incart_guard="NOT_MET_UNAVAILABLE", claim_scope="exposed DEV nested estimates")
