"""P4-A5: fair MSAD reproduction (selector, training, combination). Host-agnostic.

Re-implemented from the public MSAD source (github.com/boniolp/MSAD, commit
8141b94eb3d2b1811f81ffcf7bc8aa5dcbd6c204; source only, no pretrained weights):

  models/model/convnet.py              -> ConvNet (copied architecture, num_blocks 5, k 3, pad 1)
  create_windows_dataset.py split_ts   -> windows(): non-overlapping, right-aligned; partial head zero-padded
  create_windows_dataset.py z_normalization -> znorm() (constant -> centred only; round 7 dp)
  timeseries_dataset.get_weights_subset -> class_weights() (sklearn "balanced"; absent class 1)
  utils/train_deep_model_utils.py      -> Adam(lr 1e-5, betas (.9,.98), eps 1e-9), plain
                                          CrossEntropyLoss(weight), best-val-accuracy checkpoint,
                                          EarlyStopper(patience 20, min_delta .001).early_stop_acc
                                          checked only when epoch > 3, 70,000 s wall cap
  reproducibility_guide/train_deep_models.sh -> batch 256
  utils/evaluator.predict              -> per-window argmax, majority vote over windows

P4-A5 overrides (spec wins over source): l = 128, per-WINDOW z-normalisation (MSAD
normalises the whole series before splitting), at most 100 epochs, group-equal sampling,
validation split by source group, 3 seeds with probabilities averaged before combining,
channel-wise windows with probabilities averaged over channels.
"""
from __future__ import annotations

from collections import Counter
import math
import time

import numpy as np
import torch
from torch import nn

ELL = 128
BATCH = 256
MAX_EPOCHS = 100
LR = 1e-5
BETAS = (0.9, 0.98)
EPS = 1e-9
PATIENCE = 20
MIN_DELTA = 0.001
WALL_CAP_S = 70_000
VAL_FRACTION = 0.3          # MSAD create_splits(split_per=0.7): train = ceil(.7 n)
SPLIT_SEED = 20261208
SEEDS = (20261208, 20261209, 20261210)
CANDIDATES = ("B0", "R1a", "R1b-x30", "R1b-k3", "R2", "B0__T7_k3")
CANDIDATES_PT = (*CANDIDATES, "PT")
PHASE1_NAME = {"B0__T7_k3": "T7"}   # Phase 1 CSV component names


def require(ok, message):
    if not ok:
        raise ValueError(message)


# ----------------------------------------------------------------- model (MSAD convnet.py)
class ConvNet(nn.Module):
    def __init__(self, original_length=ELL, num_blocks=5, kernel_size=3, padding=1,
                 original_dim=1, num_classes=6):
        super().__init__()
        self.num_class = num_classes
        dims = [original_dim] + list(2 ** np.arange(6, 6 + num_blocks))
        dims = [int(x) if x <= 256 else 256 for x in dims]
        layers = []
        for i in range(num_blocks):
            layers += [nn.Conv1d(dims[i], dims[i + 1], kernel_size=kernel_size, padding=padding),
                       nn.BatchNorm1d(dims[i + 1]), nn.ReLU()]
        layers += [nn.Conv1d(dims[-1], dims[-1], kernel_size=kernel_size, padding=padding), nn.ReLU()]
        self.layers = nn.Sequential(*layers)
        self.GAP = nn.AvgPool1d(original_length)
        self.fc1 = nn.Sequential(nn.Linear(dims[-1], num_classes))

    def forward(self, x):
        out = self.GAP(self.layers(x))
        return self.fc1(out.reshape(out.size(0), -1))


# ----------------------------------------------------------------- windows
def znorm(w, decimals=7):
    """MSAD z_normalization applied to one window (rows of a 2-D array)."""
    w = np.asarray(w, dtype=np.float64)
    mu = w.mean(axis=-1, keepdims=True)
    sd = w.std(axis=-1, keepdims=True)
    const = (w == w[..., :1]).all(axis=-1, keepdims=True)
    out = np.where(const, w - mu, (w - mu) / np.where(const, 1.0, sd))
    return np.around(out, decimals=decimals)


def window_starts(T, ell=ELL):
    return np.r_[0, np.arange(T % ell or ell, T, ell)].astype(int)


def point_window_index(T, ell=ELL):
    return np.searchsorted(window_starts(T, ell), np.arange(T), side="right") - 1


def windows(x, ell=ELL):
    """x: (T,) or (T, C) -> float32 (C, n_windows, l), per-window z-normalised.

    T < l never occurs in the cohort (min T = 1000); it would be one zero-padded window."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    require(x.ndim == 2 and x.shape[0] > 0 and np.isfinite(x).all(), "bad raw series")
    T, C = x.shape
    out = []
    for c in range(C):
        col = x[:, c]
        mod = T % ell
        w = znorm(col[mod:].reshape(-1, ell))
        if mod:
            head = np.pad(znorm(col[:mod]), (ell - mod, 0))
            w = np.vstack((head, w))
        out.append(w)
    return np.stack(out).astype(np.float32)


# ----------------------------------------------------------------- labels & splits
def argmax_first(values):
    """argmax with ties -> earliest index (fixed candidate order)."""
    v = np.asarray(values, dtype=np.float64)
    require(v.ndim >= 1 and np.isfinite(v).all(), "nonfinite selection input")
    return np.argmax(v, axis=-1)


def series_labels(vus, ids, candidates):
    """vus: {sid: {candidate: VUS-PR}} -> {sid: class index}; tie -> first in order."""
    return {s: int(argmax_first([vus[s][c] for c in candidates])) for s in ids}


def validation_split(train_rows, fold, ratio=VAL_FRACTION, seed=SPLIT_SEED):
    """MSAD create_splits per domain (here: family), on source GROUPS: ceil(.7 n) train."""
    fam_groups = {}
    for r in sorted(train_rows, key=lambda r: r["id"]):
        g = r["group_id"]
        fam_groups.setdefault(r["family"], [])
        if g not in fam_groups[r["family"]]:
            fam_groups[r["family"]].append(g)
    owner = {}
    for fam, gs in fam_groups.items():
        for g in gs:
            owner.setdefault(g, fam)       # a group split by family goes with its first family
    rng = np.random.default_rng([seed, int(fold)])
    val_groups = set()
    for fam in sorted(fam_groups):
        gs = sorted(g for g in fam_groups[fam] if owner[g] == fam)
        n_tr = math.ceil(len(gs) * (1 - ratio))
        perm = rng.permutation(len(gs))
        val_groups.update(gs[i] for i in perm[n_tr:])
    fit = [r["id"] for r in train_rows if r["group_id"] not in val_groups]
    val = [r["id"] for r in train_rows if r["group_id"] in val_groups]
    require(fit and val, "empty fit or validation split")
    return sorted(fit), sorted(val), sorted(val_groups)


# ----------------------------------------------------------------- sampler & weights
class GroupSampler:
    """Group-equal sampling: group uniform -> series uniform in group -> window uniform."""

    def __init__(self, ids, groups, n_windows):
        self.ids = list(ids)
        gid = sorted({groups[s] for s in self.ids})
        members = {g: [s for s in self.ids if groups[s] == g] for g in gid}
        self.order = [s for g in gid for s in members[g]]
        self.g_off = np.cumsum([0] + [len(members[g]) for g in gid])[:-1]
        self.g_len = np.array([len(members[g]) for g in gid])
        counts = np.array([n_windows[s] for s in self.order])
        self.s_off = np.cumsum(np.r_[0, counts])[:-1]
        self.s_len = counts
        self.total = int(counts.sum())
        # expected share of each series under the sampler
        self.series_prob = np.repeat(1.0 / len(gid) / self.g_len, self.g_len)

    def draw(self, rng, n):
        g = rng.integers(0, len(self.g_len), size=n)
        s = self.g_off[g] + np.floor(rng.random(n) * self.g_len[g]).astype(np.int64)
        w = self.s_off[s] + np.floor(rng.random(n) * self.s_len[s]).astype(np.int64)
        return w


def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes)
    present = counts > 0
    weights = np.ones(n_classes)
    weights[present] = len(y) / (present.sum() * counts[present])
    return weights


class EarlyStopper:
    """Verbatim semantics of MSAD EarlyStopper.early_stop_acc."""

    def __init__(self, patience=PATIENCE, min_delta=MIN_DELTA):
        self.patience, self.min_delta = patience, min_delta
        self.counter, self.max_val_acc = 0, 0

    def early_stop_acc(self, val_acc):
        if val_acc > self.max_val_acc:
            self.max_val_acc = val_acc
            self.counter = 0
        elif val_acc < (self.max_val_acc + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


# ----------------------------------------------------------------- training
def _set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _move_optimizer(opt, device):
    for state in opt.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)


@torch.no_grad()
def window_probs(model, arr, device, batch=128):
    """arr (C, n, l) -> softmax probabilities (C, n, K) float64."""
    model.eval()
    C, n, ell = arr.shape
    flat = torch.from_numpy(arr.reshape(C * n, 1, ell))
    out = []
    for i in range(0, len(flat), batch):
        out.append(torch.softmax(model(flat[i:i + batch].to(device)).float(), -1).cpu())
    return torch.cat(out).double().numpy().reshape(C, n, -1)


def series_probs(model, arr, device):
    """Channel-average of per-window class probabilities -> (n_windows, K)."""
    return window_probs(model, arr, device).mean(axis=0)


def fit_selector(*, train_rows, fold, labels, wins, n_classes, seed, device_policy,
                 max_epochs=MAX_EPOCHS, log=print, guard=lambda: None):
    """Train one MSAD ConvNet on the training folds only.

    labels: {sid: class} for TRAINING series only (outer labels must not be passed)."""
    train_ids = [r["id"] for r in train_rows]
    require(set(labels) == set(train_ids), "labels must cover exactly the training series")
    fit_ids, val_ids, val_groups = validation_split(train_rows, fold)
    groups = {r["id"]: r["group_id"] for r in train_rows}
    _set_seed(seed)
    rng = np.random.default_rng(seed)

    # flatten training windows (each channel window is one sample with the series label)
    n_win = {s: wins[s].shape[0] * wins[s].shape[1] for s in fit_ids}
    sampler = GroupSampler(fit_ids, groups, n_win)
    X = np.concatenate([wins[s].reshape(-1, wins[s].shape[-1]) for s in sampler.order])
    Y = np.concatenate([np.full(n_win[s], labels[s], dtype=np.int64) for s in sampler.order])
    Xv = np.concatenate([wins[s].reshape(-1, wins[s].shape[-1]) for s in val_ids])
    Yv = np.concatenate([np.full(wins[s].shape[0] * wins[s].shape[1], labels[s], dtype=np.int64)
                         for s in val_ids])
    cw = class_weights(Y, n_classes)
    Xt, Yt = torch.from_numpy(X[:, None, :]), torch.from_numpy(Y)
    Xvt, Yvt = torch.from_numpy(Xv[:, None, :]), torch.from_numpy(Yv)

    model = ConvNet(original_length=wins[fit_ids[0]].shape[-1], num_classes=n_classes)
    device = torch.device("cpu")
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS, eps=EPS)
    stopper = EarlyStopper()
    best_acc, best_state, best_epoch = -1, None, -1
    history = []
    tic = time.perf_counter()
    epoch_size = sampler.total     # one "pass" worth of windows, as in MSAD's loader
    for epoch in range(max_epochs):
        guard()
        want = device_policy()
        if want != device:
            model.to(want)
            _move_optimizer(opt, want)
            device = want
        crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))
        idx = sampler.draw(rng, epoch_size)
        model.train(True)
        losses, accs = [], []
        for i in range(0, epoch_size, BATCH):
            b = idx[i:i + BATCH]
            xb, yb = Xt[b].to(device), Yt[b].to(device)
            opt.zero_grad()
            out = model(xb)
            loss = crit(out.float(), yb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss epoch {epoch}")
            loss.backward()
            opt.step()
            losses.append(loss.item())
            accs.append((out.argmax(1) == yb).float().mean().item())
        model.train(False)
        validation = []
        with torch.no_grad():
            for batch in torch.randperm(len(Xvt)).split(BATCH):
                pred = model(Xvt[batch].to(device)).topk(4, dim=1).indices[:, 0]
                validation.append((pred.cpu() == Yvt[batch]).float().mean().item())
        val_acc = float(np.mean(validation))
        history.append(dict(epoch=epoch, device=str(device), loss=float(np.mean(losses)),
                            acc=float(np.mean(accs)), val_acc=float(val_acc),
                            seconds=round(time.perf_counter() - tic, 1)))
        log(f"fold {fold} seed {seed} epoch {epoch} {device} loss {np.mean(losses):.4f} "
            f"acc {np.mean(accs):.3f} val_acc {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch > 3 and stopper.early_stop_acc(val_acc)) or (time.perf_counter() - tic) > WALL_CAP_S:
            break
    model = ConvNet(original_length=wins[fit_ids[0]].shape[-1], num_classes=n_classes)
    model.load_state_dict(best_state)
    info = dict(fold=fold, seed=seed, fit_ids=fit_ids, val_ids=val_ids, val_groups=val_groups,
                n_fit_windows=int(len(Y)), n_val_windows=int(len(Yv)), epoch_size=epoch_size,
                class_weights=cw.tolist(), epochs_run=len(history), best_epoch=best_epoch,
                best_val_acc=float(best_acc), history=history,
                fit_label_counts=np.bincount([labels[s] for s in fit_ids], minlength=n_classes).tolist())
    return model, best_state, info


# ----------------------------------------------------------------- combination
def point_ranks(score):
    """Within-series rank in (0,1): (average rank - .5) / T (as p4_pt.augment)."""
    from scipy.stats import rankdata
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    require(np.isfinite(s).all(), "nonfinite candidate score")
    return (rankdata(s, method="average") - 0.5) / len(s)


def combine(probs, ranks, T, ell=ELL):
    """probs (n_windows, K) seed/channel-averaged; ranks (K, T).

    Returns MSAD-Vote (k=1), MSAD-Avg3 (top-3 mean prob, equal rank mean), MSAD-local."""
    probs = np.asarray(probs, dtype=np.float64)
    ranks = np.asarray(ranks, dtype=np.float64)
    K = ranks.shape[0]
    require(probs.ndim == 2 and probs.shape[1] == K and ranks.shape == (K, T)
            and len(window_starts(T, ell)) == len(probs) and np.isfinite(probs).all(),
            "misaligned combination inputs")
    per_window = argmax_first(probs)                       # ties -> fixed order
    votes = np.bincount(per_window, minlength=K)
    vote = int(Counter(per_window).most_common(1)[0][0])
    mean = probs.mean(axis=0)
    top3 = np.argsort(-mean, kind="stable")[:3]            # prob ties -> fixed order
    local = (probs[point_window_index(T, ell)] * ranks.T).sum(axis=1)
    return {
        "Vote": ranks[vote].copy(),
        "Avg3": ranks[top3].mean(axis=0),
        "local": local,
    }, dict(vote=vote, votes=votes.tolist(), top3=top3.tolist(), mean_prob=mean.tolist())


def oe(ranks):
    return np.asarray(ranks, dtype=np.float64).mean(axis=0)
