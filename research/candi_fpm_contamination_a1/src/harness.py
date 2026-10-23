"""A1 CANDI FPM contamination harness (Stage 1/2).

Runs the OFFICIAL CANDI release (kimanki/CANDI @ 28c9679e) on CPU and, for
counterfactual arms, swaps ONLY the sample-selection policy (and, for
schedule-matched arms, the update trigger) while reusing the official
MLPAdapter update operator (calculate_loss + optimizer loop) unchanged.

Execution environment adaptations (documented in OFFICIAL_REPRODUCTION_AUDIT):
  * CPU backend (A1_DEVICE unset): torch.Tensor.cuda / nn.Module.cuda -> identity.
    GPU backend (A1_DEVICE=cuda, protocol amendment 1): official .cuda() calls run as-is.
  * `wandb` is stubbed (WANDB.ENABLE=False in all official configs; never called).
  * RESULT_DIR is redirected to our run folder so author caches are never touched.
  * DATA_LOADER.NUM_WORKERS=0 / PIN_MEMORY=False (sandbox cannot run loader workers).
No other official file or default is changed.
"""
import argparse
import hashlib
import json
import os
import shlex
import sys
import time
import types
from copy import deepcopy

import numpy as np

_SETUP_DONE = False


def setup(candi_root):
    global _SETUP_DONE
    if _SETUP_DONE:
        return
    import torch
    import torch.nn as nn
    sys.modules.setdefault("wandb", types.ModuleType("wandb"))
    if os.environ.get("A1_DEVICE", "cpu") != "cuda":
        # CPU backend: map official .cuda() calls to identity
        torch.Tensor.cuda = lambda self, *a, **k: self
        nn.Module.cuda = lambda self, *a, **k: self
    else:
        assert torch.cuda.is_available(), "A1_DEVICE=cuda but no GPU"
    os.chdir(candi_root)
    sys.path.insert(0, candi_root)
    torch.set_num_threads(int(os.environ.get("A1_TORCH_THREADS", "4")))
    _SETUP_DONE = True


def script_opts(candi_root, machine, alpha):
    path = os.path.join(candi_root, "scripts", machine, f"{machine}_alpha_{alpha}.sh")
    toks = shlex.split(open(path).read().strip())
    assert toks[:2] == ["python", "main.py"], toks
    return toks[2:], path


def build_cfg(candi_root, machine, alpha, seed, result_root):
    from utils.parser import load_config
    opts, path = script_opts(candi_root, machine, alpha)
    # NUM_WORKERS=0: worker subprocesses hang in the sandbox. Loader order is unchanged
    # (shuffle=False) and the base-seed draw from the global torch RNG happens in
    # _BaseDataLoaderIter for both single- and multi-process iterators.
    opts = list(opts) + ["SEED", str(seed), "RESULT_DIR", result_root,
                         "DATA_LOADER.NUM_WORKERS", "0", "DATA_LOADER.PIN_MEMORY", "False"]
    cfg = load_config(argparse.Namespace(cfg_file=None, opts=opts))
    assert cfg.TRAIN.ENABLE is False, "checkpoint missing -> would train; abort"
    assert cfg.TEST.TTA.METHOD == "CANDI" and cfg.MODEL.NAME == "MLP"
    return cfg, opts, path


def param_hash(module):
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sana_hash(model):
    h = hashlib.sha256()
    for name in ("sana_in", "sana_out"):
        if hasattr(model, name):
            h.update(param_hash(getattr(model, name)).encode())
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Official unmodified entry (reference arm): mirrors main.py exactly.
# --------------------------------------------------------------------------------------
def run_official_unmodified(candi_root, machine, alpha, seed, outdir, permute_labels_seed=None):
    setup(candi_root)
    from models.build import build_model
    from trainer import build_trainer
    from utils.misc import set_seeds
    import predictor as P
    os.makedirs(outdir, exist_ok=True)
    cfg, opts, path = build_cfg(candi_root, machine, alpha, seed, outdir)
    with open(os.path.join(cfg.RESULT_DIR, "config.txt"), "w") as f:
        f.write(cfg.dump())
    set_seeds(cfg.SEED)
    model = build_model(cfg)
    trainer = build_trainer(cfg, model)
    model = trainer.load_best_model()
    predictor = P.Predictor(cfg, model, tta=cfg.TEST.TTA.ENABLE)
    real_construct = P.construct_adapter
    if permute_labels_seed is not None:
        # V4 label-isolation control: inside the adapter, labels only feed diagnostic
        # counters. Permuting the copy handed to the adapter must not change behaviour.
        def construct(cfg_, model_, thr_, **kw):
            lab = np.asarray(kw["test_labels"]).copy()
            kw["test_labels"] = lab[np.random.default_rng(permute_labels_seed).permutation(len(lab))]
            return real_construct(cfg_, model_, thr_, **kw)
        P.construct_adapter = construct
    t0 = time.time()
    try:
        predictor.predict()
    finally:
        P.construct_adapter = real_construct
    wall = time.time() - t0
    ad = predictor.adapter
    res = {
        "machine": machine, "alpha": alpha, "seed": seed, "opts": opts, "script": path,
        "result_dir": cfg.RESULT_DIR, "wall_s": wall, "permute_labels_seed": permute_labels_seed,
        "n_adapt_native": int(ad.n_adapt),
        "native_counters": {
            "total_samples_to_adapt_hard": int(ad.total_samples_to_adapt_hard),
            "total_anomalies_in_hard": int(ad.total_anomalies_in_hard),
            "total_samples_to_adapt_moderate": int(ad.total_samples_to_adapt_moderate),
            "total_anomalies_in_moderate": int(ad.total_anomalies_in_moderate),
        },
        "final_sana_hash": sana_hash(predictor.model),
        "threshold_tta": float(ad.thresholder.threshold),
    }
    json.dump(res, open(os.path.join(cfg.RESULT_DIR, "official_run.json"), "w"), indent=1)
    return res, cfg.RESULT_DIR


# --------------------------------------------------------------------------------------
# Instrumented adapter: official update operator, swappable selection policy.
# --------------------------------------------------------------------------------------
def make_ledger_adapter_cls():
    import torch
    from scipy.stats import chi2
    from tta.candi.adapter_candi import MLPAdapter

    class LedgerAdapter(MLPAdapter):
        """policy in {fpm, fpm_oracle_endo, replay, random_cm, score_cm}.

        Labels are NEVER visible to label-free policies (fpm, random_cm, score_cm,
        replay without drop set). Oracle labels are handed only to oracle/placebo
        arms through `oracle_labels` and are only used to decide which selected
        windows to drop.
        """

        def __init__(self, cfg, model, thresholder, policy, ref=None, oracle_labels=None,
                     drop_mode=None, rng_seed=0, **kwargs):
            kwargs = dict(kwargs)
            kwargs["test_labels"] = None  # official ctor only stores it (diagnostic counters)
            super().__init__(cfg, model, thresholder, **kwargs)
            self.policy = policy
            self.ref = ref
            self.oracle_labels = oracle_labels
            self.drop_mode = drop_mode  # None | 'oracle' | 'placebo'
            self.rng = np.random.default_rng(rng_seed)
            self.batch_idx = 0
            self.offset = 0
            self.ids_hard, self.ids_mod = [], []
            self.sel_rows = []   # (window_id, batch, queue_code, reason_code)
            self.events = []
            self.buffer_ids = []
            self.dropped = []    # (window_id, batch, queue_code, drop_code)
            self.shortfall = 0
            self.forced = policy in ("replay", "random_cm", "score_cm")
            if self.forced:
                self.sched = {"hard": set(ref["sched_hard"]), "moderate": set(ref["sched_mod"])}

        @torch.no_grad()
        def _fpm_masks(self, x, scores):
            # verbatim official math (adapter_candi.py get_samples_to_adapt); label reads removed
            representations = self.model.get_representations(x)
            latent_dim = representations.shape[1]
            B = len(scores)
            mask_hard = torch.zeros(B, dtype=torch.bool, device=scores.device)
            mask_moderate = torch.zeros(B, dtype=torch.bool, device=scores.device)
            if self.cfg.TEST.TTA.CANDI.USE_HARD:
                d = torch.sum(
                    (representations.unsqueeze(1) - self.topk_representations.unsqueeze(0))
                    @ self.representations_cov_inv *
                    (representations.unsqueeze(1) - self.topk_representations.unsqueeze(0)),
                    dim=-1)
                mask_hard_sim = (d < chi2.ppf(0.05, df=latent_dim)).any(dim=1)
                mask_hard = mask_hard_sim & (scores > self.thresholder.threshold)
            if self.cfg.TEST.TTA.CANDI.USE_MODERATE:
                mask_moderate_score = scores < self.thresholder.threshold  # official Q1-Q3 overwrite kept
                d = torch.sum(
                    (representations.unsqueeze(1) - self.moderate_representations.unsqueeze(0))
                    @ self.representations_cov_inv *
                    (representations.unsqueeze(1) - self.moderate_representations.unsqueeze(0)),
                    dim=-1)
                mask_moderate_sim = (d < chi2.ppf(0.05, df=latent_dim)).any(dim=1)
                mask_moderate = mask_moderate_score & mask_moderate_sim
            return mask_hard, mask_moderate

        def _push(self, x, local_idx, queue, reason):
            if len(local_idx) == 0:
                return
            local_idx = np.sort(np.asarray(local_idx, dtype=np.int64))
            gid = local_idx + self.offset
            t = torch.as_tensor(local_idx, device=x.device)
            if queue == "hard":
                self.samples_to_adapt_hard.append(x[t])
                self.n_samples_to_adapt_hard += len(local_idx)
                self.ids_hard.append(gid)
                q = 0
            else:
                self.samples_to_adapt_moderate.append(x[t])
                self.n_samples_to_adapt_moderate += len(local_idx)
                self.ids_mod.append(gid)
                q = 1
            for g in gid:
                self.sel_rows.append((int(g), self.batch_idx, q, reason))

        def _drop(self, local_idx, queue):
            local_idx = np.asarray(local_idx, dtype=np.int64)
            if self.drop_mode is None or len(local_idx) == 0:
                return local_idx
            q = 0 if queue == "hard" else 1
            gid = local_idx + self.offset
            anom = self.oracle_labels[gid] == 1
            if self.drop_mode == "oracle":
                drop = anom
                code = 1
            elif self.drop_mode == "placebo":
                k = int(anom.sum())  # same count the oracle drops; label-blind choice of WHICH
                drop = np.zeros(len(local_idx), dtype=bool)
                if k > 0:
                    drop[self.rng.choice(len(local_idx), size=k, replace=False)] = True
                code = 2
            else:
                raise ValueError(self.drop_mode)
            for g in gid[drop]:
                self.dropped.append((int(g), self.batch_idx, q, code))
            return local_idx[~drop]

        @torch.no_grad()
        def get_samples_to_adapt(self, x, scores):
            B = len(scores)
            thr = self.thresholder.threshold
            if self.policy in ("fpm", "fpm_oracle_endo"):
                mh, mm = self._fpm_masks(x, scores)
                hard = mh.nonzero(as_tuple=True)[0].cpu().numpy()
                mod = mm.nonzero(as_tuple=True)[0].cpu().numpy()
                if self.policy == "fpm_oracle_endo":
                    hard = self._drop(hard, "hard")
                    mod = self._drop(mod, "moderate")
                self._push(x, hard, "hard", 0)
                self._push(x, mod, "moderate", 0)
            elif self.policy == "replay":
                rh = self.ref["sel_by_batch"].get(self.batch_idx, ([], []))
                hard = np.asarray(rh[0], dtype=np.int64) - self.offset
                mod = np.asarray(rh[1], dtype=np.int64) - self.offset
                assert ((hard >= 0) & (hard < B)).all() and ((mod >= 0) & (mod < B)).all()
                hard = self._drop(hard, "hard")
                mod = self._drop(mod, "moderate")
                self._push(x, hard, "hard", 1)
                self._push(x, mod, "moderate", 1)
            elif self.policy == "random_cm":
                kh, km = self.ref["counts_by_batch"].get(self.batch_idx, (0, 0))
                pick = self.rng.choice(B, size=kh + km, replace=False) if kh + km > 0 else np.array([], dtype=np.int64)
                self._push(x, pick[:kh], "hard", 2)
                self._push(x, pick[kh:], "moderate", 2)
            elif self.policy == "score_cm":
                kh, km = self.ref["counts_by_batch"].get(self.batch_idx, (0, 0))
                s = scores.detach().cpu().numpy()
                above = np.where(s > thr)[0]
                below = np.where(s < thr)[0]
                h = above[np.argsort(s[above], kind="stable")[:kh]]
                m = below[np.argsort(s[below], kind="stable")[:km]]
                self.shortfall += (kh - len(h)) + (km - len(m))
                self._push(x, h, "hard", 3)
                self._push(x, m, "moderate", 3)
            else:
                raise ValueError(self.policy)
            self.iter += 1

        def _trigger(self, queue):
            if self.forced:
                return self.batch_idx in self.sched[queue]
            n = self.n_samples_to_adapt_hard if queue == "hard" else self.n_samples_to_adapt_moderate
            return n >= self.cfg.TEST.TTA.CANDI.MIN_SAMPLES

        def _update(self, queue):
            buf = self.samples_to_adapt_hard if queue == "hard" else self.samples_to_adapt_moderate
            ids = self.ids_hard if queue == "hard" else self.ids_mod
            ids_arr = np.concatenate(ids) if ids else np.array([], dtype=np.int64)
            ev = {"batch": self.batch_idx, "queue": queue, "n": int(len(ids_arr)),
                  "losses": [], "skipped": False}
            if len(ids_arr) == 0:
                ev["skipped"] = True  # forced schedule but empty (fully dropped) buffer
            else:
                # ---- official operator (adapter_candi.py adapt), unchanged ----
                self.n_adapt += 1
                xs = torch.concat(buf, dim=0)
                is_eval = not deepcopy(self.model.training)
                self.model.train()
                for _ in range(self.cfg.TEST.TTA.STEPS):
                    loss = self.calculate_loss(xs)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    ev["losses"].append(float(loss.detach()))
                if is_eval:
                    self.model.eval()
            self.events.append(ev)
            self.buffer_ids.append(ids_arr)
            if queue == "hard":
                self.samples_to_adapt_hard, self.n_samples_to_adapt_hard, self.ids_hard = [], 0, []
            else:
                self.samples_to_adapt_moderate, self.n_samples_to_adapt_moderate, self.ids_mod = [], 0, []

        @torch.enable_grad()
        def adapt(self, x, scores):
            self.get_samples_to_adapt(x, scores)
            if self._trigger("hard"):
                self._update("hard")
            if self._trigger("moderate"):
                self._update("moderate")
            self.offset += len(scores)
            self.batch_idx += 1

    return LedgerAdapter


def run_instrumented(candi_root, machine, alpha, seed, outdir, policy, ref=None,
                     drop_mode=None, rng_seed=0, need_labels=False):
    """Mirror Predictor.predict() call order exactly (torch RNG parity); swap adapter."""
    setup(candi_root)
    import torch
    from models.build import build_model
    from trainer import build_trainer, prepare_inputs
    from utils.misc import set_seeds
    from predictor import Predictor
    from threshold import Thresholder
    os.makedirs(outdir, exist_ok=True)
    cfg, opts, path = build_cfg(candi_root, machine, alpha, seed, outdir)
    set_seeds(cfg.SEED)
    model = build_model(cfg)
    trainer = build_trainer(cfg, model)
    model = trainer.load_best_model()
    pr = Predictor(cfg, model, tta=True)
    pr.model.eval()
    train_scores = pr._get_train_scores()
    val_scores, val_inputs = pr._get_val_scores(return_inputs=True)
    test_scores_frozen = pr._get_test_scores()
    labels_official_flow = pr._get_test_labels()  # computed by official flow; withheld from label-free policies
    Thresholder(pr.cfg, test_scores_frozen, labels_official_flow, train_scores, val_scores)  # wo_tta (reporting only)
    pr.cfg.TEST.THRESHOLD.TYPE = "ratio"
    thr = Thresholder(pr.cfg, None, None, train_scores, val_scores)
    Cls = make_ledger_adapter_cls()
    adapter = Cls(pr.cfg, pr.model, thr, policy=policy, ref=ref,
                  oracle_labels=labels_official_flow if need_labels else None,
                  drop_mode=drop_mode, rng_seed=rng_seed,
                  test_labels=None, val_scores=val_scores, val_inputs=val_inputs)
    init_hash = sana_hash(pr.model)
    scores_tta, batch_of = [], []
    t0 = time.time()
    for inputs in pr.test_loader:
        inputs, _lab = prepare_inputs(inputs)
        del _lab
        scores = pr.model.get_anomaly_scores(inputs)  # score-before-update
        scores_tta.append(scores.detach().cpu().numpy())
        batch_of.append(np.full(len(scores), adapter.batch_idx, dtype=np.int32))
        adapter.adapt(inputs, scores)
    wall = time.time() - t0
    scores_tta = np.concatenate(scores_tta)
    val_final = pr._get_val_scores()  # read-only old-normal retention probe after the stream
    sel = np.array(adapter.sel_rows, dtype=np.int64).reshape(-1, 4)
    drp = np.array(adapter.dropped, dtype=np.int64).reshape(-1, 4)
    ev = adapter.events
    np.savez_compressed(
        os.path.join(outdir, "ledger.npz"),
        scores_tta=scores_tta, scores_frozen=test_scores_frozen, batch_of=np.concatenate(batch_of),
        val_scores=val_scores, val_scores_final=val_final, train_scores=train_scores,
        sel=sel, dropped=drp,
        ev_batch=np.array([e["batch"] for e in ev], dtype=np.int64),
        ev_queue=np.array([0 if e["queue"] == "hard" else 1 for e in ev], dtype=np.int64),
        ev_n=np.array([e["n"] for e in ev], dtype=np.int64),
        ev_skipped=np.array([e["skipped"] for e in ev], dtype=bool),
        buf_ids=np.concatenate(adapter.buffer_ids) if adapter.buffer_ids else np.array([], dtype=np.int64),
        buf_ptr=np.cumsum([0] + [len(b) for b in adapter.buffer_ids]),
        pending_hard=np.concatenate(adapter.ids_hard) if adapter.ids_hard else np.array([], dtype=np.int64),
        pending_mod=np.concatenate(adapter.ids_mod) if adapter.ids_mod else np.array([], dtype=np.int64),
    )
    meta = {"machine": machine, "alpha": alpha, "seed": seed, "policy": policy, "drop_mode": drop_mode,
            "rng_seed": rng_seed, "opts": opts, "threshold": float(thr.threshold),
            "steps_per_update": int(cfg.TEST.TTA.STEPS), "n_adapt": int(adapter.n_adapt),
            "n_events": len(ev), "n_skipped": int(sum(e["skipped"] for e in ev)),
            "shortfall": int(adapter.shortfall), "init_sana_hash": init_hash,
            "final_sana_hash": sana_hash(pr.model), "wall_s": wall,
            "losses": [e["losses"] for e in ev]}
    json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"))
    return meta


def ref_from_ledger(path):
    """Label-free replay reference (selection IDs, counts, update schedule) from an fpm ledger."""
    z = np.load(path)
    sel = z["sel"]
    sel_by_batch, counts = {}, {}
    for b in np.unique(sel[:, 1]):
        r = sel[sel[:, 1] == b]
        h = r[r[:, 2] == 0, 0].tolist()
        m = r[r[:, 2] == 1, 0].tolist()
        sel_by_batch[int(b)] = (h, m)
        counts[int(b)] = (len(h), len(m))
    eb, eq = z["ev_batch"], z["ev_queue"]
    return {"sel_by_batch": sel_by_batch, "counts_by_batch": counts,
            "sched_hard": eb[eq == 0].tolist(), "sched_mod": eb[eq == 1].tolist()}
