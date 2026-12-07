#!/usr/bin/env python3
"""Run the preregistered frozen-CLIP patch-text pilot and E21A toy replay.

Run only on kuo with the Stage 4 remote venv and S4_WINCLIP work directory.
Projected patch tokens are freshly encoded; no layer-12 token cache is reused.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = Path(os.environ.get("S4LAB_CODE", Path.home() / "core2612/S4_MAIN/lab_remote/code"))
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(os.environ["S4LAB_SP"]) / "assets/remote/s2c"))
sys.path.insert(0, str(Path(os.environ["S4LAB_SP"]) / "assets/remote/i96_code_v5"))
sys.path.insert(0, str(Path(os.environ["S4LAB_SP"]) / "assets/remote/i96_code_v5/vendor_i94"))
sys.path.insert(0, str(Path(os.environ["S4LAB_SP"]) / "assets/remote/s2h"))
sys.path.insert(0, str(Path(os.environ["S4LAB_SP"]) / "assets/remote/vlm4ts_src"))

import lab  # noqa: E402
from e20_equal_count import R, dist_stats  # noqa: E402

SAMPLE = HERE / "pilot_sample.csv"
OUT = HERE / "pilot"
POINTS = OUT / "point_scores"
AGENT_LEDGER = HERE / "ledger_remote.jsonl"
CENTRAL_LEDGER = Path(os.environ.get("S4LAB_LEDGER", str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl")))
MAX_FORWARD = 25_000
BOOTSTRAP_SEED = 202712070432
BOOTSTRAP_N = 10_000

TEMPLATES = (
    "A line chart of a univariate time series showing {state}.",
    "A time-series plot with {state}.",
    "A plotted signal that has {state}.",
)
NORMAL_STATES = (
    "a smooth periodic waveform",
    "a regular repeating cycle",
    "a stable continuous plateau",
    "a gradual smooth trend",
    "a consistent low-noise signal",
    "an oscillation with consistent shape and amplitude",
)
ANOMALOUS_STATES = (
    "a sudden sharp spike",
    "an abrupt level shift",
    "a broken or discontinuous plateau",
    "a burst of irregular noise",
    "a distorted cycle",
    "an isolated sharp dip",
)
PROMPTS = {
    "normal": tuple(t.format(state=s) for s in NORMAL_STATES for t in TEMPLATES),
    "anomalous": tuple(t.format(state=s) for s in ANOMALOUS_STATES for t in TEMPLATES),
}

TOY_SOURCES = (
    ("253_SVDB_id_17_Medical_tr_17803_1st_17903", 17803, 202712070201),
    ("237_SVDB_id_1_Medical_tr_11587_1st_11687", 11587, 202712070202),
    ("172_MITDB_id_3_Medical_tr_27274_1st_27374", 27274, 202712070203),
)

TOTAL_FORWARD = 0
START_WALL = time.perf_counter()


def _sha_bytes(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _ledger_record(*, purpose: str, n_forward: int, seconds: float, images: np.ndarray, status: str = "ok"):
    rec = {
        "agent": "S4_WINCLIP",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": purpose,
        "n_forward": int(n_forward),
        "gpu_seconds": round(float(seconds), 4),
        "device": lab.DEVICE,
        "code_sha256": _sha_file(Path(__file__)),
        "inputs_sha256": _sha_bytes(images),
        "status": status,
    }
    for path in (AGENT_LEDGER, CENTRAL_LEDGER):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")


def _already_used_forwards():
    """Count this agent's forwards across either/both mirrored ledgers without double-counting."""
    seen = set()
    total = 0
    for path in (CENTRAL_LEDGER, AGENT_LEDGER):
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("agent") != "S4_WINCLIP":
                    continue
                key = (
                    row.get("utc"),
                    row.get("purpose"),
                    row.get("inputs_sha256"),
                    row.get("code_sha256"),
                    row.get("status"),
                    int(row.get("n_forward", 0)),
                )
                if key not in seen:
                    seen.add(key)
                    total += key[-1]
    return total


def _sync(torch):
    if lab.DEVICE == "cuda":
        torch.cuda.synchronize()


def encode_patch_scores(encoder, prototypes, logit_scale, images, purpose):
    """One vision forward/image; return pre-projection tokens and projected patch probabilities."""
    global TOTAL_FORWARD
    torch = encoder.torch
    F = torch.nn.functional
    raw_parts, prob_parts = [], []
    bs = int(os.environ.get("S4_WINCLIP_BS", "16"))
    encoder.bs = bs
    for lo in range(0, len(images), bs):
        batch = np.ascontiguousarray(images[lo : lo + bs])
        if TOTAL_FORWARD + len(batch) > MAX_FORWARD:
            raise RuntimeError(f"25,000 image-forward quota would be exceeded at {purpose}")
        _sync(torch)
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                raw_grid = encoder.tokens(batch, layers=(12,))[12]  # [B,15,15,896], ln_post, before proj
                visual = encoder.visual
                if visual.proj is None:
                    raise RuntimeError("expected CLIP visual projection matrix")
                proj_grid = raw_grid @ visual.proj
                p = F.normalize(proj_grid.reshape(len(batch), 225, -1).float(), dim=-1)
                logits = torch.matmul(p, prototypes.T) * logit_scale
                probs = torch.softmax(logits, dim=-1)[..., 1]
        except Exception:
            _sync(torch)
            sec = time.perf_counter() - t0
            _ledger_record(purpose=purpose, n_forward=len(batch), seconds=sec, images=batch, status="failed")
            TOTAL_FORWARD += len(batch)
            raise
        _sync(torch)
        sec = time.perf_counter() - t0
        _ledger_record(purpose=purpose, n_forward=len(batch), seconds=sec, images=batch)
        TOTAL_FORWARD += len(batch)
        raw_parts.append(raw_grid.reshape(len(batch), 225, -1).float().cpu().numpy())
        prob_parts.append(probs.float().cpu().numpy())
        del raw_grid, proj_grid, p, logits, probs
    return np.concatenate(raw_parts, axis=0), np.concatenate(prob_parts, axis=0)


def make_text_prototypes(encoder):
    import open_clip
    torch = encoder.torch
    F = torch.nn.functional
    model = encoder.model
    tokenizer = open_clip.get_tokenizer("ViT-B-16-plus-240")
    class_vectors = []
    with torch.inference_mode():
        for label in ("normal", "anomalous"):
            toks = tokenizer(list(PROMPTS[label])).to(encoder.device)
            try:
                emb = model.encode_text(toks, normalize=False)
            except TypeError:
                emb = model.encode_text(toks)
            emb = F.normalize(emb.float(), dim=-1)
            class_vectors.append(F.normalize(emb.mean(dim=0), dim=0))
    prototypes = torch.stack(class_vectors)
    logit_scale = float(model.logit_scale.detach().float().exp().cpu().item())
    return prototypes, logit_scale


def _metric_worker(args):
    score, y = args
    return lab.metrics(np.asarray(score, float), np.asarray(y, int))


def _scores_for_sequence(encoder, prototypes, logit_scale, x, purpose):
    x = np.asarray(x, dtype=float)
    z = lab.own(x)
    starts = lab.starts_of(len(z), 240, 60)
    imgs = np.stack([lab.draw(z[int(a) : int(a) + 240]) for a in starts]).astype(np.uint8)
    raw, p_anom = encode_patch_scores(encoder, prototypes, logit_scale, imgs, purpose)
    nview = len(starts)
    ref = np.arange(nview) if nview <= R else np.unique(np.linspace(0, nview - 1, R).round().astype(int))
    allowed = np.abs(np.asarray(starts)[:, None] - np.asarray(starts)[ref][None, :]) >= 240
    grids = dist_stats(raw, raw[ref], allowed)
    wc_point = lab.readout(p_anom, starts, len(x), 240)
    raw_x30 = lab.readout(grids["x30"], starts, len(x), 240)
    raw_k3 = lab.readout(grids["k3"], starts, len(x), 240)
    return wc_point, raw_x30, raw_k3, imgs, starts


def rank_percentile(score):
    from scipy.stats import rankdata
    score = np.asarray(score, float)
    if len(score) <= 1:
        return np.zeros_like(score)
    return (rankdata(score, method="average") - 1.0) / (len(score) - 1.0)


def _bootstrap_ci(df, left, right, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    delta = (df[left] - df[right]).to_numpy(float)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(delta), size=(n, len(delta)))
    boot = delta[ix].mean(axis=1)
    return {
        "n_groups": int(len(delta)),
        "mean_delta": float(delta.mean()),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "bootstrap_n": int(n),
        "bootstrap_seed": int(seed),
    }


def summarize_pilot(rows):
    df = pd.DataFrame(rows)
    primary = _bootstrap_ci(df, "FUSED_VUS_PR", "RAW_x30_VUS_PR")
    secondary = _bootstrap_ci(df, "WINCLIP_VUS_PR", "RAW_k3_VUS_PR")
    strata = {}
    for name, part in df.groupby("stratum", sort=True):
        strata[name] = {
            "n_series": int(len(part)),
            "primary": _bootstrap_ci(part, "FUSED_VUS_PR", "RAW_x30_VUS_PR"),
            "secondary": _bootstrap_ci(part, "WINCLIP_VUS_PR", "RAW_k3_VUS_PR"),
            "means": {
                key: float(part[key].mean())
                for key in ("WINCLIP_VUS_PR", "RAW_x30_VUS_PR", "RAW_k3_VUS_PR", "FUSED_VUS_PR")
            },
        }
    go = primary["mean_delta"] >= 0.01 and primary["ci95_low"] > 0
    parity = df["RAW_x30_recompute_delta_VUS_PR"].dropna().to_numpy(float)
    summary = {
        "primary": primary,
        "secondary": secondary,
        "raw_x30_parity_vs_e20": {
            "reference_file": "e20_s0.csv (plus other e20_s*.csv only for missing rows)",
            "n_matched": int(len(parity)),
            "mean_abs_vus_pr_delta": float(np.abs(parity).mean()) if len(parity) else None,
            "max_abs_vus_pr_delta": float(np.abs(parity).max()) if len(parity) else None,
        },
        "strata": strata,
        "go_threshold": {"min_delta_vus_pr": 0.01, "ci95_low_gt": 0.0},
        "go": bool(go),
    }
    (OUT / "pilot_bootstrap.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def run_pilot(encoder, prototypes, logit_scale):
    OUT.mkdir(parents=True, exist_ok=True)
    POINTS.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(SAMPLE)
    assert len(sample) == 40 and sample.group.nunique() == 40
    assert sample.groupby("stratum").size().to_dict() == {"MULTI": 27, "NONUCR": 3, "UCR": 10}
    frame = pd.read_csv(CODE / "e20_list.csv")
    q = {"MULTI": 27, "UCR": 10, "NONUCR": 3}
    selected = pd.concat([
        frame[frame.stratum == stratum].drop_duplicates("group").sample(n=count, random_state=20271207 + i)
        for i, (stratum, count) in enumerate(q.items())
    ])
    if selected.name.tolist() != sample.name.tolist():
        raise RuntimeError("pilot_sample.csv does not match the preregistered deterministic sample")
    full = frame.set_index("name")
    reference = {}
    for path in sorted(CODE.glob("e20_s*.csv"), key=lambda p: (p.name != "e20_s0.csv", p.name)):
        ref = pd.read_csv(path)
        metric = "RAW_x30|VUS_PR"
        if metric not in ref:
            continue
        for _, row in ref.iterrows():
            reference.setdefault(str(row["series"]), float(row[metric]))
    for r in sample.itertuples(index=False):
        source = full.loc[r.name]
        assert str(source["group"]) == str(r.group)
        assert str(source["stratum"]) == str(r.stratum)
        assert bool(source["crop"]) == bool(r.crop)
    rows = []
    metric_pool = ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("spawn"))
    try:
        for r in sample.itertuples(index=False):
            x, y, _ = lab.load_tsbad(r.name)
            if bool(r.crop):
                x, y = x[:40000], y[:40000]
            if not np.asarray(y).any():
                raise RuntimeError(f"pilot series has no positive labels: {r.name}")
            wc, raw_x30, raw_k3, imgs, starts = _scores_for_sequence(
                encoder, prototypes, logit_scale, x, f"pilot:{r.name}"
            )
            fused = (rank_percentile(wc) + rank_percentile(raw_x30)) / 2.0
            np.savez_compressed(
                POINTS / f"{r.name}.npz",
                winclip=wc.astype(np.float32),
                raw_x30=raw_x30.astype(np.float32),
                raw_k3=raw_k3.astype(np.float32),
                fused=fused.astype(np.float32),
            )
            score_order = ("WINCLIP", "RAW_x30", "RAW_k3", "FUSED")
            values = (wc, raw_x30, raw_k3, fused)
            mets = list(metric_pool.map(_metric_worker, [(s, y) for s in values]))
            row = {
                "series": r.name,
                "group": r.group,
                "stratum": r.stratum,
                "crop": bool(r.crop),
                "T": int(len(x)),
                "n_views": int(len(starts)),
                "n_forward_this_series": int(len(imgs)),
            }
            for key, met in zip(score_order, mets):
                row[f"{key}_VUS_PR"] = float(met["VUS_PR"])
                row[f"{key}_AUC_PR"] = float(met["AUC_PR"])
            row["reference_RAW_x30_VUS_PR"] = reference.get(r.name, np.nan)
            row["RAW_x30_recompute_delta_VUS_PR"] = (
                row["RAW_x30_VUS_PR"] - reference[r.name] if r.name in reference else np.nan
            )
            rows.append(row)
            pd.DataFrame(rows).to_csv(OUT / "pilot_per_series.csv", index=False)
            print(json.dumps({"series": r.name, "stratum": r.stratum,
                              "fused": round(row["FUSED_VUS_PR"], 4),
                              "raw_x30": round(row["RAW_x30_VUS_PR"], 4),
                              "winclip": round(row["WINCLIP_VUS_PR"], 4)}, sort_keys=True), flush=True)
    finally:
        metric_pool.shutdown(wait=True)
    return rows


def run_toys(encoder, prototypes, logit_scale):
    rows = []
    metric_pool = ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("spawn"))
    try:
        for name, cut, seed in TOY_SOURCES:
            x, y, _tr = lab.load_tsbad(name)
            x = x[:cut]
            y = y[:cut]
            if len(x) < 10000:
                raise RuntimeError(f"toy source shorter than 10,000: {name}")
            if np.asarray(y).any():
                raise RuntimeError(f"toy source training prefix unexpectedly contains anomalies: {name}")
            base = x[:10000].astype(float).copy()
            scale = float(np.std(base))
            rng = np.random.default_rng(seed)
            pat = np.convolve(rng.normal(size=60), np.ones(7) / 7, mode="same")
            pat -= pat.mean()
            pat *= (3.0 * scale) / (np.std(pat) + 1e-12)
            variants = (("none", ()), ("single", (5700,)),
                        ("repeat5", (3300, 4500, 5700, 6900, 8100)))
            for variant, injected_starts in variants:
                xx, yy = base.copy(), np.zeros(len(base), dtype=int)
                for s in injected_starts:
                    xx[s : s + 60] += pat
                    yy[s : s + 60] = 1
                wc, raw_x30, raw_k3, imgs, starts = _scores_for_sequence(
                    encoder, prototypes, logit_scale, xx, f"toy:{name}:{variant}"
                )
                np.savez_compressed(
                    POINTS / f"toy_{name}_{variant}.npz",
                    winclip=wc.astype(np.float32),
                    raw_x30=raw_x30.astype(np.float32),
                    raw_k3=raw_k3.astype(np.float32),
                )
                row = {
                    "source": name,
                    "source_cut": int(cut),
                    "pattern_seed": int(seed),
                    "variant": variant,
                    "n_views": int(len(starts)),
                    "n_forward": int(len(imgs)),
                    "n_anomaly_points": int(yy.sum()),
                    "winclip_anomaly_mean": float(wc[yy > 0].mean()) if yy.any() else np.nan,
                    "winclip_background_mean": float(wc[yy == 0].mean()),
                    "raw_x30_anomaly_mean": float(raw_x30[yy > 0].mean()) if yy.any() else np.nan,
                    "raw_x30_background_mean": float(raw_x30[yy == 0].mean()),
                }
                if yy.any():
                    m_wc, m_raw = metric_pool.map(_metric_worker, [(wc, yy), (raw_x30, yy)])
                    row["WINCLIP_VUS_PR"] = float(m_wc["VUS_PR"])
                    row["RAW_x30_VUS_PR"] = float(m_raw["VUS_PR"])
                    row["WINCLIP_AUC_PR"] = float(m_wc["AUC_PR"])
                    row["RAW_x30_AUC_PR"] = float(m_raw["AUC_PR"])
                else:
                    for key in ("WINCLIP_VUS_PR", "RAW_x30_VUS_PR", "WINCLIP_AUC_PR", "RAW_x30_AUC_PR"):
                        row[key] = np.nan
                rows.append(row)
                pd.DataFrame(rows).to_csv(OUT / "toy_summary.csv", index=False)
                print(json.dumps({"toy": name, "variant": variant,
                                  "winclip_event_mean": None if not yy.any() else round(row["winclip_anomaly_mean"], 6),
                                  "raw_x30_event_mean": None if not yy.any() else round(row["raw_x30_anomaly_mean"], 6),
                                  "winclip_vus": row["WINCLIP_VUS_PR"],
                                  "raw_x30_vus": row["RAW_x30_VUS_PR"]}, sort_keys=True), flush=True)
    finally:
        metric_pool.shutdown(wait=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    import open_clip
    global TOTAL_FORWARD
    TOTAL_FORWARD = _already_used_forwards()
    if TOTAL_FORWARD >= MAX_FORWARD:
        raise RuntimeError(f"this agent has already used {TOTAL_FORWARD} of {MAX_FORWARD} image forwards")
    torch.set_num_threads(min(3, int(os.environ.get("OMP_NUM_THREADS", "3"))))
    try:
        torch.set_num_interop_threads(min(3, int(os.environ.get("OMP_NUM_THREADS", "3"))))
    except RuntimeError:
        pass
    encoder = lab.enc()
    encoder.bs = int(os.environ.get("S4_WINCLIP_BS", "16"))
    text_t0 = time.perf_counter()
    prototypes, logit_scale = make_text_prototypes(encoder)
    text_seconds = time.perf_counter() - text_t0
    version = {
        "agent": "S4_WINCLIP",
        "model": "ViT-B-16-plus-240",
        "pretrained": "laion400m_e31",
        "weights_path": str(lab.WEIGHTS),
        "weights_sha256": _sha_file(lab.WEIGHTS),
        "torch": str(torch.__version__),
        "open_clip": str(open_clip.__version__),
        "device": lab.DEVICE,
        "projection_dim": int(prototypes.shape[-1]),
        "logit_scale_exp": float(logit_scale),
        "prompt_text_encode_seconds": round(float(text_seconds), 4),
        "prompt_version": "P1",
        "prompts": PROMPTS,
        "sample_sha256": _sha_file(SAMPLE),
        "prereg_sha256": _sha_file(HERE / "PREREG.md"),
        "e20_list_sha256": _sha_file(CODE / "e20_list.csv"),
        "script_sha256": _sha_file(Path(__file__)),
        "prior_image_forwards": int(TOTAL_FORWARD),
        "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (OUT / "run_metadata_start.json").write_text(json.dumps(version, indent=2, sort_keys=True) + "\n")
    pilot_rows = run_pilot(encoder, prototypes, logit_scale)
    summary = summarize_pilot(pilot_rows)
    print("PILOT_SUMMARY", json.dumps(summary, sort_keys=True), flush=True)
    toy_rows = run_toys(encoder, prototypes, logit_scale)
    toy_df = pd.DataFrame(toy_rows)
    mechanism = {}
    for source, part in toy_df.groupby("source", sort=True):
        p = part.set_index("variant")
        ratio = float(p.loc["repeat5", "winclip_anomaly_mean"] / (p.loc["single", "winclip_anomaly_mean"] + 1e-12))
        mechanism[source] = {
            "repeat5_to_single_winclip_event_mean_ratio": ratio,
            "repeat5_event_above_background": bool(
                p.loc["repeat5", "winclip_anomaly_mean"] > p.loc["repeat5", "winclip_background_mean"]
            ),
        }
    ratios = [v["repeat5_to_single_winclip_event_mean_ratio"] for v in mechanism.values()]
    mechanism_summary = {
        "per_source": mechanism,
        "n_sources_at_least_0.8_ratio": int(sum(r >= 0.8 for r in ratios)),
        "n_sources": int(len(ratios)),
        "mechanism_expectation_met": bool(
            sum(r >= 0.8 for r in ratios) >= 2
            and all(v["repeat5_event_above_background"] for v in mechanism.values())
        ),
    }
    (OUT / "toy_mechanism.json").write_text(json.dumps(mechanism_summary, indent=2, sort_keys=True) + "\n")
    end = {
        "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "image_forward_total": int(TOTAL_FORWARD),
        "vision_seconds": round(float(encoder.t_encode), 4),
        "wall_seconds": round(time.perf_counter() - START_WALL, 4),
        "toy_mechanism": mechanism_summary,
        "output_sha256": {},
    }
    for p in sorted(OUT.glob("*")):
        if p.is_file() and p.name != "run_metadata_end.json":
            end["output_sha256"][p.name] = _sha_file(p)
    (OUT / "run_metadata_end.json").write_text(json.dumps(end, indent=2, sort_keys=True) + "\n")
    print("RUN_END", json.dumps(end, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
