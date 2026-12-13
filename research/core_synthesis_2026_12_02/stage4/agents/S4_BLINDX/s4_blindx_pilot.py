"""S4_BLINDX two-pilot DEV-A run. Intended to execute only on kuo."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = Path.home() / "core2612/S4_MAIN/lab_remote/code"
SP = Path.home() / "core2612/S4_MAIN/lab_remote/sp"
for path in (
    HERE,
    CODE,
    SP / "assets/remote/s2h",
    SP / "assets/remote/i96_code_v5/vendor_i94",
    SP / "assets/remote/i96_code_v5",
    SP / "assets/remote/s2c",
    SP / "assets/remote/vlm4ts_src",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
if str(HERE) in sys.path:
    sys.path.remove(str(HERE))
sys.path.insert(0, str(HERE))

import lab  # noqa: E402

SAMPLE = HERE / "SAMPLE.csv"
RESULTS = HERE / "pilot_per_series.csv"
BOOTSTRAP = HERE / "paired_bootstrap.csv"
FEATURE_DIR = HERE / "clip_global"
POINT_DIR = HERE / "point_scores"
LEDGER = Path(os.environ["S4LAB_LEDGER"])
DEVICE = os.environ.get("S4LAB_DEVICE", "cpu")
MAX_FORWARD = 15000
BOOTSTRAP_REPS = 10000
BOOTSTRAP_SEED = 20261208

NORMAL_PROMPTS = (
    "a plot of a normal time series",
    "a line graph showing typical time-series behavior",
    "a chart of a regular signal without anomalies",
    "a visualization of a usual signal pattern",
)
ABNORMAL_PROMPTS = (
    "a plot of an anomalous time series",
    "a line graph showing abnormal time-series behavior",
    "a chart of an irregular signal with anomalies",
    "a visualization of an unusual signal pattern",
)
BASELINES = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def series_key(name: str) -> str:
    return sha256_bytes(name.encode("utf-8"))[:20]


def load_baseline_metrics() -> dict[str, dict[str, float]]:
    paths = sorted(CODE.glob("e20_s*.csv"))
    if not paths:
        raise FileNotFoundError("No e20_s*.csv files found")
    dfs = [pd.read_csv(p) for p in paths]
    all_rows = pd.concat(dfs, ignore_index=True).drop_duplicates("series", keep="first")
    out = {}
    for _, row in all_rows.iterrows():
        vals = {}
        for arm in BASELINES:
            for metric in ("VUS_PR", "AUC_PR"):
                key = f"{arm}|{metric}"
                if key not in row or pd.isna(row[key]):
                    raise ValueError(f"Missing baseline {key}: {row['series']}")
                vals[key] = float(row[key])
        out[str(row["series"])] = vals
    return out


def encode_global_features(imgs: np.ndarray, encoder, tokenizer, prompt_features, forward_limit: int):
    """Use the CLIP pooled image feature; each 240x240 image is one vision forward."""
    torch = encoder.torch
    F = torch.nn.functional
    all_feats = []
    n_forward = 0
    t0 = time.perf_counter()
    for start in range(0, len(imgs), encoder.bs):
        batch = np.ascontiguousarray(imgs[start : start + encoder.bs])
        if n_forward + len(batch) > forward_limit:
            raise RuntimeError("Forward quota would be exceeded")
        image = (
            torch.from_numpy(batch)
            .to(encoder.device)
            .float()
            .div_(255.0)
            .unsqueeze(1)
            .expand(-1, 3, -1, -1)
        )
        n_forward += len(batch)
        batch_t0 = time.perf_counter()
        batch_hash = sha256_bytes(np.ascontiguousarray(batch).view(np.uint8).tobytes())
        try:
            with torch.inference_mode():
                out = encoder.model.encode_image(image, normalize=False)
                pooled = out[0] if isinstance(out, (tuple, list)) else out
                pooled = F.normalize(pooled.float(), dim=-1)
                all_feats.append(pooled.detach().cpu().numpy().astype(np.float32))
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            append_ledger(len(batch), time.perf_counter() - batch_t0, batch_hash, "ok")
        except Exception as exc:
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            append_ledger(
                len(batch),
                time.perf_counter() - batch_t0,
                batch_hash,
                "failed_after_forward",
                repr(exc),
            )
            raise
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return np.concatenate(all_feats), n_forward, elapsed


def make_text_features(encoder):
    import open_clip

    prompts = list(NORMAL_PROMPTS) + list(ABNORMAL_PROMPTS)
    tokenizer = open_clip.get_tokenizer("ViT-B-16-plus-240")
    tok = tokenizer(prompts).to(encoder.device)
    with encoder.torch.inference_mode():
        feats = encoder.model.encode_text(tok, normalize=True).float()
    normal = feats[: len(NORMAL_PROMPTS)]
    abnormal = feats[len(NORMAL_PROMPTS) :]
    return tokenizer, normal, abnormal


def clip_prompt_scores(img_feats: np.ndarray, normal, abnormal, device: str) -> np.ndarray:
    torch = lab.enc().torch
    n = torch.from_numpy(img_feats).to(device)
    n = torch.nn.functional.normalize(n, dim=-1)
    sim_normal = n @ normal.to(device).T
    sim_abnormal = n @ abnormal.to(device).T
    return (sim_abnormal.mean(dim=1) - sim_normal.mean(dim=1)).detach().cpu().numpy().astype(np.float64)


def window_constant_readout(values: np.ndarray, starts: np.ndarray, T: int, W: int = 240):
    out = np.zeros(T, dtype=np.float64)
    count = np.zeros(T, dtype=np.float64)
    for value, start in zip(values, starts):
        out[start : start + W] += float(value)
        count[start : start + W] += 1
    count[count == 0] = 1
    return out / count


def reversible_boundary_score(x: np.ndarray) -> np.ndarray:
    """Fixed two-boundary interval score, no memory/reference window comparisons."""
    x = np.asarray(x, dtype=np.float64)
    T = len(x)
    out = np.zeros(T, dtype=np.float64)
    med = float(np.median(x))
    scale = 1.4826 * float(np.median(np.abs(x - med))) + 1e-8
    csum = np.r_[0.0, np.cumsum(x)]
    csq = np.r_[0.0, np.cumsum(x * x)]

    def moments(a: int, b: int) -> tuple[float, float]:
        n = b - a
        mu = float((csum[b] - csum[a]) / n)
        var = max(float((csq[b] - csq[a]) / n) - mu * mu, 0.0)
        return mu, float(np.sqrt(var))

    def divergence(A: tuple[float, float], B: tuple[float, float]) -> float:
        mean_term = abs(A[0] - B[0]) / scale
        spread_term = abs(np.log1p(A[1] / scale) - np.log1p(B[1] / scale))
        return mean_term + spread_term

    for L in (8, 16, 32, 64):
        step = max(1, L // 4)
        for a in range(L, T - 2 * L + 1, step):
            prev = moments(a - L, a)
            center = moments(a, a + L)
            future = moments(a + L, a + 2 * L)
            score = min(divergence(center, prev), divergence(center, future))
            score /= 1.0 + divergence(prev, future)
            out[a : a + L] = np.maximum(out[a : a + L], score)
    return out


def append_ledger(n_forward: int, vision_seconds: float, input_hash: str, status: str, error: str = ""):
    record = {
        "agent": "S4_BLINDX",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "DEV-A pilot A frozen CLIP prompt global scores",
        "n_forward": int(n_forward),
        "gpu_seconds": round(float(vision_seconds), 3),
        "device": DEVICE,
        "code_sha256": sha256_bytes(Path(__file__).read_bytes())[:16],
        "inputs_sha256": input_hash[:16],
        "status": status,
    }
    if error:
        record["error"] = error[:240]
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def prior_forward_count() -> int:
    if not LEDGER.exists():
        return 0
    total = 0
    with LEDGER.open() as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("agent") == "S4_BLINDX":
                total += int(record.get("n_forward", 0))
    return total


def main():
    sample = pd.read_csv(SAMPLE)
    if len(sample) != 30 or sample["group"].nunique() != 30:
        raise ValueError("Expected 30 rows from 30 distinct groups")
    if sample["stratum"].value_counts().to_dict() != {"UCR": 10, "MULTI": 10, "NONUCR": 10}:
        raise ValueError("Unexpected stratum sample counts")
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    POINT_DIR.mkdir(parents=True, exist_ok=True)
    baseline = load_baseline_metrics()
    done = set(pd.read_csv(RESULTS)["series"].astype(str)) if RESULTS.exists() else set()
    todo = sample[~sample["name"].astype(str).isin(done)]
    if len(todo):
        encoder = lab.enc()
        tokenizer, text_normal, text_abnormal = make_text_features(encoder)
        n_forward_total = 0
        prior_total = prior_forward_count()
        if prior_total > MAX_FORWARD:
            raise RuntimeError(f"Prior S4_BLINDX forwards already exceed quota: {prior_total}")
        for _, row in todo.iterrows():
            name = str(row["name"])
            x, y, _ = lab.load_tsbad(name)
            if bool(row["crop"]):
                x, y = x[:40000], y[:40000]
            T = len(x)
            if T != int(row["T"]):
                raise ValueError(f"T mismatch for {name}: {T} vs {row['T']}")
            z = lab.own(x)
            starts = lab.starts_of(T, 240, 60)
            imgs = np.stack([lab.draw(z[a : a + 240]) for a in starts]).astype(np.uint8)

            feat_file = FEATURE_DIR / f"{series_key(name)}.npy"
            if feat_file.exists():
                image_features = np.load(feat_file)
            else:
                remaining = MAX_FORWARD - prior_total - n_forward_total
                if len(imgs) > remaining:
                    raise RuntimeError(f"Forward quota exceeded for {name}")
                image_features, n_forward, _ = encode_global_features(
                    imgs, encoder, tokenizer, (text_normal, text_abnormal), remaining
                )
                n_forward_total += n_forward
                np.save(feat_file, image_features)

            if len(image_features) != len(starts):
                raise ValueError(f"feature count mismatch for {name}")
            text_a = text_abnormal.detach().cpu()
            text_n = text_normal.detach().cpu()
            prompt = clip_prompt_scores(image_features, text_n, text_a, "cpu")
            prompt_point = window_constant_readout(prompt, starts, T)
            signal_score = reversible_boundary_score(z)

            m_prompt = lab.metrics(prompt_point, y)
            m_signal = lab.metrics(signal_score, y)
            record = {
                "series": name,
                "group": str(row["group"]),
                "stratum": str(row["stratum"]),
                "T": T,
                "n_views": len(starts),
                "CLIP_TEXT|VUS_PR": m_prompt["VUS_PR"],
                "CLIP_TEXT|AUC_PR": m_prompt["AUC_PR"],
                "REVERSIBLE|VUS_PR": m_signal["VUS_PR"],
                "REVERSIBLE|AUC_PR": m_signal["AUC_PR"],
            }
            record.update(baseline[name])
            pd.DataFrame([record]).to_csv(
                RESULTS,
                mode="a" if RESULTS.exists() else "w",
                header=not RESULTS.exists(),
                index=False,
            )
            np.savez_compressed(
                POINT_DIR / f"{series_key(name)}.npz",
                clip_text=prompt_point.astype(np.float32),
                reversible=signal_score.astype(np.float32),
            )
            print(json.dumps({"series": name, "CLIP_TEXT": round(m_prompt["VUS_PR"], 4),
                              "REVERSIBLE": round(m_signal["VUS_PR"], 4)}), flush=True)

    if not RESULTS.exists():
        raise RuntimeError("Pilot result table is incomplete")
    completed = pd.read_csv(RESULTS)
    if len(completed) != len(sample) or set(completed["series"].astype(str)) != set(sample["name"].astype(str)):
        raise RuntimeError("Pilot result table is incomplete or has unexpected rows")
    make_bootstrap_table()


def make_bootstrap_table():
    d = pd.read_csv(RESULTS)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for pilot in ("CLIP_TEXT", "REVERSIBLE"):
        candidate = d[f"{pilot}|VUS_PR"].to_numpy(float)
        for arm in BASELINES:
            baseline = d[f"{arm}|VUS_PR"].to_numpy(float)
            delta = candidate - baseline
            idx = rng.integers(0, len(d), size=(BOOTSTRAP_REPS, len(d)))
            boot = delta[idx].mean(axis=1)
            record = {
                "pilot": pilot,
                "baseline": arm,
                "n_groups": int(d["group"].nunique()),
                "mean_pilot_VUS": float(candidate.mean()),
                "mean_baseline_VUS": float(baseline.mean()),
                "mean_paired_delta": float(delta.mean()),
                "ci95_low": float(np.quantile(boot, 0.025)),
                "ci95_high": float(np.quantile(boot, 0.975)),
                "bootstrap_reps": BOOTSTRAP_REPS,
                "bootstrap_seed": BOOTSTRAP_SEED,
            }
            for stratum in ("UCR", "MULTI", "NONUCR"):
                mask = d["stratum"].to_numpy() == stratum
                record[f"{stratum}_mean_paired_delta"] = float(delta[mask].mean())
            rows.append(record)
    pd.DataFrame(rows).to_csv(BOOTSTRAP, index=False)


if __name__ == "__main__":
    main()
