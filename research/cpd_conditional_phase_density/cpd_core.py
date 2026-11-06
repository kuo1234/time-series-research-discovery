"""Core algorithms and mathematical formulations for CPD (Conditional Phase Density) P0.
Includes:
- Numerically stable Von Mises circular KDE (log-sum-exp, Bessel function I0)
- Prior-corrected conditional phase density ratio
- Window-kNN (overlap-excluded k=3)
- Hard PPM & cardinality-matched RAND baselines
- Multiplicative and Additive phase penalty baselines
- Score fusion baseline
- Downstream point-level projection and metric calculation (AP, FPR, Recall, drift alarms)
"""
import math
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.special import i0, logsumexp
from sklearn.metrics import average_precision_score


def circular_dist(theta1: np.ndarray, theta2: np.ndarray) -> np.ndarray:
    """Shortest angular distance on circle [0, 2*pi). Result in [0, pi]."""
    diff = np.abs(theta1 - theta2) % (2 * np.pi)
    return np.minimum(diff, 2 * np.pi - diff)


def von_mises_log_kde(theta_query: np.ndarray, theta_ref: np.ndarray, kappa: float) -> np.ndarray:
    """Compute log p_hat(theta_query) under Von Mises circular KDE from theta_ref.
    theta_query: (Q,)
    theta_ref: (K,)
    kappa: concentration parameter > 0
    Returns: (Q,) 1D array of log density values.
    Formula:
      p(theta) = 1 / (2*pi * I0(kappa) * K) * sum_k exp(kappa * cos(theta - theta_k))
      log p(theta) = logsumexp_k(kappa * cos(theta - theta_k)) - log(2*pi * I0(kappa) * K)
    """
    theta_query = np.atleast_1d(theta_query).astype(float).ravel()
    theta_ref = np.atleast_1d(theta_ref).astype(float).ravel()
    Q = len(theta_query)
    K = len(theta_ref)
    if K == 0:
        return np.full(Q, -np.inf)
    
    # Cosine difference matrix: (Q, K)
    cos_diff = np.cos(theta_query[:, None] - theta_ref[None, :])
    # logsumexp over K -> (Q,)
    log_sum = logsumexp(kappa * cos_diff, axis=1).ravel()
    log_norm = float(np.log(2.0 * np.pi * i0(kappa) * K + 1e-15))
    return log_sum - log_norm


def conditional_phase_density_ratio(
    theta_query: np.ndarray,
    theta_neighbors: np.ndarray,
    theta_universe: np.ndarray,
    kappa: float = 5.0,
    eps: float = 1e-6
) -> np.ndarray:
    """Prior-corrected conditional phase anomaly score:
    A_phase(z, theta) = log[ (p_hat(theta) + eps) / (p_hat(theta | z) + eps) ]
    theta_query: (Q,)
    theta_neighbors: (Q, K) phases of top-K shape neighbors
    theta_universe: (M,) all reference phases
    """
    Q = len(theta_query)
    # Global prior p(theta_query)
    log_p_prior = von_mises_log_kde(theta_query, theta_universe, kappa=kappa)
    p_prior = np.exp(log_p_prior)

    A_phase = np.zeros(Q, dtype=float)
    for q in range(Q):
        log_p_cond = float(von_mises_log_kde(np.array([theta_query[q]]), theta_neighbors[q], kappa=kappa)[0])
        p_cond = math.exp(log_p_cond)
        # Ratio
        A_phase[q] = math.log((float(p_prior[q]) + eps) / (p_cond + eps))

    return A_phase


def extract_window_patches(
    x: np.ndarray,
    W: int = 240,
    S: int = 60,
    N_patches: int = 15,
    feature_dim: int = 16
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice 1D series x into windows of length W with step S, and extract N_patches features per window.
    Returns:
      Z: (NW, N_patches, feature_dim) normalized patch features
      window_starts: (NW,) start indices
      patch_indices: (NW, N_patches) center indices of patches in original series
    """
    T = len(x)
    NW = (T - W) // S + 1
    if NW < 1:
        # Fallback for short series
        W = min(T, 120)
        S = max(1, W // 4)
        NW = (T - W) // S + 1
    
    patch_len = W // N_patches
    Z = np.zeros((NW, N_patches, feature_dim), dtype=np.float32)
    window_starts = np.zeros(NW, dtype=int)
    patch_indices = np.zeros((NW, N_patches), dtype=int)

    for i in range(NW):
        s = i * S
        window_starts[i] = s
        w_data = x[s:s + W]
        # Standard detrend & min-max within window
        w_mean = np.mean(w_data)
        w_std = np.std(w_data) + 1e-8
        w_norm = (w_data - w_mean) / w_std

        for p in range(N_patches):
            ps = p * patch_len
            pe = ps + patch_len
            seg = w_norm[ps:pe]
            patch_indices[i, p] = s + (ps + pe) // 2

            # Extract deterministic multi-scale features:
            # 1. mean, std, min, max
            # 2. linear slope (first derivative)
            # 3. curvature (second derivative)
            # 4. FFT harmonics (first 8 real/imag frequencies)
            f_mean = np.mean(seg)
            f_std = np.std(seg)
            f_diff1 = np.mean(np.diff(seg)) if len(seg) > 1 else 0.0
            f_diff2 = np.mean(np.diff(seg, n=2)) if len(seg) > 2 else 0.0
            
            fft_vals = np.fft.rfft(seg)
            fft_mag = np.abs(fft_vals[:6])
            if len(fft_mag) < 6:
                fft_mag = np.pad(fft_mag, (0, 6 - len(fft_mag)))
            
            feats = np.zeros(feature_dim, dtype=np.float32)
            feats[0] = f_mean
            feats[1] = f_std
            feats[2] = f_diff1
            feats[3] = f_diff2
            feats[4:10] = fft_mag[:6]
            feats[10] = np.quantile(seg, 0.25)
            feats[11] = np.quantile(seg, 0.75)
            feats[12] = seg[0]
            feats[13] = seg[-1]
            feats[14] = np.max(seg) - np.min(seg)
            feats[15] = np.sum(seg**2) / len(seg)

            # L2 normalize
            norm = np.linalg.norm(feats) + 1e-8
            Z[i, p] = feats / norm

    return Z, window_starts, patch_indices


def compute_all_arms_scores(
    Z: np.ndarray,
    window_starts: np.ndarray,
    patch_indices: np.ndarray,
    period: float,
    OVL: int = 3,
    k_nn: int = 3,
    K_phase_neighbors: int = 15,
    kappa: float = 5.0,
    lambda_phase: float = 1.0,
    ppm_phase_tol: float = 0.35,  # radians (~ 20 degrees)
) -> Dict[str, np.ndarray]:
    """Compute scores for all 8 comparative arms:
    0. window_knn_k3
    1. hard_ppm
    2. rand_matched
    3. mult_phase_penalty
    4. add_linear_penalty
    5. uncorrected_circular_kde
    6. cpd_ratio (proposed)
    7. score_fusion_baseline
    Returns dict mapping arm name -> patch anomaly scores (NW, N_patches).
    """
    NW, N_patches, D = Z.shape
    P = float(period)

    # Compute phases for all patches: (NW, N_patches) in [0, 2*pi)
    patch_phases = (patch_indices % P) * (2 * np.pi / P)

    # Precompute pairwise patch cosine distances between windows
    # For query window i, patch p, and ref window j:
    # d(i, p, j) = 0.5 * (1 - max_q cos(Z[i, p], Z[j, q]))
    # Compute dot products: (NW, N_patches) x (NW, N_patches)
    # Flatten Z_ref to (NW * N_patches, D)
    Z_flat = Z.reshape(NW * N_patches, D)  # (M, D)
    M = NW * N_patches
    universe_phases = patch_phases.reshape(M)

    # Output arrays: (NW, N_patches)
    scores = {
        "window_knn_k3": np.zeros((NW, N_patches), dtype=float),
        "hard_ppm": np.zeros((NW, N_patches), dtype=float),
        "rand_matched": np.zeros((NW, N_patches), dtype=float),
        "mult_phase_penalty": np.zeros((NW, N_patches), dtype=float),
        "add_linear_penalty": np.zeros((NW, N_patches), dtype=float),
        "uncorrected_circular_kde": np.zeros((NW, N_patches), dtype=float),
        "cpd_ratio": np.zeros((NW, N_patches), dtype=float),
        "score_fusion_baseline": np.zeros((NW, N_patches), dtype=float),
    }

    rng = np.random.default_rng(12345)

    for i in range(NW):
        # Allowed reference windows: overlap excluded |i - j| > OVL
        allowed_windows = [j for j in range(NW) if abs(i - j) > OVL]
        if len(allowed_windows) == 0:
            allowed_windows = [j for j in range(NW) if j != i]
        if len(allowed_windows) == 0:
            continue

        for p in range(N_patches):
            z_q = Z[i, p]  # (D,)
            theta_q = patch_phases[i, p]

            # 1. Compute distance to each allowed reference window
            # Best match in window j: min_q 0.5 * (1 - cos(z_q, Z[j, q]))
            window_min_dists = []
            admissible_ppm_dists = []
            all_candidate_dists = []
            all_candidate_phases = []

            for j in allowed_windows:
                sims = np.dot(Z[j], z_q)  # (N_patches,)
                dists = 0.5 * (1.0 - sims)  # in [0, 1]
                window_min_dists.append(np.min(dists))

                # For PPM and global shape neighbors
                for q in range(N_patches):
                    d_jq = dists[q]
                    th_jq = patch_phases[j, q]
                    all_candidate_dists.append(d_jq)
                    all_candidate_phases.append(th_jq)

                    # PPM condition: circular distance <= ppm_phase_tol
                    if circular_dist(theta_q, th_jq) <= ppm_phase_tol:
                        admissible_ppm_dists.append(d_jq)

            # --- Arm 0: Window-kNN (k=3 order statistic over allowed windows) ---
            window_min_dists.sort()
            k_eff = min(k_nn, len(window_min_dists))
            s_knn = float(np.mean(window_min_dists[:k_eff]))
            scores["window_knn_k3"][i, p] = s_knn

            # --- Arm 1: Hard PPM (mean of smallest 3 admissible matches, or fallback) ---
            if len(admissible_ppm_dists) > 0:
                admissible_ppm_dists.sort()
                k_ppm = min(k_nn, len(admissible_ppm_dists))
                s_ppm = float(np.mean(admissible_ppm_dists[:k_ppm]))
            else:
                # No admissible match in same phase: max penalty 1.0
                s_ppm = 1.0
            scores["hard_ppm"][i, p] = s_ppm

            # --- Arm 2: RAND (cardinality-matched random restriction) ---
            m_admit = max(1, len(admissible_ppm_dists))
            if len(all_candidate_dists) > 0:
                rand_indices = rng.choice(len(all_candidate_dists), size=min(m_admit, len(all_candidate_dists)), replace=False)
                rand_dists = [all_candidate_dists[idx] for idx in rand_indices]
                rand_dists.sort()
                k_rand = min(k_nn, len(rand_dists))
                scores["rand_matched"][i, p] = float(np.mean(rand_dists[:k_rand]))
            else:
                scores["rand_matched"][i, p] = s_knn

            # Find top K nearest neighbors in SHAPE space
            cand_arr_dist = np.array(all_candidate_dists)
            cand_arr_phase = np.array(all_candidate_phases)
            order = np.argsort(cand_arr_dist)
            k_shape = min(K_phase_neighbors, len(cand_arr_dist))
            nn_phases = cand_arr_phase[order[:k_shape]]  # (k_shape,)
            min_phase_diff = np.min(circular_dist(theta_q, nn_phases)) if len(nn_phases) > 0 else 0.0

            # --- Arm 3: Multiplicative Penalty S_knn * (1 + penalty) ---
            # Normalized angular distance in [0, 1]
            phase_pen_norm = min_phase_diff / np.pi
            scores["mult_phase_penalty"][i, p] = s_knn * (1.0 + lambda_phase * phase_pen_norm)

            # --- Arm 4: Additive Linear Penalty S_knn + lambda * min_phase_diff ---
            scores["add_linear_penalty"][i, p] = s_knn + (lambda_phase * 0.1) * phase_pen_norm

            # --- Arm 5: Uncorrected Circular KDE ---
            log_p_cond = float(von_mises_log_kde(np.array([theta_q]), nn_phases, kappa=kappa)[0])
            # Anomaly is negative log-likelihood
            uncorr_score = -log_p_cond
            scores["uncorrected_circular_kde"][i, p] = s_knn + (lambda_phase * 0.05) * max(0.0, uncorr_score)

            # --- Arm 6: Prior-Corrected Conditional Circular KDE (CPD ratio) ---
            log_p_prior = float(von_mises_log_kde(np.array([theta_q]), universe_phases, kappa=kappa)[0])
            # A_phase = log( (p_prior + eps) / (p_cond + eps) )
            p_prior = math.exp(log_p_prior)
            p_cond = math.exp(log_p_cond)
            eps = 1e-4
            a_phase = math.log((p_prior + eps) / (p_cond + eps))
            # Only positive excess phase anomaly adds to shape distance
            scores["cpd_ratio"][i, p] = s_knn + (lambda_phase * 0.1) * max(0.0, a_phase)

            # --- Arm 7: Score Fusion Baseline ---
            # Raw independent phase anomaly
            scores["score_fusion_baseline"][i, p] = phase_pen_norm

    # For score fusion baseline, combine standardized z-scores
    s_knn_all = scores["window_knn_k3"]
    s_ph_all = scores["score_fusion_baseline"]
    z_knn = (s_knn_all - np.mean(s_knn_all)) / (np.std(s_knn_all) + 1e-8)
    z_ph = (s_ph_all - np.mean(s_ph_all)) / (np.std(s_ph_all) + 1e-8)
    scores["score_fusion_baseline"] = 0.5 * (z_knn + z_ph)

    return scores


def project_patch_scores_to_points(
    patch_scores: np.ndarray,
    patch_indices: np.ndarray,
    T: int,
    patch_radius: int = 8
) -> np.ndarray:
    """Project window-patch scores (NW, N_patches) onto the 1D time series (T,)
    via maximum-overlap or smoothed accumulation.
    """
    point_scores = np.zeros(T, dtype=float)
    counts = np.zeros(T, dtype=float)
    NW, N_patches = patch_scores.shape

    for i in range(NW):
        for p in range(N_patches):
            idx = patch_indices[i, p]
            sc = patch_scores[i, p]
            lo = max(0, idx - patch_radius)
            hi = min(T, idx + patch_radius + 1)
            point_scores[lo:hi] += sc
            counts[lo:hi] += 1.0

    counts = np.maximum(counts, 1.0)
    return point_scores / counts


def evaluate_arm_metrics(
    point_scores: np.ndarray,
    labels: np.ndarray,
    anomaly_type: np.ndarray,
    scenario: str
) -> Dict[str, float]:
    """Compute comprehensive metrics for an arm's point scores:
    - AP (Average Precision / AUPRC)
    - FPR at 95% specificity threshold
    - pure_phase_recall (if pure phase anomalies present)
    - point_spike_ap vs contextual_ap (if applicable)
    - normal_drift_fa_rate (false alarm rate on clean sections)
    """
    T = len(labels)
    n_pos = int(np.sum(labels))
    if n_pos == 0 or n_pos == T:
        return {"AP": 0.0, "FPR_95": 0.0}

    ap = float(average_precision_score(labels, point_scores))

    # Threshold for 95% specificity (top 5% of normal points)
    normal_scores = point_scores[labels == 0]
    thr_95 = float(np.percentile(normal_scores, 95.0))
    anom_scores = point_scores[labels == 1]
    recall_at_95 = float(np.mean(anom_scores >= thr_95))
    fpr = float(np.mean(normal_scores >= thr_95))

    metrics = {
        "AP": ap,
        "recall_at_95spec": recall_at_95,
        "FPR_normal": fpr,
    }

    # Scenario-specific granular metrics
    if "pure_phase" in anomaly_type:
        pp_mask = (anomaly_type == "pure_phase")
        metrics["pure_phase_recall"] = float(np.mean(point_scores[pp_mask] >= thr_95))
        # Compute sub-AP for pure phase
        metrics["pure_phase_sub_ap"] = float(average_precision_score(pp_mask.astype(int), point_scores))

    if "point_spike" in anomaly_type and "contextual_phase" in anomaly_type:
        sp_mask = (anomaly_type == "point_spike")
        ctx_mask = (anomaly_type == "contextual_phase")
        metrics["point_spike_recall"] = float(np.mean(point_scores[sp_mask] >= thr_95))
        metrics["contextual_phase_recall"] = float(np.mean(point_scores[ctx_mask] >= thr_95))

    return metrics
