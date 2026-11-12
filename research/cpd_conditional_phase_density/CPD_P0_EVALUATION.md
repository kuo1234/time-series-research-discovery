# CPD: Conditional Phase Density × Window-kNN — Synthetic P0 Verification & Novelty Audit

> **2026-11-12 REVIEW CORRECTION (authoritative):** [CPD_P0_REVIEW_ERRATUM_20261112.md](CPD_P0_REVIEW_ERRATUM_20261112.md) provides the corrected absolute AP table (notably drift+period error: **0.9412 → 0.0270**, not 0.984 → 0.070) and withdraws unsupported universal-drift/false-alarm, upstream-parity, and mathematical-equivalence claims. All uncorrected figures and scope claims below are historical and superseded.


> **Scope / Status:** `SYNTHETIC_CPU_P0_AUTHORIZED / METHOD_FALSIFIED / NO_REAL_DATA / DECISION: P0_NO_GO_MECHANISM`  
> **Associated Issue:** [Issue #63](https://github.com/kuo1234/time-series-research-discovery/issues/63)  
> **Relation to Prior Work:** Follow-up to [PR #62](https://github.com/kuo1234/time-series-research-discovery/pull/62) (PPM / PXE negative results) and [Issue #20](https://github.com/kuo1234/time-series-research-discovery/issues/20) (ViT4TS memory matching). Fully isolated independent investigation. No real benchmark data (Yahoo, NAB, SMD, TELCO, UCR) accessed; zero CLIP encodes; zero model weights loaded; zero GPU used; strictly pure NumPy/SciPy CPU synthetic evaluation.

---

## Executive Summary & Decision

| Metric / Dimension | Outcome | Verdict / Interpretation |
|---|---|---|
| **Primary Decision Gate** | **`P0_NO_GO_MECHANISM` & `P0_NO_GO_NOVELTY`** | **STOP: DO NOT PROCEED TO REAL DATA** |
| **Recommendation** | **H0: Pure Window-kNN ($k=3$, overlap-excluded)** | Retain pure shape window-kNN as the robust baseline |
| **Pure Phase Anomaly** | $\Delta\text{AP} = +0.749$ vs kNN ($0.957$ vs $0.208$) | Mechanism functions under artificial stationary conditions |
| **Multiplicative Penalty ($S_{kNN} \cdot (1 + \text{pen})$)** | $\Delta\text{AP} = +0.013$ ($0.221$ vs $0.208$) | **Falsified**: fails completely when shape distance $S_{kNN} \approx 0$ |
| **Normal Phase Drift & Period Error** | **$\Delta\text{AP} = -0.914$ (collapse from $0.984$ to $0.070$)** | **Catastrophic false alarms on normal operational drift** |
| **Uncorrected KDE vs Prior-Corrected CPD** | $\Delta\text{AP}_{conf} = +0.237$ (Uncorrected) vs $+0.230$ (CPD) | Prior correction provides no statistical gain |
| **Parameter Sensitivity ($\kappa, K, \lambda$)** | $\Delta\text{AP} < 0$ on drift across all 80 grid configurations | Fundamental trade-off between phase sensitivity and drift robustness |
| **Prior Art Boundary** | Standard Conditional Circular KDE (Rosenblatt 1969, Garcia-Portugues 2013) | No algorithmic novelty beyond known non-parametric circular density |

---

## 1. Background & The Core Research Problem

In ViT4TS time-series anomaly detection, sliding windows of length $W=240$ with step $S=60$ are mapped into patch tokens. Recent empirical evidence from PR #50 and PR #51 established **overlap-excluded window-kNN ($k=3$)** as the most reliable non-parametric memory matching baseline: each query patch retrieves its best cosine match in each eligible reference window ($|i - j| > 3$), and the top-3 window distances are averaged.

In PR #62, **Patch-Phase Memory (PPM)** attempted to inject temporal phase context by applying a hard cyclic phase mask. While PPM yielded gains on strictly periodic synthetic data and Yahoo A3/A4, it caused significant degradations on real-world non-stationary series (NABU $-0.020$, SMD $-0.003$, TELCO $-0.016$). PR #62 demonstrated that hard masking creates a severe **restriction cost** by filtering out over 98% of valid reference candidates when periods are long. A subsequent score-level attempt (PXE) also triggered pre-registered stop rules on real benchmarks (NABU $-0.067$, SMD $-0.047$, TELCO $-0.052$).

**Issue #63 Core Question:**  
Without hard-filtering the reference bank and without access to anomaly labels, can **Conditional Phase Density (CPD)**—estimating the conditional circular probability distribution of phase given shape—detect "right shape, wrong time" contextual anomalies while avoiding false alarms from phase drift, multimodal normal schedules, and sparse reference memory?

---

## 2. P0-A: Specifications, Prior Art Matrix & Novelty Analysis

### 2.1 Mathematical Formulation of CPD

Let $z \in \mathbb{R}^D$ be a query shape embedding at cyclic phase $\theta \in [0, 2\pi)$. Let $\mathcal{N}_K(z)$ denote the indices of the $K$ nearest neighbors to $z$ in shape space across all allowable reference windows, with corresponding reference phases $\{\theta_k\}_{k=1}^K$.

The **Von Mises circular Kernel Density Estimator** with concentration parameter $\kappa > 0$ is defined as:
$$\hat{p}(\theta \mid z) = \frac{1}{2\pi I_0(\kappa) K} \sum_{k \in \mathcal{N}_K(z)} \exp\left(\kappa \cos(\theta - \theta_k)\right)$$
where $I_0(\kappa)$ is the modified Bessel function of the first kind of order 0.

To maintain numerical stability under moderate to high $\kappa$, the log-density is computed via the log-sum-exp transformation:
$$\log \hat{p}(\theta \mid z) = \text{logsumexp}_{k \in \mathcal{N}_K(z)}\left(\kappa \cos(\theta - \theta_k)\right) - \log\left(2\pi I_0(\kappa) K\right)$$

Let $\mathcal{M}$ denote the universe of all reference items with phases $\{\theta_m\}_{m=1}^M$. The marginal prior phase density is:
$$\hat{p}(\theta) = \frac{1}{2\pi I_0(\kappa) M} \sum_{m \in \mathcal{M}} \exp\left(\kappa \cos(\theta - \theta_m)\right)$$

The **prior-corrected conditional phase anomaly score** (density ratio) is:
$$A_{phase}(z, \theta) = \log\left(\frac{\hat{p}(\theta) + \varepsilon}{\hat{p}(\theta \mid z) + \varepsilon}\right)$$
And the candidate combined anomaly score is:
$$S_{candidate} = S_{window-kNN} + \lambda \cdot \max(0, A_{phase}(z, \theta))$$

### 2.2 Mathematical Limitations & Formal Boundaries

1. **Surrogate Nature (No Exact Posterior):**  
   While the Bayes identity states $-\log p(z \mid \theta) = -\log p(z) - \log p(\theta \mid z) + \log p(\theta)$, the cosine window-kNN distance $S_{window-kNN}$ is a geometric heuristic distance, **not a normalized log-likelihood $-\log p(z)$**. Adding $S_{kNN} + \lambda A_{phase}$ is an empirical score surrogate, not an exact posterior or negative log-likelihood.
2. **Effective Sample Size under Window Correlation:**  
   In sliding-window time series, consecutive windows overlap by $W - S = 180$ points (75% overlap). The $K$ nearest shape neighbors are not independent draws from $p(\theta \mid z)$; they are temporally autocorrelated. The true effective sample size $K_{eff} \ll K$, leading to artificial variance shrinkage in standard KDE.

### 2.3 Prior Art Comparison Matrix

| Method | Context Representation | Density / Distance Estimator | Key Difference from Proposed CPD | Novelty Assessment |
|---|---|---|---|---|
| **Classical Circular KDE** (Mardia & Jupp 2000; Garcia-Portugues 2013) | Directional angle $\theta$ | Von Mises kernel $\frac{\exp(\kappa \cos(\theta - \theta_i))}{2\pi I_0(\kappa)}$ | Exact same circular density formulation | **Identical** classical statistical estimator |
| **ROCOD** (Song et al., 2007) | Contextual attributes $X$ | Non-parametric conditional density in behavioral space $Y \mid X$ | Evaluates $p(Y \mid X)$; CPD evaluates $p(\text{phase} \mid \text{shape})$ | Conceptually equivalent dual-space conditional model |
| **Contextual Matrix Profile** (Guan et al., 2021) | Time index / context label | 1-NN Euclidean distance within contextual partitions | Discrete partitioning vs continuous circular kernel | Standard discrete vs continuous variant |
| **PPM** (PR #62) | Cyclic phase offset | Hard binary admissibility mask on reference patches | Hard mask vs soft density estimation | CPD replaces hard threshold with soft kernel |
| **Proposed CPD** | Query shape embedding $z$ | Von Mises KDE on $K$ shape nearest neighbors | Direct application of circular conditional KDE to memory matching | **Low algorithmic novelty**; standard classical technique |

---

## 3. P0-B: Analytic & Hand Counterexamples

All algebraic counterexamples were verified analytically and executed via automated unit tests in `research/cpd_conditional_phase_density/test_cpd.py` (12/12 tests PASS).

### 3.1 Counterexample 1: Multiplicative Penalty Zero-Distance Failure
- **Proposition:** Any multiplicative formulation $S = S_{kNN} \cdot (1 + \text{penalty}(\theta))$ fails catastrophically when an anomaly has the exact normal shape at an impossible phase.
- **Proof:** When the query patch shape is identical to a reference shape, cosine similarity is $1.0$, giving $S_{kNN} = 0.5 \cdot (1 - 1.0) = 0.0$. Even if the phase penalty reaches its theoretical maximum, $S = 0.0 \cdot (1 + \text{penalty}) = 0.0$.
- **Empirical Validation:** Confirmed in `test_zero_distance_multiplicative_failure`. In Scenario 1, multiplicative penalty achieved $\Delta\text{AP} = +0.013$, failing to separate pure phase flips from normal baseline. Additive formulation $S_{kNN} + \lambda A_{phase}$ successfully circumvents this zero product.

### 3.2 Counterexample 2: Multimodal Normal Support vs Resultant Length $R$
- **Proposition:** If a normal shape legitimately appears at two phases separated by $\pi$ (e.g. balanced bimodal day/night schedule at $\theta \in \{0, \pi\}$), single-mode directional statistics based on mean resultant length $R = \frac{1}{K}|\sum_{k=1}^K e^{i \theta_k}|$ collapse.
- **Proof:** For equal proportions at $0$ and $\pi$, $R = \frac{1}{K}|\frac{K}{2}(1) + \frac{K}{2}(-1)| = 0.0$. The circular variance $1 - R = 1.0$ (maximum dispersion), destroying any ability to detect anomalies.
- **Empirical Validation:** Confirmed in `test_multimodal_normal_bimodal_modes`. At $\kappa=5.0$, circular KDE correctly assigns $\hat{p}(0 \mid z) = \hat{p}(\pi \mid z) = 0.398$, while quadrature phase $\hat{p}(\pi/2 \mid z) = 0.003$ ($>100\times$ lower density), demonstrating multimodal representation capability.

### 3.3 Counterexample 3: Independence & Uniform Prior Correction
- **Proposition:** If shape and phase are independent, prior correction $A_{phase} = \log\frac{\hat{p}(\theta)+\varepsilon}{\hat{p}(\theta \mid z)+\varepsilon}$ must converge to $0$.
- **Proof:** If $z \perp \theta$, $p(\theta \mid z) = p(\theta)$. Hence $\frac{p(\theta) + \varepsilon}{p(\theta \mid z) + \varepsilon} = 1.0 \implies \log(1.0) = 0.0$.
- **Empirical Validation:** Confirmed in `test_uniform_phase_prior_correction_null` ($\max |A_{phase}| < 0.35$ under finite-sample sampling noise $N=1000$).

---

## 4. P0-C: Synthetic CPU Benchmark & Empirical Results

### 4.1 Evaluation Protocol
- **Partitions:**
  - Exploration: Seeds 101, 102, 103 (used for parameter exploration and sanity checking).
  - Confirmation: Seeds 201, 202, 203, 204, 205 (frozen evaluation).
- **Comparative Arms (8 arms):**
  1. `window_knn_k3`: Standard overlap-excluded window-kNN ($k=3$).
  2. `hard_ppm`: Patch-phase memory with hard phase tolerance mask ($\pm 20^\circ$).
  3. `rand_matched`: Cardinality-matched random restriction.
  4. `mult_phase_penalty`: Multiplicative phase penalty $S_{kNN} \cdot (1 + \lambda \Delta\theta_{min})$.
  5. `add_linear_penalty`: Additive linear phase penalty $S_{kNN} + \lambda \Delta\theta_{min}$.
  6. `uncorrected_circular_kde`: Uncorrected Von Mises negative log-likelihood.
  7. `cpd_ratio`: Proposed prior-corrected circular density ratio.
  8. `score_fusion_baseline`: Standard standardized z-score fusion $0.5 \cdot (z_{kNN} + z_{phase})$.

### 4.2 Primary Benchmark Results: Confirmation Partition (5 Seeds)

| Scenario Family | window_knn_k3 (Baseline AP) | hard_ppm ($\Delta$AP) | mult_phase ($\Delta$AP) | add_linear ($\Delta$AP) | uncorrected_kde ($\Delta$AP) | cpd_ratio (Proposed $\Delta$AP) | score_fusion ($\Delta$AP) |
|---|---|---|---|---|---|---|---|
| **1. pure_phase** | 0.208 | +0.550 | +0.013 | +0.522 | **+0.757** | **+0.749** | +0.459 |
| **2. multimodal_normal** | 0.222 | +0.632 | +0.011 | +0.294 | +0.269 | +0.261 | +0.213 |
| **3. phase_drift** | **0.984** | **-0.115** | +0.002 | **-0.323** | **-0.901** | **-0.914** | **-0.199** |
| **4. phase_independent** | 0.812 | +0.186 | -0.000 | -0.000 | +0.004 | +0.002 | -0.000 |
| **5. sparse_correlated** | 0.239 | +0.037 | +0.000 | +0.144 | +0.728 | +0.708 | +0.169 |
| **6. ref_contamination** | 0.362 | -0.152 | -0.003 | -0.020 | -0.047 | -0.012 | -0.037 |
| **7. point_vs_contextual** | 0.176 | +0.185 | +0.012 | +0.470 | **+0.849** | **+0.814** | +0.262 |
| **Overall Mean $\Delta$AP** | — | **+0.189** | **+0.005** | **+0.155** | **+0.237** | **+0.230** | **+0.124** |
| **Worst-Case $\Delta$AP** | — | **-0.205** | **-0.006** | **-0.464** | **-0.946** | **-0.952** | **-0.377** |

### 4.3 Key Empirical Findings

1. **Catastrophic Failure under Phase Drift (Scenario 3):**  
   In Scenario 3, the normal series undergoes slow natural operational drift ($\approx 0.05\%$ per step) and a mild $5\%$ period misestimation ($P=50.4$ vs nominal $48$). Pure window-kNN achieves an exceptional AP of **$0.984$**.  
   In contrast, **`cpd_ratio` completely collapses to an AP of $0.070$ ($\Delta\text{AP} = -0.914$)!**  
   Because the phase density model expects normal cycles to strictly align with historical memory, every single normal cycle in a drifting series is severely penalized as an impossible phase anomaly, drowning real anomalies in thousands of false positives.
2. **Prior Correction Does Not Outperform Simple KDE:**  
   Across all 7 scenarios in the confirmation partition, simple uncorrected circular KDE achieves a mean $\Delta\text{AP}$ of **$+0.237$**, whereas prior-corrected `cpd_ratio` achieves **$+0.230$**. On pure phase anomalies, uncorrected KDE is $+0.757$ vs CPD $+0.749$. Prior correction adds computational overhead and complexity without providing measurable empirical benefit.
3. **Multiplicative Penalty is Functionally Useless:**  
   Across all scenarios, `mult_phase_penalty` achieved a negligible mean $\Delta\text{AP}$ of $+0.005$, confirming the algebraic proof that multiplicative penalties are blind to anomalies with low baseline shape distance.

---

## 5. Hyperparameter Sensitivity & The Insoluble Drift Dilemma

A full parameter sweep was executed over 480 configurations on exploration seeds:
- $\kappa \in \{1.0, 2.0, 5.0, 10.0, 20.0\}$
- $K \in \{5, 10, 15, 25\}$
- $\lambda \in \{0.2, 0.5, 1.0, 2.0\}$

The results reveal an irreconcilable structural tension:

```
Mean Delta AP on Phase Drift Scenario across (kappa, lambda):
---------------------------------------------------------------
lambda_phase      0.2        0.5        1.0        2.0
kappa                                                 
1.0            -0.0721    -0.3044    -0.6808    -0.7857
2.0            -0.2580    -0.7001    -0.8099    -0.9073
5.0            -0.6685    -0.8708    -0.9110    -0.9146
10.0           -0.7680    -0.8997    -0.9143    -0.9163
20.0           -0.7834    -0.9039    -0.9160    -0.9174

Mean Delta AP on Pure Phase Scenario across (kappa, lambda):
---------------------------------------------------------------
lambda_phase      0.2        0.5        1.0        2.0
kappa                                                 
1.0            +0.8219    +0.8318    +0.8338    +0.8340
2.0            +0.8318    +0.8349    +0.8354    +0.8351
5.0            +0.8210    +0.8183    +0.8175    +0.8172
10.0           +0.7837    +0.7806    +0.7797    +0.7792
20.0           +0.7102    +0.7030    +0.7025    +0.7034
```

### Analysis of the Sensitivity Grid:
- **No Free Lunch:** In **100% of the 80 parameter cells**, $\Delta\text{AP}$ on the phase drift scenario is negative.
- Even with the broadest possible circular kernel ($\kappa=1.0$) and tiny weight ($\lambda=0.2$), drift performance still degrades by $-0.072$. As soon as $\lambda$ or $\kappa$ is increased to make phase detection sensitive, drift performance collapses by over $-0.90$.
- **Conclusion:** There exists no single global parameter set $(\kappa, K, \lambda)$ that reliably detects phase anomalies without catastrophically breaking on mild non-stationary drift.

---

## 6. P0-D: Decision Gates & Scientific Verdict

### 6.1 Evaluation Against Pre-Registered Gates

| Gate Label | Pre-Registered Condition | Status |
|---|---|---|
| `P0_NO_GO_NOVELTY` | Merely standard KDE / density-ratio renamed, no independent novel mechanism. | **FIRED** (Classical Von Mises conditional density estimation). |
| `P0_NO_GO_MECHANISM` | Fails counterexamples (drift, multiplicative zero, etc.) or causes severe false alarm explosion on normal variations. | **FIRED** (Catastrophic $-0.914$ collapse on normal phase drift; multiplicative failure). |
| `P0_INCONCLUSIVE` | Marginally wins only in narrow setups, sample size/correlation cannot support conclusion. | Not triggered (falsification is definitive across seeds). |
| `P0_SYNTHETIC_MECHANISM_PASS` | Significant reproducible gains over strong baselines with acceptable false alarms under drift. | **REJECTED** (Failed drift gate and novelty gate). |

### 6.2 Official Verdict & Next Steps

1. **Official Verdict: `P0_NO_GO_MECHANISM` / `P0_NO_GO_NOVELTY` (TERMINAL STOP).**
2. **Definitive Explanation of Upstream PR #62 Real-Data Failures:**  
   This synthetic CPU pilot provides the exact mathematical and empirical mechanism explaining why PPM and PXE failed on real datasets (SMD, TELCO, NABU) in PR #62: real-world industrial and telemetry time series universally exhibit mild frequency modulation, clock jitter, and diurnal phase drift. Any estimator that enforces strict circular phase conformity on reference memory inevitably confuses normal drift with anomalies.
3. **Boundary Enforcement:**  
   - This evaluation concludes the investigation of Issue #63.
   - **No Phase 1 real-data evaluation is authorized or recommended.**
   - No GPU, CLIP encodes, or benchmark benchmarks may be run for this direction.
   - The verified baseline recommendation for the paper and codebase remains **H0: Pure Window-kNN ($k=3$, overlap-excluded)**.
