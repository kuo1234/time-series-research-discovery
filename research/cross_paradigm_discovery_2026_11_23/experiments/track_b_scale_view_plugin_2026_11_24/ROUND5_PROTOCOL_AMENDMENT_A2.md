# Round 5 protocol amendment A2 — pairwise-supported residual

**Amendment status:** sealed before Phase 0 and before any Round 5 quality metric.
**Base protocol:** [ROUND5_PROTOCOL.md](ROUND5_PROTOCOL.md), committed at `205c3bc`; [Amendment A1](ROUND5_PROTOCOL_AMENDMENT_A1.md), committed at `398d3dc`.
**Reason:** prevent a single large, unsupported scale residual from gaining support from a different pair of views.

This amendment supersedes only the candidate score formula and candidate-specific arms in Sections 4–6 of the base protocol. All splits, source/renderer/model contracts, seeds, support/calibration rules, simple reducer families, metrics, numeric margins, and other gates remain unchanged unless explicitly stated below. No quality metric has been computed.

## Candidate and matched arms

Retain the base definitions of (z_{s,v,t}), (E_{v,t}), (A_t=\operatorname{mean}_{v\in V_t}E_{v,t}), (\tau_E) (normal-only gate-calibration q95), and (C_t) (fraction of unordered pairs where **both** (E) values exceed (\tau_E)). For every unordered pair, define

\[
g(a,b)=\sqrt{ab}\;\mathbf{1}[a>\tau_E\ \land\ b>\tau_E].
\]

The same-timestamp pairwise-supported excess is

\[
G_t=\binom{m_t}{2}^{-1}\sum_{v<w}g(E_{v,t},E_{w,t}),
\]

with (G_t=0) for (m_t<2). The frozen candidate is (S_{11,t}=\operatorname{mean}_{v\in V_t}B_{v,t}+G_t), coefficient exactly one. A pair contributes only when *both distinct views* exceed the normal-only scale-excess threshold; one large unsupported view cannot contribute by itself.

Matched factorial controls remain (S_{00}=B), (S_{10}=B+A) (scale excess without cross-view support), and (S_{01}=B+C) (support count without excess magnitude). Use the same preregistered interaction contrast `AP(S11)-AP(S10)-AP(S01)+AP(S00)`. Keep pure `E_ONLY`, pure `SUPPORT_ONLY`, calibrated P/LMP, and MEAN/MEDIAN/MAX/MIN reducer arms.

The Phase 0 non-reducer sentinel uses τ=`0.5` and excess vectors `(2,2,0,0)` and `(2,1,1,0)`. Their mean, max, median, and min are identical (`1, 2, 1, 0`), while (G_t) differs (`1/3` vs `0.638071`). Slot-label permutation must leave (G_t) unchanged within `1e-10`.

## Random-view support null

Keep the base/A1 derangement of timestamps within exact ordered view-signature strata. For (t), let π(t) be its non-self donor timestamp. Define the phase-preserving misaligned support control:

\[
G^{rand}_t=\binom{m_t}{2}^{-1}\sum_{v<w}\frac{g(E_{v,t},E_{w,\pi(t)})+g(E_{w,t},E_{v,\pi(t)})}{2}.
\]

The random-control score is (S^{rand}_{11,t}=\operatorname{mean}_{v\in V_t}B_{v,t}+G^{rand}_t). It keeps target excess values, peer-view cardinality, phase slots, local patch phases, and all condition prevalence; only the timestamp correspondence is broken. No labels select donor timestamps.

## Decision amendment

Replace references to (A_tC_t) in the base protocol with (G_t), and compare the candidate to (S^{rand}_{11}) as defined here. All PASS margins remain unchanged and apply to this A2 candidate. A `SCALE_VIEW_PLUGIN_MECHANISM_PASS` requires candidate gains over (LMP_{RAW}), (LMP_{CAL}/S_{00}), (P_{CAL}), (S_{10}), (S_{01}), (S^{rand}_{11}), and the best simple reducer, plus the frozen interaction and benign/long guards. Otherwise use the result-precedence rule in Amendment A1.
