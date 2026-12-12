# Methods: ViT4TS++ (design-level description; no results)

> Everything in this file describes frozen *designs*. Where a result is not yet produced, a `[PENDING]` marker is used and no number or direction is given. Source documents are the preregistrations and amendments cited in the footnotes; if this text and a preregistration disagree, the preregistration (with its git history) governs.

## 1. Evaluation contract and nested procedure

**Pool.** The Stage 7 pool is the S4_BENCH `dev_core` set (UCR Archive plus official TSB-AD-U Eva) minus the lineage-excluded sequences, leaving 589 logical IDs (286 source groups; 11 IDs excluded). Source groups are taken from the S4 group manifest. Strata for guards and reporting are UCR, TSB-MULTI (event count ≥ 2) and TSB-SINGLE (event count = 1).[^v1]

**Metric and aggregation.** The official TSB-AD VUS-PR (whole-series; window from the official `find_length_rank`) is computed per series, averaged within source group, then group-equal averaged. The mini-lab metric is not used for selection. Reported pairwise differences use the common valid set of all compared arms; for the official Eva table the common population is the lineage-eligible Eva 343 (the historical Eva 350 table is a reference only and is not differenced against it).[^v1]

**Outer folds and bootstrap.** Five outer folds by source group, `fold = (int(sha256(group_id + "|S7|20261209")[:8], 16) mod 5) + 1`. Outer-fold estimates use a group-level bootstrap with 10,000 resamples (seed 202712100701); inner selection uses 1,000 resamples (seed 202712100702 plus the fold number). Outer-fold intervals are *conditional exploratory intervals given the fixed folds and the fixed selection*; the five-fold selection frequencies are reported alongside them.[^v1]

**Baseline B0.** B0 is PCW_x30 as implemented in the S4_BENCH harness, including its legacy x30 behavior (the float32 `ceil` used for the divisor and the Python `ceil` used for the top-k capacity differ for some reference counts, so the divisor can exceed the number of summed distances). This legacy-compatible definition is the primary one; a repaired x30 is not evaluated because only point scores are stored. The per-arm fraction of queries with a capacity/divisor mismatch is reported descriptively, and no claim of robustness to the x30 definition is made.[^v2]

**Unlock conditions.** Candidate metrics stay locked until: B0 parity passes on all 589 of 589 IDs (no 2% waiver; both-undefined is legal), ten bindings are verified (including the dependency/environment receipt: package versions, the official VUS and window-finder sources, the transitive import list of `s4_metrics` with each non-stdlib module's `__file__` SHA), and a single formal run is produced with an immutable fingerprint and the SHAs and execution times of any external controller.[^v3]

## 2. Phase 1: nested combination of zero-shot components

**Components** (all adapted from the S4_BENCH implementation):

- *Reference slot R (at most one)*: R1a (legal references begin at least 480 points apart instead of 240); R1b-x30 / R1b-k3 (block-min: references are grouped into fixed 960-point time blocks, each query patch takes its minimum distance per block, and x30 or the third smallest is applied to the block distances); R2 (SP-REF: remove the 10% of reference windows with the highest raw-x30 window score). Block-min limits repeated counting from one fixed block; it does not guarantee statistical independence and does not count a long event only once. Queries with fewer than three valid references (or blocks) fall back to B0.
- *Scale slot T*: T7 pools tokens with k×k average pooling (k ∈ {1, 3}); at k = 3 the tokens are L2-normalized and PCW is re-estimated after pooling; the two scales are fused by harmonic mean.
- *Expert slot H (at most one)*: H1 (periodic Matrix Profile with subsequence length from the ACF peak period, applied only when ACF(m) ≥ .5, otherwise the current score is unchanged) and H2 (official HYDRA, if it runs under the official harness). Fusion with the current combination is an equal-weight (.5) average of within-series percentile ranks.[^v4]

**Admission of H.** On the training folds, H enters the comparison only if the group-equal mean of the per-series oracle gap (max(visual, external) − visual) is at least .03 and the median Pearson correlation of the series scores is below .5. Following S7-A4, the correlation is computed only over gate-on series, and at least eight gate-on source groups are required in the training folds; the oracle gap, the gain and the stratum guards use all training series (gate-off series contribute zero). Failure to be admitted means the gate was not passed; it does not show that Matrix Profile has no complementarity.[^v4]

**Nested selection (inside each outer-fold training part; fixed order R → T → H).** For each slot, every candidate is added to the current combination and the group-equal ΔVUS-PR on the training folds is computed; the candidate with the largest Δ is accepted only if Δ ≥ +.01, the group-bootstrap CI lower bound is above 0, and the three stratum point estimates are each ≥ −.02; otherwise the slot stays empty (the second-best candidate is never tried). At most three components are chosen. The outer fold k is scored with the combination selected outside fold k; the final combination is obtained by running the same rule on the whole pool. A descriptive interaction table J(R,T) = M(R,T) − M(R,0) − M(0,T) + M(0,0) over the five R levels (including none) and the two T7 levels is reported; it does not enter selection.[^v4]

**Phase 1 decision (outer-fold, group bootstrap).** `COMBINATION_EFFECTIVE`: combination − B0 ≥ +.02, CI lower bound > 0 and all three strata ≥ −.03; `POSITIVE_SMALL`: CI lower bound > 0 but not the previous row; `NO_ZERO_SHOT_GAIN`: the CI contains 0; `HARMFUL`: CI upper bound < 0. NaN, empty sets and inverted intervals fail closed. Conclusions are limited to nested estimates on exposed development data.[^v4]

## 3. Phase 2: supervised gated readout (engineering increment)

Phase 2 is a supervised engineering route, **not** claimed as a novel readout. For each outer fold k the experts are the Phase 1 combination selected outside fold k and B0 (both converted to within-series column-level rank logits as in the P5 EGR), plus an appearance expert (layer-12 column-mean tokens through the P5 APP structure: LayerNorm → 128 → two Transformer layers). A softmax gate mixes the column logits with a 38-dimensional sequence context (6 statistics of two fixed experts' `grid_max`, namely mean/std/skew, plus a 32-dimensional projection of the sequence hidden mean). If the fold's Phase 1 combination is B0, both expert slots remain with identical content (the architecture does not vary by fold) and gate weights are reported merged per expert. No RR features are used (P5 did not establish the preregistered RR increment).

Training follows the frozen P5 A1-2 recipe (AdamW lr 1e−3, weight decay 1e−2, 10 epochs, 256 windows per group per epoch with group-equal sampling, pos_weight capped at 50, column targets as the mean of 16 point labels, last epoch, three seeds averaged at the point-probability level), with scaler, sampling and pos_weight fitted on the training part only. Real point labels only; no synthetic augmentation.

Decisions are harm-first: `READOUT_HARMFUL` (overall CI upper bound < 0, or UCR CI upper bound < −.05) → `READOUT_EFFECTIVE` (P2 − P1 ≥ +.02, CI lower bound > 0, UCR point estimate ≥ −.02 with CI lower bound > −.05, the other two strata ≥ −.03) → `READOUT_POSITIVE_SMALL` → `READOUT_NO_GAIN`. P2 − B0, P2 − APP and P2 − gate-only are always reported with CIs but are descriptive. The UCR guard is a double guard, not a formal −.02 non-inferiority test. INCART transfer is descriptive and uses already exposed data. The nested input must be the single Phase 1 combination selected excluding fold k for both training and test windows of that fold, verified end to end by a label-permutation test.[^v5]

## 4. Phase 3: innovative readout

`[PENDING: the Phase 3 design is under preparation. A preregistration will be written before any Phase 1 candidate metric, on the same 589-ID nested framework, with Phase 2 as the comparator so that any gain cannot be attributed to supervision alone, and the Phase 3 route will be added to the EDB system-selection table. No design detail, endpoint or result is stated here.]`[^v6]

## 5. EDB transfer protocol

**System selected (S7-EDB-A6).** EDB tests exactly one system, chosen by this table in order: (0) any missing, unverifiable or invalid precondition → stop (not a negative result); (1) the P2 route holds (P2 is `READOUT_EFFECTIVE`; P2 − B0 meets the Phase 1 `COMBINATION_EFFECTIVE` condition on the same outer-fold population; the UCR guard relative to B0 holds; the INCART transfer P2 − P1 point estimate ≥ −.02) → the Phase 1 final combination plus the Phase 2 readout; (2) otherwise, if the Phase 1 eligibility holds (first complete Phase 1 verdict at least `POSITIVE_SMALL` and final combination ≠ B0) → the Phase 1 final combination; (3) otherwise EDB stays sealed (BLOCKED). A Phase 3 route is `[PENDING]`.[^v7]

**Data contract.** EDB records are scored as 45 fixed segments of 40,000 points (89 metadata-eligible records × 45 = 4,005 segments); each segment is an independent series with its own self-reference. Labels (ST/T episodes on signal 0) are produced by the frozen shared parser; record-level `INCLUDE` / `CONTRACT_EXCLUDED` dispositions are handled in custody (no all-zero filling). Before labels, a 2% score preflight is applied per arm over the 4,005 segments; after labels, the primary gate counts the union of B0 and final-system failures over label-definable `INCLUDE` segments and blocks above 5%. The unit is the subject group; the estimator is group-equal. A final analyzed group count below 30 gives `INSUFFICIENT_UNITS`, 30–39 gives an `EXPLORATORY_` prefix; the minimum detectable difference is derived from the actual DEV group-difference vector of the tested system, with a σ grid, before any EDB score.[^v7]

**Claims.** The verdict always carries the `TRANSFER_` prefix because lineage is not closed. Custody and modeling run under one Unix identity (`SAME_IDENTITY_DISCLOSED`); isolation relies on an in-process audit hook and open-file logging rather than operating-system isolation. The result answers how the frozen system performs under this ECG transfer contract; it is not an independent confirmation, an unseen-domain claim, or confirmation of the mechanism analysis.[^v7]

## References

[^v1]: `stage7/PREREG_S7.md:15-28,144-148`; `stage5/reviews/S5_REVIEW_R10.md:325-352`.
[^v2]: `stage7/PREREG_S7.md:30,104-105`; `stage7/STAGE7_LOG.md:26-31,46`; `stage5/reviews/S5_REVIEW_R11.md:260-276`.
[^v3]: `stage7/PREREG_S7.md:122,178-186,219-230` (S7-A6).
[^v4]: `stage7/PREREG_S7.md:29-76,154-161` (components, admission, selection, S7-A4 items 3–5).
[^v5]: `stage7/PREREG_S7_P2.md:14-54,62-90` (including S7-P2-A1 and S7-P2-A3).
[^v6]: `stage7/STAGE7_LOG.md:54-63`; `paper/CLAIMS_LEDGER.md` M10.
[^v7]: `stage7/PREREG_S7_EDB.md:284-387` (S7-EDB-A2 through A6); `stage5/PREREG_S5_P5.md:356-375` (45×40,000 segmentation); `stage7/STAGE7_LOG.md:47`.
