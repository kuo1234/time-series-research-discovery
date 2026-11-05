# PPM TELCO — Addendum 1 (append-only, docs-only; responds to Reviewer audit 6663102912)

The following are unchanged: `PPM_TELCO_PRERUN.md`, `telco_confirm.py`, `telco_p0b.*`, `PPM_TELCO_RESULT.md`, `results/*`,
and every sealed label. This addendum ran no labels, no encodes, no GPU and no new data. The only computation is a
label-free check of the owner-provided data files plus arithmetic.

## (a) P0b completeness and authorisation limits
- **Authorisation**: the confirmatory run was owner-authorised. The separate Reviewer approval for the confirm run was
  **not obtained**, and this run is not relabelled as Reviewer-authorised.
- **P0b gaps named by the Reviewer**: `telco_p0b.py` did not check split chronology or cross-split duplication, and did not
  count admissible phase references. Both were filled afterwards, still label-free, in `telco_p0b_gapfill.json`:
  - Chronology: train ends 2021-03-31 23:55, val runs 04-01 00:00 to 04-30 23:55, test starts 05-01 00:00. The splits are
    contiguous and monotonic, with 0 duplicate timestamps, 0 timestamp overlap between splits, and 0 test rows identical
    to any train or val row.
  - Phase geometry on the test split (N=438):
    - P=288: PPM keeps **1.39 %** of the unrestricted candidates, and **79.1 %** of window pairs have no admissible column.
    - P=285: 1.77 % kept, 73.5 % of pairs empty.
    - TELCO is therefore in the extreme sparse-reference regime.
  - These checks were done **after** the run. They are not a pre-run P0b pass, and the original P0b stays "incomplete as sealed".
- **Not independently verified**: remote job logs and the absence of earlier label access, beyond the git chronology.
  Label files were listed by name only before `27a4668`.

## (b) Primary vs secondary, and source dependence
- **Primary** (pre-registered): PPM − APk3_ovl = −0.0164 [−0.0599, 0.0204], exact sign-flip p = 0.484.
  - Leave-one-KPI-out means are all negative, from −0.0241 to −0.0012. This matches the Reviewer's recomputation.
  - It is a **failure to confirm**, not proof of harm or of equivalence.
  - The median (+0.013) is not the pre-registered estimand.
- **APk3_ovl − A0 (+0.2874, 12/12)** was a pre-registered **comparator / secondary** outcome. It is not a primary
  confirmation of a novel method, and overlap-excluded kNN is prior art.
- **Dependence**: all 12 KPIs come from one operator and are likely correlated. The bootstrap CIs and sign-flip p-values
  are conditional summaries within that source, not uncertainty over new operators. The claim scope is
  **TELCO within-source transfer**.

## (c) Raw-baseline qualification
The sealed label `VISION_ADDS_BEYOND_RAW_PHASE` stays as is. Its narrative interpretation becomes
**`VISION_PIPELINE_BEATS_TESTED_RAW_PHASE_BASELINE`**. The raw and vision arms differ in four ways:
- feature (raw segment vs CLIP token);
- distance (Euclidean/√k vs 0.5·(1−cos));
- spatial readout (no rows vs a 15×15 grid with top-25 % row aggregation);
- multi-scale implementation.

So +0.212 is a pipeline-level comparison against this particular raw implementation. It is not causal evidence that CLIP
tokens carry event information missing from the waveform, and not evidence that ViT beats tuned raw methods in general.

## (d) Per-KPI worst cases (primary, VUS-PR)
- TS11: −0.183. This is the only KPI where the frozen estimator gave P=285 rather than 288.
- TS3: −0.131.
- TS5: −0.075.
- TS4: −0.022.
- The other 8 KPIs range from +0.008 to +0.068.
- Excluding TS11 is **not** a valid analysis. It is reported here only as the per-KPI context the Reviewer asked for.

## (e) Source and analysis-semantics disclosures
- The data are owner-provided TELCO files from IEEE DataPort, DOI 10.21227/SKPG-0539, CC BY 4.0, with the release's own
  train/val/test files. The test length is 26,496 (third-party papers report 25,143).
- The analysis is **offline and transductive**: the ACF period and the reference memory come from the full test split,
  which can contain anomalies. This is not a streaming or causal alerting validation.
- Evaluation uses per-KPI point labels with VUS-PR (TSB-AD), not the TELCO authors' affiliation or event metrics.
- The baseline claims apply only to the MP/POLY/DIFF implementations and hyperparameters used (TSB-AD
  Optimal_Uni_algo_HP_dict). There is no official TELCO benchmark comparability and no SOTA claim.
