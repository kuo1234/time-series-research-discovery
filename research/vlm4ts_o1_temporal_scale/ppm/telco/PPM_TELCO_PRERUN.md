# PPM TELCO — single confirmatory run, pre-run record (pushed BEFORE any TELCO label is read)

## Authorisation and status
- **Data**: provided by the owner on 2026-11-05 ("給你telco 請自行使用") as `TELCO_data.zip` and `TELCO_labels.zip`. Source is the
  IEEE DataPort "TELCO" release, CC BY 4.0. The release ships its own official time-ordered train/val/test split.
- **Reviewer deviation (disclosed)**: Reviewer 6660730641 asked for separate Reviewer and owner authorisation before a
  sealed confirmatory test. The owner has authorised use of the data. Following the earlier precedent ("authorise first,
  review together afterwards", 2026-11-03), this run goes ahead under owner authorisation. The Reviewer reviews the sealed
  design and the result together.
- **Label hygiene**: before this commit, `TELCO_labels.zip` was only listed by file name. No label value has been read,
  and no label file has been placed on kuo.
- **P0b**: label-free checks, kuo job 7c5b451a, `telco_p0b.json`.
  - SHA-256 of the data files: train 9a5df4ca…, val 3aae0efe…, test e3297444…
  - The test split runs 2021-05-01 to 2021-07-31 on a regular 5-min grid, with no NaN. That is T = 26,496 per KPI and
    438 windows at w240/s60. A third-party paper reports 25,143, but we use the official file as provided.
  - All 12 KPIs are ELIGIBLE: exact 8-gram fraction vs 2,027 read series is 0. The max affine fraction is 0.278 (TS10,
    a 65-level quantised signal; the threshold is 0.3, so this is disclosed as near-threshold).
  - Frozen-rule period: P = 288 for 11 KPIs and P = 285 for TS11 (estimator error kept frozen). Every series is
    phase-valid, so the phase-valid and all-eligible populations coincide.
  - Rendering: upstream preprocess.py on the TEST split as standalone series (no anomalies.csv).

## Frozen method (no change from Stage A, `run/ppm_stageA.py` @ 1181160)
- PPM: TOL = 2, k = 3, |i−j| > 3 exclusion, ACF rule lo = 16, hi = min(T/3, 1000), peak > 0.2.
- Fallback: APk3_ovl when no period is found (not triggered here).
- A0 tokens throughout. Everything downstream of the memory is upstream VLM4TS@0be0fc5.

## Arms (`telco_confirm.py`)
- **Vision**:
  - A0_M0 (upstream ViT4TS)
  - A0_APk3_ovl (window-kNN, overlap-excluded)
  - **A0_PPM**
  - A0_RANDk3_ovl (cardinality-matched random columns)
  - A0_PHWINk3_ovl (window-level phase)
- **Raw-value numerical comparator (Reviewer requirement)**: the same memory rule applied to raw segments of the
  renderer-standardised series instead of ViT tokens.
  - Segments are 16/32/48 points with stride 16 (P/M/L), compared by Euclidean distance / √k.
  - Same k3, same overlap exclusion, and the same phase admissibility.
  - Multi-scale columns are combined with a harmonic mean and the same (P+M+L)/3 fusion. The result is interpolated to
    240 columns, stitched and aligned identically.
  - Arms: RAW_APk3_ovl and RAW_PPM.
- **Conventional**: DIFF (|Δ| on MinMax), POLY and MatrixProfile (TSB-AD Optimal_Uni_algo_HP_dict).

## Evaluation
- Evaluated on the official TEST split only. Train and val are not used by any arm.
- Label parsing: `TELCO_labels_test.csv`, columns TS1..TS12 (case-insensitive), with value > 0 meaning anomalous.
  Row count must match the data, and timestamps too if a time column exists. Any mismatch stops the run as a technical
  failure, which can only be fixed by a disclosed amendment.
- Metric: VUS-PR = TSB-AD generate_curve(lab, s, find_length_rank(value, 1), 'opt', 250)[7], no smoothing. AP is secondary.
- Population: KPIs with at least one labelled test point (computed mechanically). Per-KPI event counts are reported.
- Inference: paired series-level mean difference, bootstrap 95 % CI (10,000 resamples, seed 20261106) and an exact
  two-sided sign-flip p-value. n ≤ 12 from a single operator, so the claim scope is TELCO family, series level.

## Decision labels (fixed now)
- **Primary: A0_PPM − A0_APk3_ovl (VUS-PR)**
  - `PPM_INCREMENT_SUPPORTED_TELCO`: CI lower bound > 0.
  - `PPM_INCREMENT_HARM_TELCO`: CI upper bound < 0.
  - Otherwise `PPM_INCREMENT_POSITIVE_INCONCLUSIVE` if the mean > 0, else `PPM_INCREMENT_NOT_SUPPORTED`.
- **Secondary, using the same CI rule**:
  - A0_PPM − RAW_PPM: `VISION_ADDS_BEYOND_RAW_PHASE` / `RAW_PHASE_BETTER` / inconclusive.
  - A0_PPM − A0_RANDk3_ovl: `PHASE_SPECIFIC_SUPPORTED` / `PHASE_WORSE_THAN_RANDOM` / inconclusive.
  - A0_PPM − A0_M0: `PPM_BEATS_UPSTREAM` / `PPM_BELOW_UPSTREAM` / inconclusive.
- **Descriptive only**: RAW_PPM − RAW_APk3_ovl, A0_APk3_ovl − RAW_APk3_ovl, and PPM vs MP / POLY / DIFF.

## Budget and stops
- Encode cap: 6,000. The expected count is 12 × 438 = 5,256.
- One run only. No re-run after labels are read, except for a technical failure that happens before any metric is
  computed. Such a failure must be disclosed.
- Negative or harmful outcomes are reported as is.
