# PPM external-confirmation P0: documents and public metadata only (Reviewer PR #62 comment 6660730641, Q3)

Scope of this step: desk review only. No dataset download, no label access, no encodes. Sources read:
- the ESA-ADB paper (arXiv 2406.17826, 87 pp., text extracted locally);
- the `esa/anomaly-dataset` and `kplabs-pl/ESA-ADB` READMEs;
- the Zenodo API record 12528696 (metadata only);
- public pages and papers about TELCO (IEEE DataPort record, TNSM 2023 / DC-VAE papers, arXiv 2604.27172 / 2605.00482).

Project exposure: a search of the project memory and repo found no prior use of ESA-AD/ESA-ADB or TELCO.

## 1. ESA-ADB (Reviewer's first proposal): P0 verdict `NOT_ELIGIBLE_FOR_UNCHANGED_PPM` (desk evidence)
Facts below are from the paper (Table 1, the Methods and Data availability sections) and the Zenodo record.

| Item | Mission1 | Mission2 | Relevance to unchanged PPM |
|---|---|---|---|
| Channels (target / non-target) | 76 (58/18) | 100 (47/53) | univariate per channel is possible |
| Data points | 774.9 M | 776.7 M | about 10 M / 7.8 M per channel |
| Sampling | irregular, varying rates; dominant 1/30 Hz | irregular; dominant 0.056 Hz | needs resampling (official prep: zero-order hold) |
| Official split | first half train, second half test (84 months test) | 21 months test | test alone is about 7.4 M / 3.1 M points per channel |
| Annotated events | 200 (118 anomalies, 78 rare nominal events) | 644 (31 anomalies, 613 rare nominal) | official pipeline treats rare nominal events as anomalies |
| Point / subsequence | 12 / 184 | 0 / 644 | PPM's demonstrated gain (Yahoo point anomalies) is almost absent here |
| Periodicity | not stated | "no obvious periodicity" (paper) | no period means PPM falls back to APk3_ovl, so the primary contrast PPM − APk3_ovl is mostly identically 0 |
| Official metrics | binary detections, time-domain; VUS explicitly rejected as too costly | same | VUS-PR would be our metric, not the benchmark's |
| License | CC BY 3.0 IGO (data), MIT (code) | | OK; Zenodo API license field is empty, paper states it |

Blocking issues for an unchanged-PPM confirmation:
1. **Compute and memory scale.** At w240/s60, one Mission1 test channel has about 122,700 windows and Mission2 about
   51,500. PPM's all-pairs window memory is O(N²): about 1.5e10 window pairs per channel, or about 7.6e14 patch
   similarities per scale. Even the lightweight subsets (M1 channels 41–46, M2 channels 18–28) need about 0.74 M and
   0.57 M encodes. The method cannot run unchanged without a segmenting contract. A segmenting contract changes the
   memory context, so it is a method or protocol adaptation, and the Reviewer's own rule calls for stopping in that case.
2. **Target mismatch.** There are 12 point anomalies in 844 events. Mission2 lacks clear periodicity, and 690/844 events
   are rare nominal events. The phase increment would mostly go untested.
3. **Metric semantics.** The benchmark rejects threshold-free VUS and uses time-domain binary metrics. Scoring VUS-PR on
   resampled channels departs from the benchmark's semantics.

ESA-ADB is a genuinely external and well-documented source. We recommend it as a **future target for a separately
designed long-series ViT4TS variant**, not as the confirmation set for frozen PPM. No download is requested.

## 2. Alternative recommendation: TELCO (mobile ISP KPIs) — P0 verdict `CANDIDATE_PENDING_P0b`
Public facts:
- Released with DC-VAE (García González et al., IEEE TNSM 2023, doi 10.1109/TNSM.2023.3340146).
- Distributed on IEEE DataPort ("TELCO") under CC BY 4.0, as CSV: a timestamp column plus 12 univariate KPI columns.
- 5-minute granularity, 2021-01-01 to 2021-07-31. Per-series anomalous events were labelled by the operator's NOC experts.
- There is an official time-ordered train/val/test split. A third-party paper (arXiv 2604.27172) reports 25,143 test
  timestamps per series, 3,001 anomalous test labels (about 1 %), and 1–35 events per KPI (143 events in total).
- The ESA-ADB paper cites TELCO as a related dataset with per-channel annotations.

Fit with frozen PPM:
- **Compute**: the test split gives 416 windows per series, comparable to the ELB series in Stage A. That is about
  5,000 encodes for 12 series, roughly 35 min on kuo, with no segmenting or method change. The full 7 months would be
  about 1,014 windows per series and is still feasible.
- **Periodicity**: mobile-ISP KPIs at 5 min should have a daily period of 288. That is the regime where PPM was strongest
  (NAB Art, P=288). This is an expectation only and must be verified label-free in P0b.
- **Source**: telecom KPIs from one operator. This is a new source family relative to Yahoo, NAB, NASA, SMD, UCR, WSD and
  TSB-AD as far as we know; P0b must check the lineage.
- **Weaknesses**:
  - Only 12 series, all from one operator, which forms a single cluster. Claims stay at TELCO-family, series-level transfer.
  - Some KPIs have a single event, so per-series VUS is noisy.
  - Download may need an IEEE DataPort account. Accepting its terms is the owner's act, not the agent's.

## 3. Others
- **AIOps-2018 KPI**: secondary only. It probably shares lineage with TSB-AD `IOPS`, which is already read. It needs a
  lineage and hash audit before any consideration, as the Reviewer noted.
- **Reserved 720 SMD channels, Yahoo A1/A2, SMAP/MSL, UCR/WSD, TSB-AD-U**: not fresh external confirmation. We agree
  with the Reviewer.

## 4. Requested next decision (owner + Reviewer)
P0b for TELCO, with these steps and limits:
1. The owner obtains the IEEE DataPort file, or authorises the download.
2. A **label-free** audit only:
   - file hashes;
   - length, gaps and timestamp regularity;
   - ACF period per KPI under the frozen rule;
   - a duplicate/lineage check against read series;
   - the split boundaries.
   No label columns are opened.
3. If eligible, a sealed confirmation pre-run fixed **before label access**:
   - Primary contrast: PPM − APk3_ovl on the official test split.
   - Comparators: A0, raw-value numerical phase kNN, DIFF, POLY.
   - Report phase-valid and all-eligible populations separately.
   - Use series bootstrap with the single-source caveat.
   - Fix the decision labels, the compute cap, and the early-stop rule in advance.
