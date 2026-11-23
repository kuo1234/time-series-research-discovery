# TSAD next-round source eligibility and independent confirmation audit

**Scope:** read-only repository and primary-source metadata audit for a future preregistered confirmation. No dataset files were downloaded or opened; no test labels, label-derived counts, embeddings, model outputs, or experiments were accessed. Repository audited at `ce7dcf7d6e0db49046c9017b7fe96bf8005e01f9` (`codex/tsad-next-round-71-75`).

## Decision

**No candidate is currently cleared as an independent confirm source.** The prior paper11/Yahoo/NAB/NASA/UCR/WSD/TELCO/SMD exposure restriction is binding; the repository also rules out Exathlon and SKAB for this round. A possible new source requires its own source/rights/overlap/label-sequestering gate before method freeze.

For future exploration, PSM/eBay is only a **conditional metadata candidate**, not eligible yet: this repo contains repeated literature/design mentions, the primary repo states that sample data are CC BY 4.0, but no independent machine/source clustering or exact-byte overlap audit has been done. CESNET-TimeSeries24 is source-new and openly licensed but supplies no event ground truth in its released product, so it cannot confirm anomaly detection quality without a separately authorized and preregistered unsupervised/forecasting estimand. The 2026 successor is not an independent source because it extends the same CESNET3 collection.

## Exposure audit

| Family/source | Repository evidence | Eligibility disposition |
|---|---|---|
| Paper11 / Yahoo / NAB / NASA MSL+SMAP / UCR / WSD / TELCO / SMD | User explicitly bars their prior label use as new confirmation. Project status and E-ENC records also document broad prior read/scoring of Yahoo, NAB, MSL/SMAP, SMD and TSB-AD-U X/Z families. | **Exclude.** A different row, seed, channel, or subset does not restore family-level independence. |
| Exathlon | `research/vlm4ts_o1_temporal_scale/e_enc/E_ENC_RESULT.md` says Z was used once and includes Exathlon (30 TSB-AD-U files); `MMR_RECONCILIATION.md` records the family as read. A subsequent exact-duplicate audit reports 30 files but 16 unique contents (6 duplicate groups). Earlier metadata-only mentions do not change that later label-bearing evaluation. | **Exclude entire Exathlon family** from a fresh confirm. A different trace from the same source should not be relabeled independent confirmation. |
| SKAB | `MG2_SOURCE_ELIGIBILITY_AUDIT.md` disclosed prior full signal+label exposure for `valve1/1.csv` in another project; it was excluded. `MG2_INGEST_RESULT_ERRATUM_1.md` corrects the ingest description: label text was parsed/copied into quarantine, though not analyzed. `MG2_INGEST_RESULT.md` concludes `SKAB_NOT_SUITABLE`: 33 candidate files reduce to three date clusters and at most 4–6 continuous recording blocks; precision gate failed. | **Exclude SKAB family.** Neither 33 CSV names nor windows are independent n. Do not reuse the quarantined labels or the exposed valve segment. |
| SWaT | Earlier project has a selected Kaggle A1 set and 48 event/normal cases were read; source audit says those cases are seen. | **Exploratory only**, not fresh confirmation. Other SWaT releases remain same source/testbed family absent a compelling independent acquisition design. |
| PSM / eBay | Repo mentions PSM in research notes and surveys (e.g. `research/tsad-2026-10-22/foundation_models.md`, `multivariate_methods.md`, `mllm4ts_read_notes.md`) but this audit found no repo evidence of scoring its raw data. Official source is eBay RANSynCoders. | **Conditional; not cleared.** Mentions alone are not proof of label exposure, but the family is heavily published and could have appeared in pretrained data. The official README states the sample data are CC BY 4.0; source-group metadata and the precise scope of the sample license still require verification. Require exact-history/file scan, per-source mapping, checksum dedup and a clear distinction between the data license and any third-party/privacy obligations before considering it. |
| CESNET-TimeSeries24 | No project raw-data/label use located. Primary Scientific Data paper describes 40 weeks of CESNET3 traffic and Zenodo distribution; release contains time series for IPs, subnets and institutions at 10m/1h/1d. It is a new source relative to the listed TSAD families. | **Not an AD confirm set as released:** paper/release is oriented to forecasting and does not provide ground-truth anomaly labels. Potential source for a preregistered forecasting/anomaly-proxy question only if that question is changed before access. 275k IPs are not 275k independent sources; entities share one ISP and calendar window. |
| CESNET-TimeSeries26 | Newer successor collection has overlapping CESNET3 source and capture window with TS24. | **Not source-independent from TS24.** It could support later-time generalization, not independent source replication. |

## Source candidates checked

### 1. Exathlon — strong data semantics, failed holdout status

Primary benchmark repository: [exathlonbenchmark/exathlon](https://github.com/exathlonbenchmark/exathlon). The authors describe 93 traces from repeated executions of 10 Spark streaming applications on one 4-node cluster, 59 undisturbed and 34 disturbed, with injected events and root-cause/effect interval annotations. The dataset is labeled CC BY-NC-SA 4.0. The official paper reports the same design and source. These are useful labels for event-level TSAD but not a new confirmation after E-ENC has already evaluated Exathlon family files. Even prospectively, the experiment has one cluster, one application/workload ecosystem and repeated runs; the apparent trace count overstates independent source replication. Treat individual-run holdout as within-source generalization only.

Sources: [official repository and data license](https://github.com/exathlonbenchmark/exathlon), [Exathlon dataset documentation](https://github.com/exathlonbenchmark/exathlon/wiki/Dataset), [original PVLDB paper](https://people.csail.mit.edu/tatbul/publications/exathlon_vldb21.pdf).

### 2. PSM — only conditional candidate

Primary source: [eBay RANSynCoders data repository](https://github.com/eBay/RANSynCoders/tree/main/data). PSM is commonly described as 25/26-dimensional pooled server KPIs with train, test and test-label files; papers describe collection from multiple eBay application server nodes over roughly 21 weeks. This gives a potentially useful public multivariate benchmark, but independent unit count, labels-by-machine mapping, exact source lineage and third-party/privacy constraints must be verified from the upstream record itself. The repository's citation-only mentions do not prove raw-label exposure, yet the method family has extensive public benchmark exposure. Do not call it “unseen” without an owner/project history and artifact hash audit. The public sample-data license is a positive eligibility signal, but verify it applies to every file/version and intended reuse.

Sources: [official eBay repo and data-license statement](https://github.com/eBay/RANSynCoders), [official data path](https://github.com/eBay/RANSynCoders/tree/main/data).

### 3. CESNET-TimeSeries24 — legal/source-clean, no released anomaly labels

The primary article describes a 40-week CESNET3 network collection with 275,124 IP series, plus institution/subnet aggregates; files are distributed via [Zenodo record 13382427](https://zenodo.org/records/13382427). The article is open under CC BY 4.0 and reports anonymization/ethics review. Granular entities support potential within-source, time-blocked forecasting or unsupervised drift research. However, no anomaly event labels are part of the documented release, and the entities share the same network, collection process and time period. Thus it does not satisfy a conventional labeled TSAD confirmation contract or cross-source replication. Data volume is also large; a small entity sample should be justified by a label-blind rule and downloaded only after a separate budget/data gate.

Sources: [original Scientific Data article](https://www.nature.com/articles/s41597-025-04603-x), [official data portal](https://cesnet.github.io/cesnet-tszoo/cesnet_timeseries24/), [Zenodo record](https://zenodo.org/records/13382427).

## Eligibility criteria before any future label access

1. **Provenance and rights:** identify original provider, immutable version/commit/DOI, applicable data-specific terms, file inventory, redistribution restrictions and approved use. Software license is not presumed to license data.
2. **Exposure and lineage:** scan this repository, adjacent user-owned projects/archives, prior runs, and available local caches for names, hashes and transformed copies. Record researcher exposure separately from literature/model exposure. Require cryptographic duplicate checks after authorized label-blind acquisition; exact and near-duplicate source records collapse to one lineage group.
3. **Independent unit:** define the physical source and dependence cluster before labels. A file, window, channel, IP, machine, repeated run or day is not automatically independent. Report both the number of series and defensible source/session clusters. Shared facility, instrument, job, network, injection campaign or continuous capture should cluster together where appropriate.
4. **Label quality and alignment:** confirm the GT contract (point, interval, root cause vs effect, affected entity/channel), timestamp/cadence, missingness, complete evaluation support, known exclusions and label provenance. Never substitute anomaly injection intervals for affected-channel or causal labels.
5. **Split and preregistration:** freeze source/run IDs and any fit/dev/calibration/test split using metadata only. Reserve entire source clusters where possible; choose detector, baseline, score aggregation, window scale and metrics before opening confirm labels/scores. Any label-accessed metadata/summary counts as exposure and must be recorded.
6. **Claim boundary:** describe a single-site benchmark as within-source held-out evidence. For claims of source-general performance, require multiple defensible source clusters and source-level uncertainty; report underpowered evidence as inconclusive.

## Model-pretraining caveat

A new investigator-side dataset can be held out from this repo's experiments, but public telemetry labels cannot be guaranteed absent from an opaque pretrained model's training corpus. Data availability predates modern foundation models, and vendors rarely provide row-level training provenance. No public-source procedure can prove absence of pretraining. Freeze model/checkpoint hashes and inference settings, disclose known corpus provenance and uncertainty, avoid claims of “never seen by the model,” and emphasize comparisons using the same frozen model plus non-pretrained controls. A genuinely model-unseen confirmation requires a private/embargoed future collection or a checkpoint with auditable training lineage.

## Practical recommendation

Keep the next method question exploratory until a fresh source gate passes. Do not promote Exathlon, SKAB, UCR/WSD, or any previously read benchmark split into confirmatory status. If pursuing public data, first audit PSM upstream rights/history without retrieving its labels; otherwise identify an original new source with provider-approved access. If the intended #71/#74 result only concerns shallow/deep complementarity or temporal resolution, a new dataset with adequate time-indexed labels and sufficient independent source clusters must be selected by a label-blind rule before any score run. If no such source clears provenance and clustering, report `CONFIRM_BLOCKED_NO_UNSEEN_SOURCE` rather than using a convenient known benchmark.

## Root clarification after subsequent review

The wording above that the user explicitly bars named dataset families is too
strong. The user's actual instructions require avoiding repeated failures and
strictly distinguishing exploration from independent confirmation. Family-level
exclusion is this research protocol's conservative choice, not a quotation of a
user prohibition. Previously exposed sources remain usable for clearly labeled
exploration and fair baseline checks. A limited within-source heldout claim need
not demonstrate multiple independent physical sites or prove absence from all
pretraining data; it must instead state its actual independence unit and exposure
limits. The PSM follow-up agent hit a service usage limit before completing the
source gate. No source clearance or new label access is claimed.
