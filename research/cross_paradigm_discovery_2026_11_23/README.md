# Cross-Paradigm TSAD Discovery Lab

> **SHARED DRAFT / EXPLORATORY / NOT A METHOD CLAIM**
>
> Owner task: [Issue #89](https://github.com/kuo1234/time-series-research-discovery/issues/89). Base: `main` after merging PR #76/#77/#78/#80/#81/#82/#83/#85.
>
> 本目錄是共用的研究工作區，不代表任何候選已具備論文原創性、經外部確認或可部署。

## Objective

從時序、訊號處理、Few-Shot／FSOD、連續時間模型、因果/不變性、wavelet/time-frequency 等跨範式研究中，辨識 TSAD 的**尚未解決失效機制**與可測試的新資訊。研究問題、候選模型與驗證路線允許依閱讀/反例調整，但**必須回到具體的 ViT4TS 組件改進**；其他範式只作為改善 ViT4TS 的技術來源，不另開全新 TSAD 主線。

## Existing evidence is a constraint, not a universal stop

- PR #76/#77/#78/#80/#81/#82/#83/#85 的原始紀錄現位於 `main` 的獨立 `research/` 目錄。請回溯原始協定、分數與限制，避免只複述結論。
- [#88](https://github.com/kuo1234/time-series-research-discovery/issues/88) / [Draft PR #87](https://github.com/kuo1234/time-series-research-discovery/pull/87) 做證據勘誤與論文素材稽核；**它們不在本分支修改**。
- 局部異常資訊讀出、渲染/patch 時間尺度、簡單 numeric baseline、標籤與評估器敏感性、Domain/generalization 是高價值已知缺口，但不是完整的候選範圍。

> **OWNER SCOPE CORRECTION — 2026-11-23: ViT4TS OPTIMIZATION FIRST.**
>
> The scientific target of [Issue #89](https://github.com/kuo1234/time-series-research-discovery/issues/89) is a **credible, scoped improvement of ViT4TS**, not an independently novel TSAD architecture. FSOD/few-shot, wavelets, LNN, causal/context, and other papers are mechanism sources for improving ViT4TS. A known primitive can be adapted if its integration yields a verified ViT4TS gain and the contribution is attributed honestly. A single event family/benchmark gain can justify further research; universal wins or global novelty are not prerequisites. The first-round cards and prior-art rejections below remain *historical* and are not blanket negative tests of ViT4TS-specific adaptations.
>
> **Next gate**: inspect the original ViT4TS components and the scoped prior results; produce a component-level optimization shortlist (failure → proposed ViT4TS change → differential mechanism → smallest paired test → relevant simple controls) and select a high-information pilot. **Do not default to hunting irregular/causal datasets**. Continue on this shared Draft PR; do not overwrite sealed/historical work. [Full corrected scope in Issue #89](https://github.com/kuo1234/time-series-research-discovery/issues/89).

## Current study map

- [Public prior-art index](literature/public_prior_art.md)：首輪直接先例與閱讀深度。Broad few-shot support/query, wavelet/time-frequency TSAD, causal-mechanism residual, and irregular-time continuous TSAD claims all have direct collisions.
- [Local library manifest](literature/local_library_manifest.csv)：959 local asset metadata rows, with relative paths, SHA-256, duplicate counts, and reading depth. The adjacent [reading log](literature/local_library_reading_log.csv) applies the 22 selectively reviewed PDFs to rebuilds. Rebuild using [the standard-library script](scripts/build_local_library_manifest.py); it auto-loads the adjacent log. The CSV exposes no absolute local root. PDFs are not bulk-parsed; archives are not extracted; collected `.py` samples are not executed.
- [Failure-mode × mechanism map](hypotheses/failure_mode_mechanism_map.md)：bounds carried forward from #88 and earlier repository results, plus remaining falsifiable questions.
- [Candidate adversarial review](reviews/candidate_adversarial_review.md)：independent challenge, identified missing direct priors, and resolved scope corrections.

### Candidate cards

- [Few-shot support/query reliability](hypotheses/few_shot_support_query.md) — `NO_GO_PRIOR_ART_SUBSUMED` for generic support/query matching, support-set reliability/reduction, and negative-transfer handling. A narrow label-free mismatch diagnostic is still unvalidated and is not a method candidate.
- [Causal structure under irregular sampling](hypotheses/causal_continuous_time.md) — `HYPOTHESIS_NEEDS_PRIOR_ART_AND_DATA_CHECK`. Generic causal-residual and continuous-time irregular TSAD are already occupied. Only a narrow question about logged benign context changes under irregular/missing observations remains; no suitable dataset has been established.
- [Native-scale detail scores for point anomalies in rendered TSAD](hypotheses/wavelet_frequency_candidate.md) — `HYPOTHESIS_NEEDS_TEST` only for a narrow rendered-image application question. Generic wavelet TSAD and causal raw-plus-Haar fusion are `PRIOR_ART_SUBSUMED`; a result that loses to simple numeric controls is `SIMPLE_BASELINE_SUBSUMED`.

### Current decision

- `METHOD_CANDIDATE_READY`: **none**.
- Experiments or model training performed for this issue: **none**.
- **Updated Owner priority (supersedes the first-round causal-data gate):** find a promising, concrete ViT4TS component change first, then select the data and paired pilot that can falsify its incremental mechanism. Causal/irregular dataset search is optional, not the compulsory next task. Numeric difference, local residuals, kNN and Matrix Profile are *interpretive controls* where relevant, not an across-all-tasks requirement for universal dominance. A ViT4TS-specific improvement can be a useful scoped adaptation without inventing the imported primitive.
- Issue #88 measurements and scope corrections remain constraints; they are not a universal NO-GO on other mechanisms. See the [evidence handoff in Issue #89](https://github.com/kuo1234/time-series-research-discovery/issues/89#issuecomment-7104674789).

### Second-round component shortlist — 2026-11-24

- Integrated shortlist and pilot choice: [COMPONENT_OPTIMIZATION_SHORTLIST.md](COMPONENT_OPTIMIZATION_SHORTLIST.md).
- Component notes: [phase-conditioned overlap stitch](hypotheses/vit4ts_rendering_optimization.md), [normal-reference eligibility](hypotheses/vit4ts_memory_scoring.md), and [predictive context-conditioned reference eligibility](hypotheses/vit4ts_context_scoring.md).
- Selected next pilot design: test the previously exploratory `FIXED` alignment repair × offline zero-phase smoother signal on an unexposed source, with `ORIG`/`FIXED` × causal/ZP arms and a lag-compensated causal control. **This is design only**; first verify source cleanliness without opening labels or scores. No new experiment or model run was performed.
- The first-round cards and their NO-GO/REFRAME results remain historical and unchanged. The current state is still `METHOD_CANDIDATE_READY: none`.

## Recommended working layout (extend when justified)

- `literature/` — indexed papers, reading depth, source provenance, prior-art collision.
- `hypotheses/` — failure-mode × mechanism map and separate candidate cards.
- `experiments/` — scoped protocols, scripts, manifests, results, reproducibility notes.
- `reviews/` — independent challenge, decision log, boundary-of-claim notes.

These directories are optional; do not create empty filler artifacts.

## Shared-PR collaboration contract

- All agents contribute to **this one shared Draft PR**; avoid PR proliferation.
- Fetch latest remote HEAD before every round; work in distinct paths where possible and integrate serially if touching this README.
- Append-only for sealed protocols, raw results, data hashes and historical negative results; never force-push or overwrite someone else's changes.
- Separate **SUPPORTED / EXPLORATORY / HYPOTHESIS / UNREAD / NOT_VERIFIED** explicitly.
- Do not adopt "stop all method work" as an Owner decision: analysis-only thesis is a fallback, not a mandatory pivot.
- Update Issue #89 with links, HEAD and actionable findings after each completed discovery round.

## First-round checkpoint — 2026-11-23

- `STATE: FIRST_PASS_PRIOR_ART_AND_CANDIDATE_CARDS`
- Shared Draft PR: [#90](https://github.com/kuo1234/time-series-research-discovery/pull/90); branch `research/cross-paradigm-discovery-2026-11-23`; base `main`.
- Local inventory: **959 assets**; metadata-only, no PDF/archive bulk ingestion. Selective first-page/abstract review is disclosed in each candidate card.
- Candidate decisions: generic few-shot mechanisms are prior-art-subsumed; a narrow causal/context test question remains unvalidated; no method candidate is ready.
- Latest integrated HEAD: the PR #90 branch tip; the Issue #89 handoff comment records this round's commit SHA.

## Current checkpoint — 2026-11-24

- `STATE: COMPONENT_OPTIMIZATION_SHORTLIST_COMPLETE / PILOT_DESIGNED_NOT_RUN`
- Selected quality-pilot design: alignment repair × offline zero-phase smoothing, gated on label-blind verification that a candidate source remains unexposed and has a complete evaluator contract.
- `METHOD_CANDIDATE_READY`: **none**. The selected pilot is a scoped integration question, not a novelty claim. No new model inference, training, or label access occurred.
- The user-supplied reference shelf received selective filename and first-page/abstract review only; no archive was extracted, and no broad PDF ingestion was run.

## Third-round deep reading — 2026-11-24

- Full research notes: [few-shot / memory](literature/deep_read_memory_fewshot.md), [wavelet / frequency](literature/deep_read_wavelet_time_frequency.md), [causal / context](literature/deep_read_context_causal.md), and the [pinned ViT4TS integration scout](literature/deep_read_broad_integration_scout.md). Reading depth is stated paper-by-paper; some local and direct TSAD references remain abstract-only or unread.
- Cross-line synthesis and candidate designs: [DEEP_READ_SYNTHESIS.md](literature/DEEP_READ_SYNTHESIS.md). It ranks time-ordered patch transport, amplitude-aware token geometry, overlapping-view block calibration, positive local score calibration, and data-gated memory/context candidates. The note records direct prior art and minimal falsification ladders; none is presented as novel or tested.
- The most specific new mechanism to screen after the current alignment × offline-smoothing pilot is a staged, time-ordered transport path over ViT4TS patch columns. The matched controls separate memory summary, position restriction, transport capacity, and temporal path. An exploratory follow-on combines path consistency across overlapping views with reference reliability, but is explicitly deferred until the component tests show separate value.
- `METHOD_CANDIDATE_READY`: **none**. No experiment, training, model inference, label access, or test was performed for this reading round. Archives remain unextracted. The manifest and 22-entry reading log remain the historical first-pass inventory; the deeper selected reads and access limits are recorded in the new literature notes.

## Fourth-round issue handoff — 2026-11-24

- Integrated record: [round 4 findings](ROUND4_INTEGRATED_FINDINGS_2026-11-24.md). The user has published the next task in [Issue #89](https://github.com/kuo1234/time-series-research-discovery/issues/89#issuecomment-7108495279); continue on the shared [Draft PR #90](https://github.com/kuo1234/time-series-research-discovery/pull/90), with no additional PR.
- Track A: `CONFIRM_SOURCE_UNAVAILABLE`; the alignment × offline-smoothing design remains gated and was not run.
- Track B: V1 is `INCONCLUSIVE`; the post-hoc V2 matcher probe is `ORDERED_MATCHING_SCOPED_NO_GO` for its tested configuration. The paired lag-band increment and no-harm gates failed, and foreground collision share was below the prewritten OT threshold, so no OT/path rung ran. See the [V2 amendment](experiments/track_b_ordered_matching_2026_11_24/v2/V2_POSTHOC_AMENDMENT.md) and [result](experiments/track_b_ordered_matching_2026_11_24/v2/V2_RESULT.md).
- Track C: `TRAINING_NOT_JUSTIFIED`; no CLIP, adapter, or LoRA training run occurred.
- New design hypothesis: test calibration-conditioned P/M/L scale disagreement with overlap-view support when an eligible labeled source is available. It remains a hypothesis; `METHOD_CANDIDATE_READY: none`.
- This round read two selected local PDFs and integrated pinned ViT4TS sources. The 959-item library remains selectively reviewed, not comprehensively read.

## Fifth-round frozen scale × view pilot — 2026-11-24

- Integrated result memo: [Round 5 result](experiments/track_b_scale_view_plugin_2026_11_24/ROUND5_RESULT_MEMO.md); independent challenge: [adversarial review](reviews/ROUND5_ADVERSARIAL_REVIEW.md); supplemental benign uncertainty report: [paired FAR/episode CIs](experiments/track_b_scale_view_plugin_2026_11_24/ROUND5_BENIGN_GUARD_CI_ADDENDUM.json), reproduced by [audit script](experiments/track_b_scale_view_plugin_2026_11_24/audit_round5_benign_cis.py). Continue on the existing open Draft PR #90; no new PR was opened.
- Phase 0 passed exact pinned source/checkpoint and normal-fixture parity: official P-only/LMP reconstructions matched exactly, per-view projection error stayed below `2.7e-7`, P/M/L token shapes matched, and the nine-view coverage map and common `[180,540)` four-view domain passed. The initial default-Python dependency failure is retained separately; the second attempt using the existing `clipts` environment passed.
- The frozen encoder produced 366 synthetic raw series and 366 finite `9×240×4` score arrays with aligned timestamp/view/phase keys. Evaluation used 30 paired test bases, 10,000 generator-stratified cluster-bootstrap resamples, and no benchmark data.
- **Decision: `SCALE_ONLY_EXPLAINS_GAIN`.** `S11` gained `+0.0616` macro AP over calibrated LMP (`95% CI [0.0312,0.0915]`) and beat the equal-cardinality random-support null by `+0.0629` (`[0.0316,0.0936]`), but it lost to `P_CAL` by `−0.2050` and to `P_RAW` by `−0.1988`. `S10` scale excess gained `+0.2074` over the same base and exceeded `S11` by `0.1458`; the simple mean reducer matched `S10`. The candidate therefore fails the ViT4TS improvement gate.
- The gain is heterogeneous: the candidate’s local-detail increment over calibrated LMP is near zero on AR2 and chirp, and `+0.1793` on the regime-switch generator, where it still trails P-only and scale-only. Relative benign guards passed their point-estimate margins, but medium AP uncertainty does not establish noninferiority; full-domain held-out normal FAR is approximately 4.3% despite 1% gate-calibration FAR. The within-timestamp phase-slot permutation is an exact symmetry diagnostic, not a phase-mismatch test.
- Benign FAR/episode point-estimate gates pass; all supplemental FAR CI upper bounds remain within the `+0.01` margin, but the phase-shift episode CI `[−0.200,+0.667]` crosses the `+0.5` margin, so that no-harm claim remains uncertain.
- No Phase 4 training or real-source confirmation is justified by this result. No eligible real-source gate has passed; any follow-up must be separately preregistered, directly challenge the P-only and scale-only controls, and use a true cross-phase mismatch control if phase alignment is claimed. `METHOD_CANDIDATE_READY: none`.

## Round 5 independent audit and interpretation erratum — 2026-11-24

- Independent deep audit: [ROUND5_INDEPENDENT_DEEP_AUDIT.md](reviews/ROUND5_INDEPENDENT_DEEP_AUDIT.md) (`AUDIT_PASS_WITH_QUALIFICATIONS`; reproducible replay: [audit_round5_deep.py](reviews/round5_deep_audit/audit_round5_deep.py)). The Reviewer accepted it (PR #90 review `6035013563`; Issue #89 comment `7127036442`: `ROUND5_STOP_CONFIRMED`).
- Read the fifth-round bullets above through the append-only [interpretation erratum E-R5-1](reviews/ROUND5_INTERPRETATION_ERRATUM_E_R5_1.md). The stored decision `SCALE_ONLY_EXPLAINS_GAIN` is unchanged and annotated `S10_MEAN_REDUCER_EQUIVALENT`; `S10` remains below P-only; the operational factorial contrast is not a scale × view interaction; spike4 carries whole-series detrend/min–max feedback; phase-specific correspondence is unidentified; calibration FAR should be compared within the same domain (held-out primary 2.39% vs 1.00%).
- Sealed Round 5 protocol, amendments A1–A8, runner, raw scores, manifests, result JSON/metrics, result memo, and adversarial review are unchanged. `METHOD_CANDIDATE_READY: none`; Phase 4 stays closed; no Round 6 is authorized.
