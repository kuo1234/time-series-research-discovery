# Research progress & evidence index — updated 2026-10-27

> **CURRENT — 2026-10-27: ViT4TS / VLM4TS is the PRIMARY research direction (ACTIVE, provisional).** The repository integrates Issue [#20](https://github.com/kuo1234/time-series-research-discovery/issues/20) through PRs **#21, #28, #29, #36** into `main`, and work continues on ViT4TS normal-memory reliability, rendering/ROI geometry and transfer hypotheses to native industrial Image Anomaly Detection. **Experiment-specific STOP/REFRAME gates do not close the overall research problem.**
>
> **Primary research entry points:** [O1 research README](vlm4ts_o1_temporal_scale/README.md), [O1 technical / cross-domain review](vlm4ts_o1_temporal_scale/O1_TECHNICAL_REVIEW_2026-10-26.md), [GX real 3×3 memory-geometry pilot](vlm4ts_o1_temporal_scale/gx_geometry/GX_P2_MATCHED_MEMORY_SUMMARY.md). G1's A3 gain does not generalize to NAB; H5's 8+2 pilot failed its *prelabel mechanism criterion* and has no quality metrics; GX showed score/reference sensitivity without labels or evidence of detector improvement. S2 oracle corrections remain binding.
>
> **Update — 2026-11-02:** [PR #50](https://github.com/kuo1234/time-series-research-discovery/pull/50) (ViT4TS Stage 1 memory matching: MM-1/MM-2/MM-R/MM-D/RX_far) was merged as an archival exploratory record by owner decision. Entry point: [mm/README.md](vlm4ts_o1_temporal_scale/mm/README.md). Reviewer dispositions: `RXF_ACCEPTED_AS_EXPLORATORY_MECHANISM_STUDY / MM3_CONFIRM_BLOCKED_PENDING_DATA_CONTRACT`. All data is previously read, so these are not confirmation or novelty evidence. The Stage 2 stacked PRs #37–#49 are still open and are not covered by this merge.
>
> **Evidence discipline:** preserve existing immutable logs, model-result receipts, source SHA and once-only claims. A merge makes evidence available, **not** a quality or novelty certification, nor a license to rerun the identical pilot. Unexecuted ideas are still open hypotheses and may use other detectors or image datasets.
>
> Sections below retain the 2026-10-24 activity snapshot for traceability; use the live entry points above for the current direction.

> **Status index, not a scientific success declaration.** Historical research candidates, successful data/preflight checks, invalid protocols, blocked attempts, null results and STOP decisions are all retained. Merging these branches into `main` means **available for reproducible analysis and continuing research**, not `PASS`, method novelty, deployment readiness or authorization to rerun.

## Previous activity as of 2026-10-24 (historical snapshot)

**Active research triage:** [Umbrella #15](https://github.com/kuo1234/time-series-research-discovery/issues/15), with three independent proposal issues: [A #16 temporal relation scoring](https://github.com/kuo1234/time-series-research-discovery/issues/16), [B #17 selective second encoding](https://github.com/kuo1234/time-series-research-discovery/issues/17), and [C #18 normal-only trainable adapter/LoRA](https://github.com/kuo1234/time-series-research-discovery/issues/18). [Full source-backed self-review](next_direction/2026-10-24-research-options.md). **Frozen is not a future research constraint**. CPU-only research permitted first; no new GPU/CLIP/LoRA test has yet been authorized. The P2 STOP remains intact.

A new audit of P2 `metrics.json` shows **0/24 attack-labelled cases above normal-cal99 in every visual arm** despite ranking signal; calibration used only Q=20 normal windows. Operational alarm validity must be independently evaluated in future research, and the 48 known cases cannot be reused as unseen confirmation.

The earlier first-round / Round 2 / Round 3 shortlist tables in the root README and under `research/` are **historical dated proposals**. They do not override the verdicts below.

## Earlier merged research studies and their scoped outcomes

| PR (history now in main) | Related Issue | Research slice | Retained result | Disposition |
|---|---|---|---|---|
| [#7](https://github.com/kuo1234/time-series-research-discovery/pull/7) | — | Recent TSAD literature / shortlist | `NOT_PROVEN`, docs-only candidate discovery | Archival reference |
| [#2](https://github.com/kuo1234/time-series-research-discovery/pull/2) | [#1](https://github.com/kuo1234/time-series-research-discovery/issues/1) | DUET / Welch MSC | `G0_NO_COMPELLING_SIGNAL` | Stop this candidate |
| [#4](https://github.com/kuo1234/time-series-research-discovery/pull/4) | [#3](https://github.com/kuo1234/time-series-research-discovery/issues/3) | CvLoss residual heterogeneous coupling | `S0_NO_ACTIONABLE_DEPENDENCE` | Stop this candidate |
| [#10](https://github.com/kuo1234/time-series-research-discovery/pull/10) | [#8](https://github.com/kuo1234/time-series-research-discovery/issues/8) | IGAD spectral joint-sampler | `G0_STANDARD_SURROGATE_SUFFICIENT` | No G1 approved |
| [#11](https://github.com/kuo1234/time-series-research-discovery/pull/11) | [#9](https://github.com/kuo1234/time-series-research-discovery/issues/9) | VLM4TS relation proposal / reframe | `G0_PROTOCOL_INVALID`; H1/H2 `NOT_PROVEN`; dual-stage **design only** | Historical invalid evidence retained, no G1 |
| [#12](https://github.com/kuo1234/time-series-research-discovery/pull/12) | [#5](https://github.com/kuo1234/time-series-research-discovery/issues/5) | CANDI FPM contaminated sample selection | `CONTAMINATION_BUT_NO_MATERIAL_HARM` | Stop Stage 3 |
| [#14](https://github.com/kuo1234/time-series-research-discovery/pull/14) | [#13](https://github.com/kuo1234/time-series-research-discovery/issues/13) | Frozen CLIP two-channel joint image | P1c `BLOCKED`, P1d `INCONCLUSIVE`; attempt-1 `P2_PILOT_BLOCKED`; attempt-2 `P2_RECOVERY_STOP_UNPROMISING` | Park specific P2 joint representation; no third rerun |

### Frozen CLIP P2 concise evidence

- 48 balanced SWaT FIT101/LIT101 cases; 24 attack-labelled events and 24 clean normal samples, not deployment prevalence or certified relation-only anomaly labels.
- Frozen OpenAI ViT-B/16 `506` image-equivalents / `28` successful batched forwards on attempt-2; attempt-1 loader failure made `0` forwards. All reports and hashes are under `research/P2_attempt2_results.md`, `research/P2_tiny_pilot_execution.md` and `experiments/swat_p2_attempt2/`.
- AUROC/AP: I-full `.6033/.5674`; Joint `.6137/.5848`; I-half `.6727/.6019`; J-independent `.6085/.5781`; AR `.4010/.5324`; ARX `.4288/.5735`.
- Joint vs I-full **four gained/four lost** positive-vs-matched-normal event rankings; predeclared case-loss STOP triggered despite small better aggregate metrics. The source flag `quality_collapse` is a gate name, **not** statistical proof of collapsed aggregate AUROC.
- Image-equivalents Joint `102` vs I-full `202` including warmups; local sequential arm measurements Joint `.5242s` vs I-full `1.6976s` are **single fixed-order evidence**, not stable deployment speedup. Same measured GPU peak; time/order/context confounds acknowledged.
- The P2 score uses **panel-mean paired CLIP token embeddings**. It is **not** the original VLM4TS full-resolution multi-scale scorer, does not prove causal/time-lag sensitivity, and the attempted checkpoint loader uses GELU as recorded; registry QuickGELU parity is not established.

## Other historical candidate

[Issue #6](https://github.com/kuo1234/time-series-research-discovery/issues/6) planned budget-constrained online coarse-to-fine screening but **did not deliver a research PR or experimental verdict**. It is preserved as a **not-executed / not-planned-in-current-scope proposal**, not as a failed experiment. A future selective-encoding idea must use a fresh hypothesis and compare this prior plan.

## Repository hygiene

- Historical experiment namespaces and artifacts remain separate and immutable for audit.
- Raw Kaggle SWaT workbooks, original proprietary signal arrays, local checkpoint and generated model features were not introduced into this archive as source files.
- No post-STOP GPU sweep, new training, LoRA or additional model calls are authorized by these integration of completed research artifacts.
- **Current priority:** continue hypothesis/design work under [ViT4TS Issue #20](https://github.com/kuo1234/time-series-research-discovery/issues/20) in a new independent branch/PR. [Issue #15](https://github.com/kuo1234/time-series-research-discovery/issues/15) remains an alternative research umbrella, not the current primary roadmap. Do not append new scored attempts to the earlier P2 experiment.
