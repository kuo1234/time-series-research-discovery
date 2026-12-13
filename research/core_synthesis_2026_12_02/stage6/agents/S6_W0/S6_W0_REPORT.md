# Stage 6 W0 Technical Report

**Date:** 2026-12-10
**Status:** W0 materials, implementation checks, cache inventory, and backbone
profiling are complete. Audit-requested W0 technical checks and a synthetic
650k-point memory profile passed. The S6-A3 scoring additions described below
have not been run on study materials. Independent Sonnet review is still
required before any real scoring or analysis.

## Scope

W0 prepared label-confirmed materials, implemented intervention builders and
technical checks, inventoried existing token caches, and measured encoding
runtime on two representative materials. The later S6-A2/A3 implementation
adds synthetic-tested W1 scoring/analysis, W1c material/scoring entry points,
S6-A3 W3 contracts, and descriptive W1 cross-backbone probes; no real
W1/W1c/W3 scoring or anomaly-detection evaluation has been run.

`Δ_Q`, `Δ_R`, `C_ctx`, halo, VUS, and other effect/outcome metrics remain
uncomputed on study materials. HYDRA was not run on study materials; VETime
inference was not run.

## Frozen materials

| Class | Groups | Selection |
|---|---:|---|
| UCR | 16 | P-REF UCR candidates, excluding the one E1-A overlap; fixed `[0,1740)` interval |
| MULTI | 24 | DEV source-family stratified sample (seed `20261213`), each with a label-confirmed clean 1,740-point interval |
| W3_EXTRA | 30 | Disjoint DEV source-family stratified sample (seed `20261214`) |

All 40 W1 UCR/MULTI intervals were label-confirmed clean. Labels were used only
for material selection and interval confirmation. The manifest contains 70
distinct groups and is frozen at SHA-256
`227132941d02606f758c1405ea9e5c3990c7caacb29447c510d859b956ad6179`.

Files:

- `materials/S6_material_manifest_v1.csv`
- `materials/S6_material_selection_audit.json`

The audit records input hashes for `e21_list.csv`
(`ec3acb127cc1356d0c3b803a7586ac37b26f5ba213a70cfd2f1dc6344b046ff0`),
`groups_v1.csv`
(`24bc7a86fbdbeb32b117414389cd330461086b15b5dc476abbf74c877620fa29`),
`p1_sequence_index.csv`
(`1775e765940fed311f252ee5221a6c4d9550c27b8224604942f2833a5f337aed`), and
`p5_training_lineage_exclusion_v1.csv`
(`50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142`).

## Probe implementation

`w1_probes.py` supplies construction-only helpers for:

- W1a Q×R arms, DF control, and equal-deletion control;
- W1b balanced context/local-waveform cells, fixed clean-fitted renderer,
  context masks, seam-quality checks, and short-support detector features;
- LEFT-k3 and DENOISE-k3 reference-grid builders.

`prepare_w1c_materials.py` freezes whole-sequence W1c event views and replay
assignments before scoring; `run_s6_w1c.py` scores those materials and attempts
an official HYDRA call when configured. `s6_scoring.py`, `s6_analysis.py`, and
`run_s6_w1.py` implement W1 token scoring, fixed scales, paired bootstrap
analysis, and routing. `s6_evaluation.py` defines the group-paired W3 metrics
and comparisons; `s6_w3_scoring.py` and `run_s6_w3.py` implement the S6-A3
zero-shot PCW-k3 and native PCW-x30/Matrix-Profile contracts, candidate
metrics, group comparisons, and official-default HYDRA call path.
`run_s6_w1_cross_backbones.py` implements descriptive W1a/W1b comparisons for
CLIP, DINOv1, two random-ViT seeds, and 24-dimensional raw tokens, with
representation-specific ε_M. These real-data entry points have not been run.

## S6-A3 implementation clarifications

- W3 contract 1 no longer uses the transductive common head. Visual methods
  share W240/stride-60 views, the fixed R=400 legal-reference rule, independent
  PCW-k3 fits, and Stage 4 P-only readout. Raw uses 1×15 tokens with 24 values
  per 16-point column and expands each column score over its 16-point support
  before overlap averaging.
- W3 contract 2 independently fits visual PCW-x30 states and uses P-only
  readout; raw uses STUMPY Matrix Profile (m=64). HYDRA is invoked with only
  the required window size and otherwise uses official constructor defaults.
- W1 cross-backbone outputs are explicitly descriptive and never contribute to
  the primary CLIP-PCW-k3 routing decision.
- W3 keeps chunked feature encoding and float16 memmap storage, validates
  feature banks in chunks, and closes each backbone mapping after scoring.
  The latest Stage 7 lab rule has no fixed CPU/GPU/RAM caps; avoiding
  interference and OOM is the constraint. The current lab SSH environment has
  23 GiB available RAM but no `nvidia-smi`/visible CUDA utility, and has active
  shared workloads. No lab memory profile or scoring was run; the entire W3
  comparison is assigned to kuo, where CUDA is available. Kuo uses its shared slot lock,
  `free -g` available-memory preflight, and established 0.08 GPU fraction.
  A synthetic 650k-point peak-RSS profile measured a 6.38 GiB process peak for
  chunked float16 feature-bank write/validation and PCW fit/transform (4.07 GiB
  bank; 118.58 GiB available before, 118.46 GiB after). The profile is
  `results/S6_W3_memory_profile_650k.json`; it does not measure STUMPY,
  HYDRA, VUS-PR, or study scoring. The 30 frozen W3 sequences require about
  57.34 GiB for six float16 visual banks plus raw banks; Kuo had 457 GiB free
  disk space at inspection.

## W0 technical checks

Remote GPU token-contract checks passed on all 40 W1 groups:

- query tokens were bitwise invariant to R at both Q levels;
- reference-bank tokens were bitwise invariant to Q at both R levels;
- actual encoded A-arm reference tokens were independently used to fit and
  hash PCW state for both normal and weak targets in all 40 groups (80 fit
  records; 22 references × 225 patches, feature dimension 896). These are
  technical fingerprints, not intervention scoring.

The following implementation fixtures also passed:

- W1b central patch-column pixel equality;
- outside-window sham leaves the rendered query unchanged;
- P-only/LMP readout and point-stitch parity.

The updated W0 runner also checks W1a Q0/Q1 target-region pixel equality for
all 40 groups (`PASS`), reports fixed-renderer clipping fractions as a
diagnostic only, and measures PCW state hashes from clean A-arm tokens. The
refreshed `results/S6_W0_real_checks.json` matches the frozen material manifest
and explicitly sets `effect_metrics_computed` to false.

The W1b seam-quality gate is a preregistered construction diagnostic, not an
effect result: 33 groups met the ACF applicability condition and 24 passed the
seam contract. Preserve this gate for W1: use the passing subset for the
primary analysis and the full applicable set as sensitivity, without
detector-dependent exclusions.

Results are in `results/S6_W0_cpu_checks.json` and
`results/S6_W0_real_checks.json`. Both reports explicitly mark effect metrics
as not computed.

## Existing cache inventory

The inventory found only layer-12 archives in the inspected caches; all
archives were readable and no exact layer-12 cache key matched a W1 material.

| Cache | Files | Bytes | Layers |
|---|---:|---:|---|
| `S4_MAIN/lab_remote/cache` | 531 | 44,735,581,260 | 12 only |
| `S5_P4/external/token_cache` | 130 | 21,510,350,600 | 12 only |

Total: 661 files, 66,245,931,860 bytes; malformed archives: 0; exact W1 hits:
0. Inventory: `results/S6_cache_inventory.json`.

## Backbone runtime profile

The final profile used 26 rendered windows from one UCR and one MULTI material
per backbone, batch size at most 8, one warmup and three timed trials. The
device was an NVIDIA GB10 (PyTorch `2.13.0+cu130`); host available memory at
start was 114 GiB and the per-process CUDA memory fraction was 0.08.

| Encoder | Input / patch output | Median seconds per image |
|---|---|---:|
| CLIP ViT-B/16-plus-240, layers 4/8/12 | 240 px; `[15,15,896]` per layer | 0.00613 |
| CLEAR-k3, CLIP last-block attention-only | 240 px; `[15,15,896]` | 0.00583 |
| Official DINOv1 ViT-B/16 | 240 px; 225 patch tokens × 768 | 0.00611 |
| Official DINOv2 ViT-B/14 sensitivity | 210 px; 225 patch tokens × 768 | 0.00468 |
| Random ViT-B/16-plus-240, seed `20261213` | 240 px; `[15,15,896]` | 0.00651 |
| Random ViT-B/16-plus-240, seed `20261214` | 240 px; `[15,15,896]` | 0.00606 |

Both DINO patch-grid checks passed. The first DINOv1 profile exposed that the
official intermediate-layer API included CLS; the profiler now removes CLS and
asserts patch-only geometry. A later audit also fixed the random-ViT cost
estimate key mapping. The saved final profile includes both corrections.

For compute planning only, the final measured rates imply approximately:

- W1: 6,000 CLIP windows — 0.61 minutes;
- W2-Q: 101,998 layer-4/8/12 CLIP windows — 10.43 minutes;
- W3_EXTRA: approximately 25,000 whole-sequence windows per backbone —
  DINOv1 2.55, DINOv2 sensitivity 1.95, random seed `20261213` 2.71,
  random seed `20261214` 2.53, and CLEAR-k3 2.43 minutes. CLIP at the measured
  0.00613 seconds/image is approximately 2.56 minutes.

These are encode-time extrapolations for resource planning only; they are not
model-quality or research-performance conclusions.

Official DINO checkpoint artifacts (kept in the remote Torch hub cache):

| Checkpoint | Bytes | SHA-256 |
|---|---:|---|
| DINOv1 ViT-B/16 | 343,242,485 | `bf34ad0f424b9029b593e8dc3ed553bf26e88bcba0d32bf3e62a6209cb64c85e` |
| DINOv2 ViT-B/14 | 346,378,731 | `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73` |

The official Hub sources were loaded from their `main` archives; those cached
archives do not include Git metadata, so commit revisions are unavailable in
the profile JSON. The checkpoint hashes and geometry checks are recorded in
`results/S6_backbone_profile.json`.

## HYDRA and VETime feasibility

- **HYDRA:** The official `thedatumorg/HYDRA` repository is Apache-2.0. Its
  univariate scoring path can serve as a separate baseline, and a thin adapter
  is provided. W1c/W3 now fail closed unless the official repository is
  configured and validated; only an exception after attempting that official
  call can be recorded as infeasible. The adapter supplies only the required
  `win_size=30` (the frozen event-window scale) and leaves other constructor
  options at official defaults. A synthetic 120-point smoke test against
  official revision `5f76abee37833eed0365c2da69f1afc2d22ef0ab` returned 120
  finite point scores. No study-material scoring was run.
- **VETime:** The public `yyyangcoder/VETime` code and Hugging Face checkpoints
  are Apache-2.0; checkpoint files total approximately 1.56 GB. Its interface
  does not directly accept W1a's controlled query/reference-bank intervention,
  so VETime was not downloaded or run in W0.

Sources: [HYDRA](https://github.com/thedatumorg/HYDRA),
[VETime code](https://github.com/yyyangcoder/VETime),
[VETime checkpoints](https://huggingface.co/yyyang0/VETime-checkpoints),
[DINOv1](https://github.com/facebookresearch/dino), and
[DINOv2](https://github.com/facebookresearch/dinov2).

## Audit disposition

| Finding | Handling |
|---|---|
| M-A | Added synthetic runner/connector coverage with real 22-reference, 225-patch, 896/768-dimensional shapes; added CPU/CUDA parity coverage for k3, x30, masks, invalid references, DENOISE, and W1c scoring. The complete remote S6 suite passed 54/54, including every CUDA-dependent case. |
| M-B | W1/W1c/cross runners use the shared kuo slot lock and `free -g` ≥20 GiB guard; launch helper uses detached execution. W1c/W3 require an existing official HYDRA clone before scoring. Official HYDRA revision `5f76abee…` passed a 120-point synthetic smoke test. |
| M-C | Complete W3 comparison is assigned to kuo. Chunked float16 memmaps, chunked validation, sequential map closure, and a 650k synthetic peak-RSS profile are retained. Lab was not used because its current SSH environment has no visible CUDA utility and shared GPU workloads were active. |
| M-D | Updated W0 checks passed remotely: 40 groups, normal/weak token-contract checks, Q0/Q1 target pixels, renderer clipping diagnostic, and 80 clean-A PCW state fingerprints. Refreshed JSON matches the frozen manifest. |
| M-E | PCW pass-to-pass comparison uses a measured maximum absolute delta with `1e-6` tolerance and records both hashes and per-component deltas. The fixed-state check hashes the actual state supplied to each intervention arm. |
| M-F | W3 LEFT and DENOISE are in the common PCW-k3 contract and are tested as such. |

Light findings: L1 fixed with actual per-arm state hashes and a negative test.
L2 remains a self-consistency readout fixture, not an independent Stage 4
oracle. L3 now records the full-segment σ used by intervention construction
and the query-window σ as diagnostic. L4's W1b gate still checks only the two
outer seam jumps and raw-patch kNN remains k=1/global-z; neither gate was
changed. L5 selection audit has 111 W1 MULTI-eligible groups (24 selected;
family quotas include 15 WSD, 3 SMD, 3 SVDB, and 1 each IOPS/MITDB/NAB) and
164 W3-eligible groups (30 selected); zero-quota families are documented in
`S6_material_selection_audit.json`. L6 gains synthetic CLIP anchor parity
between the primary and descriptive pipelines; comparing real CLIP scores is
deferred until reviewed scoring. L7's LEFT zero-reference leading windows
remain zero-valued and counted, so the leading-edge bias is disclosed in the
analysis contract. L8 records the two random-ViT seeds and within-group
averaging convention. L9's generic routing outcomes when Holm/sample gates
fail are documented in the analysis contract. L10 W1c material freezing is
still a separate pre-scoring step and has not been performed. L11 W3 will run
a bitwise CLEAR-disabled parity check on its selected host before encoding.
L12 removed the unused Stage 5 import path and replaced the fixed P5 boolean
with a no-P5-inputs description. L13 random-ViT primary metrics average the
two seed scores within group; seed-specific metric sensitivity remains
uncomputed. L14 W3 is descriptive, 1% candidate-budget recall is primary,
other budgets/metrics are sensitivities without multiplicity adjustment,
`win_size=30` is documented, and VUS-PR/W1c repeated-PCW runtime remains
unmeasured because no study scoring was run.
The optional 650k synthetic STUMPY experiment was stopped after sustained CPU
use to avoid burdening the shared host; the final memory profile excludes
Matrix Profile, whose runtime remains unmeasured.

## Compute ledger and verification

Remote GPU work used `ssh -o BatchMode=yes kuo`, the prescribed
`~/vlm4ts_phase_r/venv/bin/python3`, and a shared GPU slot lock. Slot 0 remained
owned by S5_P5; W0 used slot 1 and released it. `free -g` showed at least
113 GiB available during W0 checks and 118.58 GiB before the synthetic memory
profile. The cumulative Stage 6 ledger contains 3,968 S6_W0 records covering
26,032 encoded-image forwards; all records are marked `ok`. No W1/W1c/W3 study
scores or outcomes were computed.

Verification:

- Updated remote W0 technical checks: `PASS_W0_TECHNICAL_CHECKS`; token
  independence and Q0/Q1 target pixels passed for all 40 groups; 80 measured
  clean-A PCW state hashes; `effect_metrics_computed=false`.
- Synthetic 650k W3 memory profile: `PASS_SYNTHETIC_RESOURCE_PROFILE`,
  `process_peak_rss_gib=6.3771`, `feature_bank_gib=4.0671`.
- Official HYDRA synthetic smoke: passed with output shape `[120]`, all finite.
- Current local S6 synthetic suite: 43 passed, 11 PyTorch/CUDA-dependent tests
  skipped because this local environment lacks PyTorch.
- Complete remote S6 synthetic/CUDA suite: 54/54 passed; remote Python
  compilation passed.
- Local Python compilation and `git diff --check` passed. Real W1/W1c/W3 study
  scoring and W1c study-material freezing were not run.
- No commit or push was made. Existing Stage 5 and Stage 7 work was preserved.

## Review gate

The S6-A3 implementation is ready for independent, read-only Sonnet review.
No Sonnet review has been performed yet. In particular, review the raw
24-dimensional feature operationalization, the Matrix-Profile-to-point
overlap readout, official-default HYDRA path, lab resource guards, and the new
descriptive W1 cross-backbone pipeline against the frozen plan. Do not start
W1/W1c/W3 outcome scoring or downstream mechanism analysis until Sonnet
returns `READY_TO_RUN`.
