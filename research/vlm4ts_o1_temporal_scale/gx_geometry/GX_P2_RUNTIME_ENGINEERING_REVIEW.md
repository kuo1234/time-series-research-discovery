# GX final engineering correction and host CPU admission

Review task: [Issue35 comment6433785341](https://github.com/kuo1234/time-series-research-discovery/issues/35#issuecomment-6433785341). Parent `99ebc8c562eee8ab376be9ba2cd1c6065bca90a8`, 2026-10-27.

**CLAIM_IMMUTABILITY_FIXED / TARGET_CPU_FORMAT_ADMITTED / REAL_MODEL_NATIVE_PARITY_NOT_ASSESSED / RIGHTS_PENDING_3 / NO_PILOT_EXECUTED.**

## Implemented corrections

`runner.execute` no longer overwrites the consumed one-shot marker when output-directory creation fails. `safety.record_setup_failure` creates `<same-claim>.setup_failure.json` with **O_CREAT|O_EXCL, mode0600, fsync**, recording the original claim SHA and error type. The original claim path/bytes are never replaced, deleted or recycled. Regression injects mkdir failure, compares original bytes and digest, checks sidecar contents, and verifies both claim and sidecar collision refusal without changing either file. Test claims are temporary only.

Target CPU build/source admission now occurs inside `safety.admission`, **before claim consumption, subject/checkpoint reads or model construction**. Literal guessed build checks were removed from the post-claim runner. `runtime_profile.json` binds observed build strings to the actual host receipt SHA; a missing/failed/changed receipt, distribution mismatch, unexpected build or source RGB/tensor mismatch refuses execution. All pre-existing historical distribution expectations remain unchanged. No downcast or P0 arithmetic change.

## Actual intended-host outcome

On **kuo**, isolated `/tmp/gx-p2-cpu-admission.RXNaIDUg` received only public `draw_image.py` plus CPU verification code/profile. Upload SHA manifest was verified before execution. No existing private source tree, datasets, GT, image/token cache or checkpoint was opened.

An initial system-Python setup check stopped on absent `open_clip_torch` metadata **before importing Torch or rendering**. Its original BLOCKED receipt is preserved as `runtime_adapter/evidence/KUO_SYSTEM_PYTHON_SETUP_FAILURE.json`. The existing Phase R venv was identified via package metadata; no packages were installed or changed. Exactly one actual Torch/source-renderer admission was then executed with:

`/home/p76141495/vlm4ts_phase_r/venv/bin/python -m research.vlm4ts_o1_temporal_scale.gx_geometry.runtime_adapter.target_admission`

This used public source/synthetic fixtures, empty CUDA_VISIBLE_DEVICES, four CPU threads, offline flags and an outer120s TERM/KILL10 watchdog. Outcome: **CHECKPOINT_FREE_CPU_ADMISSION_PASS**.

| Check | Actual evidence |
|---|---|
| Host/profile | Linux/aarch64, Python3.12.3; all8 distribution versions exactly equal historical target |
| Torch build | `2.13.0+cu130` |
| CUDA build string | `13.0` (build metadata, not driver/device execution) |
| Actual PIL→ToTensor | float32 CHW3×240×240, RGB/255, max abs0; no resize/CLIP normalization |
| FULL/source parity | 8/8 synthetic cases: exact RGB bytes and actual tensor bytes equal |
| CUDA initialized | false before and after; initialization/torch.load/jit.load patched to refuse |
| Model/weights/subjects | 0 forwards, no model construction or checkpoint/data/GT reads |

Raw host receipt SHA256: `dda065c35ad254d3d36a553ac6dcd3a19723231b802586d176ef63d10f82f2df`. Per-case RGB/tensor digests are in `runtime_adapter/evidence/KUO_PHASE_R_CPU_ADMISSION.json`. Transfer metadata independently matches remote/local SHA for the success receipt, setup failure and executed-code manifest. Tested CPU function ASTs match final code; the new admission CLI matches its executed bytes. The receipt inspected the prior profile to discover build strings (`build_matches_existing_evidence=null`), then the current profile binds those observed strings; null is not a guessed build-match PASS.

This admits the target **CPU format/renderer/build path only**. Actual CLIP load, Torch native harmonic scoring on real features, GPU forwards, paired geometry effects and quality remain NOT_ASSESSED. No real pilot claim/grant exists from this task.

## Verification and frozen boundaries

Local GX regression: **116 passed, 1 skipped**. Local actual Torch test remains skipped because Torch/torchvision are absent locally; it is not the host CPU admission above. New tests cover immutable claim/sidecar collisions, host-receipt integrity/status, build mismatch before claim/private inputs, evidence-bound successful CPU proof and retained profile mismatch. Existing fixed-matrix synthetic engine still passes198/144/288 with source/adapter delta0; no new model run was used to produce this report.

The original offline seal, review, synthetic receipts and all H4/H5/provenance receipts/seals remain unchanged. The old offline seal describes historical `99ebc8c`; its runtime source hashes are superseded explicitly by **GX_P2_RUNTIME_ENGINEERING_SEAL.json** for this correction, not rewritten. Rights record stays unchanged: TS2+TS4 share one Yahoo source-terms assessment, NAB requires one data-source assessment; all3 owner-eligibility/forward fields remain pending. One truthful owner decision may cover both assessments and one bounded pilot, with attribution/noncommercial/restricted-access/no-redistribution conditions retained.

The next owner decision is a **single** label-free pilot at the newly pushed engineering SHA/seal:198 image attempts,144 logical pairs,≤288 SOURCE/ADAPTER native calls, shared900s + TERM/KILL10, exact existing subjects/checkpoint, no download/retry/GT, same independent permanent claim. Approval must also confirm actual Yahoo/NAB usage eligibility; this report does not assert it. PR36 remains Draft, Issue35 open, H5_NO_INCREMENT terminal. PAD_RIGHT remains4/28 supported times; future paired contrasts must use actual common-time support or NOT_COMPARABLE. COMPOSITE240 seams and FULL-only reversal do not identify a universal shape/rendering percentage split.
