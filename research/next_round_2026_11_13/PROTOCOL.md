# Next-round TSAD research: staged protocol

Date: 2026-11-13 (Asia/Taipei). Status: Gate 0 review completed; Gate 1 design frozen before new experimental output.

## Authority and provenance

Owner explicitly authorizes autonomous method design, CPU/GPU experiments, Luna high subagents, independent branches, Draft PRs and Issue reporting. No merge. This authorization supersedes older document-only or owner-approval gates; scientific STOP rules and immutable historical results remain binding.

Base main: `ce7dcf7d6e0db49046c9017b7fe96bf8005e01f9`.
Fable reviewed branch: `173c4e685aab2778b2b94c0ff999a3035f95826e`.
Upstream VLM4TS: `0be0fc57112debc488b646202884547465d4a0fa`.
Working branch: `codex/tsad-next-round-71-75`.
Remote GPU: ssh `kuo`, NVIDIA GB10; existing environment `~/vlm4ts_phase_r/venv`, Torch 2.13.0+cu130 / open_clip 3.2.0. Historical directories are read-only inputs.
Baseline tests: explicit Python `/Users/kuo/.pyenv/versions/3.14.6/bin/python -m pytest -q tests`: 239 passed, 1 skipped. Default Python lacked pytest; no failing project assertion was observed.

## Gate 0 decisions and alternatives

Priority remains #71, #74, #72, #73, #75. Independent architecture, Fable, literature and source reviewers were dispatched with GPT-6 Luna high. Their reports are evidence with limitations, not authoritative replacements for code. Corrections are retained alongside their original reports.

1. Plain layer substitution is rejected as a proposal: E-LAYER has normalization confounding and B6 harm. Fixing the confound is a control, not a discovery.
2. Plain cross-layer prediction is a **baseline**, not the new mechanism: forward/backward feature transfer (arXiv:2407.04092) and fault-guided cross-layer prediction (arXiv:2611.08140) directly cover this idea. Full joint Gaussian also encodes linear cross-layer dependence.
3. Investigate **joint compatibility** rather than a scalar weighted anomaly-distance ensemble. A classifier distinguishing aligned shallow/deep feature pairs from independent shuffled pairs estimates their density ratio (standard NCE/PMI, NOT a new statistical primitive). It may retain multimodal normal relationships that a single conditional mean loses. The testable contribution would have to be specific to temporal rendered signals and survive numerical/standard joint-model controls; no first-method claim is authorized by this protocol.
4. A proposed temporal overlap invariant is deferred: differencing may telescope to zero, and contextual anomalies can be consistent across views. Do not integrate it early.
5. #74 is an independent controlled representation study, not another PXD/DX rerun. A native fixed CLIP canvas cannot vary density while simultaneously keeping raw-time context and pixels fixed. Any follow-up must state which quantities change and cannot claim an impossible isolation.
6. #72 context and #73 scale relations have direct prior art (TimeRCD, CrossAD/CSCAD); L/M are deterministic 2x2/3x3 pools of P. Keep as independent hypotheses pending an identifiable target, not rescue fusion arms.
7. #75 requires an explicit assumption separating benign drift from persistent anomalies. Identical observed streams with opposite semantic labels cannot be distinguished label-free by any update rule. Existing E-HYB routing failures are not evidence about online adaptive memory.

## G1A: feature-space mechanism falsification (CPU)

Purpose: validate an implementable relation-only anomaly assay and reject trivial explanations **before CLIP**. This is synthetic feature evidence only; passing is neither a TSAD gain nor CLIP novelty nor real-world confirmation.

Fixed development seeds 101–105, held-out synthetic seeds 201–220. No hyperparameter selection from either set. For each seed generate 1024 clean reference pairs, 512 independent clean calibration pairs, and 1024 test pairs with 50% anomalous pairs. Each view has two coordinates. Include:

- `linear_relation`: deep = shallow + independent Gaussian noise (sd 0.15); anomalous deep permuted across anomalous rows. This favors the simple conditional Gaussian and is a positive control, not novelty evidence.
- `multimodal_relation`: shallow angles uniformly cover a circle, deep angle is twice the shallow angle plus noise sd 0.1 radians; radial noise sd 0.05; permute deep rows for anomalies. Linear covariance alone should not capture the nonlinear dependency. Joint kNN and nonlinear prediction are necessary strong controls.
- `independent_null`: independently sampled views with identical marginals; shuffling must not manufacture detection.
- `marginal_shift`: independent views with an additive +3 shift in one deep coordinate on anomaly rows; tests that compatibility alone may miss marginal anomalies.

Anomalous deep-row permutation preserves empirical view marginals exactly in the relation cases. Fit/scoring functions receive arrays only, never labels or scenario identity. Randomness is split by role. Calibration is unused for fitting. Evaluation labels live only in evaluator/fixture output. Null is evaluated with balanced labels.

Frozen models: per-view Gaussian and marginal-distance combination; joint shrinkage Gaussian; joint kNN k=3; ridge shallow→deep residual (alpha=1); nonlinear MLP predictor; joint-vs-shuffled MLP classifier. MLP architecture 4→64→64→1 (classifier) or 2→64→64→2 (predictor), ReLU, Adam lr=0.001, 100 epochs, batch256, BCE/MSE respectively. One fresh negative permutation per epoch; fixed model seed derived from data seed. Standardization fitted on references only. Shuffled-training and same-view split controls included. Parameter counts, wall time and all seeds reported. No classifier architecture search.

Primary identifying quantity: held-out per-seed AUROC on multimodal relation; also AP, TPR and FPR at the calibration-score 99th percentile. Paired bootstrap over 20 seeds, 5000 draws (seed 20261113); pairwise contrasts vs each stronger joint baseline, never choose and report only a winner. A feature assay is viable if NCE mean AUROC≥0.8 on relation and null mean in [0.45,0.55], with empirical marginal equality verified. If joint kNN or nonlinear predictor is as good, record **NO_INCREMENT_OVER_STANDARD_JOINT_MODEL**; do not imply it proves CLIP has no information. Report marginal-shift blind spot even if relation detection succeeds.

G1A is a software/mechanism gate. It is not sufficient to select a thesis method. A fail stops this fixed candidate; revisions require an append-only amendment and new seed bank, never overwrite outputs.

## G1B/G2: pending exact waveform protocol

Before GPU inference, commit a separate concrete protocol for slope-matched waveform injections on common base sequences, B3/B6/B9/final hooks, normalization controls, held-out base-seed splits and the original renderer. Required baseline contracts: original ViT4TS ORIG, FIXED M0, OEWK k3, OEWK k1, raw difference and matched numerical joint models. Any learned reference split must be shared by applicable baselines, with transductive legacy baselines separately identified. All-layer information diagnostics must not be presented as deployable detectors if they use anomaly labels for fitting.

Must check upstream marker0.1, [0,1] input convention, 15x15x896 tokens, final ln_post and matched per-layer normalization; final cache parity and top-60 row-mean readout. Existing E-LAYER stores stitched scores rather than the required paired feature tensor. Frozen-forward is authorized if needed. Preserve raw results, failures, manifests, runtime and seeds.

## Confirmation and delivery

Already-read paper11/Yahoo/NAB/NASA/UCR/WSD/TELCO/SMD and exposed Exathlon/SWaT/SKAB are not new confirmation. PSM is only a metadata candidate, not cleared. New real-source test requires source-level exposure/duplicate audit, immutable source manifest, label isolation and frozen scorer/estimand before evaluation. Synthetic held-out seeds are called synthetic replication only. No cleared source means CONFIRM_BLOCKED, not claimed success.

Commit code, tests, all valid and failed results, ablations, independent review, and interpretation to Draft PR(s), report relevant Issues, and leave main unmerged. The final thesis objective remains unachieved until a meaningful increment and defensible technical contribution actually survive these controls.
