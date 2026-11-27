# Track C — CLIP fine-tuning decision audit

**Date:** 2026-11-24
**Status:** Read-only audit; no training, inference, labels, or test runs.
**Decision:** `TRAINING_NOT_JUSTIFIED` under the evidence currently available. This is not `TRAINING_PROVEN_USELESS`.

## Question and scope

Track C asks whether prior work established a specific frozen-weight failure that only CLIP gradient training, LoRA, or an adapter could fix. It also asks what future evidence would justify one bounded pilot. This review re-reads the PR #82 TN-1 protocol/results and the R1 reviewer corrections. It does not reopen or alter PR #82 records.

## What actually ran

TN-1 and Addendum A extracted frozen CLIP features and fitted supervised linear LogisticRegression readouts on synthetic labels. They did not update CLIP parameters. No LoRA, adapter, or candidate normal-only objective was trained; the minimal pilot protocol explicitly says that no training pilot was sealed or executed. The PR #82 README records zero CLIP training and zero GPU use.

## Correct decision semantics

The pre-registered TN-1 verdict was `INSUFFICIENT_EVIDENCE`. Under its task gate, the resulting resource decision is `TRAINING_NOT_JUSTIFIED`: the tested evidence did not identify a bottleneck demonstrated to require weight updates. It does **not** establish that training is ineffective, exclude other training objectives, or constitute a negative LoRA/adapter result. `TRAINING_PROVEN_USELESS` would overstate the record.

## What the evidence says, with limits

| Candidate bottleneck | Existing evidence | What it does not establish |
|---|---|---|
| Renderer / signal visibility | In the synthetic TN-1 fixture, injected events changed rendered pixels; very small 0.5–4 px spikes remained near chance for both raw numerical and frozen visual representations. The post-hoc interpretation is a low signal-to-noise case, rather than evidence that rendering erased the signal. | This is not a preregistered causal proof about every renderer or event family. It cannot establish that weights can never help with other signal regimes. |
| Patch temporal support | The current ViT4TS rendering maps about 16 time points to a patch column. Changing encoder weights cannot increase the temporal support of the renderer's patch. | The previous event-span probe also changed canvas occupancy, active-token count, and positional encoding; it does not isolate a unique patch-size cause. Renderer or view changes remain separate options. |
| Transformer representation | The R1 correction says the original full-rank conv1 argument only rules out irreversible loss at the first linear projection. Later Transformer blocks, `ln_post`, and cosine geometry could still make a signal harder to separate. B6 and Final readings came partly from post-hoc Addendum A, not a preregistered B6→Final test. | Linear-probe scores are readout-family evidence on one synthetic fixture, not an information-theoretic upper bound. A frozen B6 result does not prove every relevant signal can be recovered by a frozen readout. |
| Memory / scoring / readout | TN-1 found a gap between a supervised synthetic-label probe and normal-only kNN in its particular fixture; existing ViT4TS work also exposes reference and scoring changes that can be tested without changing weights. | The probe can learn the injection family; it is not a fair trainable-vs-frozen comparison and does not show a normal-only adapter would close the gap. CLP-1 closed only its tested linear residual, not representation training generally. |

These distinctions matter: a demonstrated renderer or support bottleneck points toward rendering/view design; a scoring or memory gap points first toward a frozen-feature control; only a localized, unrecoverable representation failure can motivate a weight-update experiment.

## Prior-art and claim boundary

PR #82's literature review classifies the generic in-backbone adapter/LoRA mechanism as `PRIOR_ART_SUBSUMED`. It did not find the exact conjunction of normal-only/transductive adaptation over frozen CLIP line-chart patch tokens with same-sequence kNN, but that gap alone is not a method claim. Any future result should be described as a scoped ViT4TS integration unless a separate, current prior-art review identifies a defensible algorithmic contribution.

## Reopen criterion for one bounded pilot

Before any training, preregister a failure that:

1. persists after renderer and patch-span alternatives, all relevant frozen layers/readouts, memory/scoring choices, phase-tolerant ordered correspondence, and numerical baselines are compared;
2. shows the event signal in pixels or an earlier hidden state, then demonstrates loss across a named Transformer block;
3. cannot be recovered by a stated family of frozen readouts and patch correspondences, without treating a linear probe as an information upper bound;
4. admits a normal-only objective not reducible to the previously tested G1A/G2/CLP-1 contracts; and
5. can be tested on held-out seeds and an unseen event family against an equal-capacity frozen-feature readout.

Only if all five conditions pass should a single adapter/LoRA pilot be considered. Candidate A's old pixel/B0-versus-later-layer threshold can inform the design but must be amended for the R1 correction that linear probes do not bound nonlinear frozen readouts.

## Primary repository sources reviewed

- `research/clip_adaptation_necessity_2026_11_21/README.md`
- `research/clip_adaptation_necessity_2026_11_21/01_TRAINING_NECESSITY_AUDIT.md`
- `research/clip_adaptation_necessity_2026_11_21/tn1/TN1_RESULT.md`
- `research/clip_adaptation_necessity_2026_11_21/APPENDIX_R1_REVIEWER_CORRECTIONS.md`
- `research/clip_adaptation_necessity_2026_11_21/04_MINIMAL_PILOT_PROTOCOL.md`

**Disposition:** `TRAINING_NOT_JUSTIFIED`; no training was run or is recommended by this track.
