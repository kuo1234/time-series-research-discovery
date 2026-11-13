# G1A result: fixed compatibility candidate NO-GO

**NO_DEMONSTRATED_INCREMENT_OVER_STANDARD_JOINT_MODELS.** The fixed NCE
compatibility candidate passes the synthetic mechanism sanity check but fails
the preregistered incremental-value criterion. Do not advance this exact
candidate as the proposed thesis method. This does not reject #71 or establish
that shallow CLIP features contain no additional information.

All 20 reserved synthetic seeds, four scenarios and ten arms completed under
commit 14bb256 model/scoring definitions, without changes after development.
Seeds 201–220 are synthetic replication, not independent real-source confirmation.
Seed 201 had earlier generator-invariant inspection, disclosed in Amendment 2.

| Arm | Linear relation | Nonlinear relation | Independent null | Marginal shift |
|---|---:|---:|---:|---:|
| Shallow Gaussian | .50054 | .50168 | .50054 | .50054 |
| Deep Gaussian | .49990 | .49729 | .50490 | .95007 |
| Marginal mean | .55571 | .50069 | .50475 | .92044 |
| Joint Gaussian | .97911 | .50043 | .50475 | .92045 |
| Joint kNN | .95974 | .96584 | .50560 | .90884 |
| Ridge predictor | .98818 | .49818 | .50494 | .94984 |
| MLP predictor | .98784 | .97456 | .50529 | .94813 |
| NCE | .98904 | .97295 | .49992 | .53799 |
| Shuffled NCE | .48530 | .49029 | .49981 | .45720 |
| Same-layer NCE | .49973 | .50342 | .49973 | .49973 |

Values are mean per-seed AUROC. Complete AP, clean-calibration 99th-percentile
FPR/TPR, thresholds, constant-score indicators, timing and parameter counts are
in `results/g1a_heldout_frozen_v2/metrics.csv`.

Nonlinear paired NCE differences, with the frozen Bonferroni-adjusted 98.333%
seed-bootstrap intervals (5000 draws):

- Joint Gaussian: +.472526 [.462308, .482968].
- Joint kNN: +.007115 [.005334, .008824], below the required .02 increment.
- MLP predictor: −.001607 [−.002769, −.000463].

Thus the assay isolates dependence that marginal models miss, but standard
joint-neighborhood and nonlinear prediction models already solve it. The doubled
angle relationship is single-valued, not conditional multimodality. NCE is near
chance on independent-null and weak on independent marginal shift; a relation
score alone cannot serve as a general anomaly detector. No rescue fusion,
architecture search, extra tuning, or revised criterion was applied.

## Verification and limits

Heldout run finished exit 0 in 546.65 s. All 323 manifest-listed files and 800
metric rows were verified, and persisted-score metrics plus paired bootstrap
contrasts recomputed under the recorded NumPy 1.26.4 environment. The technical
smoke and five-seed development outputs are retained separately. Fourteen unit
tests passed; independent read-only review found no blocking leakage issue after
Amendment 2, but did not execute tests itself.

Neural arms share widths/epochs, not identical parameter or optimization-update
counts: classifier sees twice as many examples as predictor each epoch. Gaussian
setup is currently performed for every arm, so timings include that overhead.
Models use reference-only scaling and fitting; clean calibration only supplies
alarm thresholds. Synthetic ground truth drives construction diagnostics and
post-score evaluation, never detector fitting. No real CLIP/TSAD superiority,
OEWK/ViT4TS comparison, external-source confirmation or novelty is established.
Those comparisons belong to the subsequent waveform study, not this 4-D assay.

## Next decision

Retain NCE/prediction as controls only. Proceed to a distinct waveform information
study to locate loss at rasterization, early/deep encoding and spatial readout.
The separately completed layer extraction engineering gate verifies exact final
token parity and explicit normalization controls; it is not a detector result.
Broad counterfactual-repair novelty is also unsupported by the new literature
review. The overall thesis-method objective remains open.
