# G2 exploratory result

**Decision: NO-GO for the current masked-context B3 scorer.** The original 33-window design is structurally ineligible. With 117 reference windows, the five-seed synthetic sensitivity completed and the candidate missed all four prespecified +0.02 AP comparisons. The exposed MSL trace supports a separate feasibility observation, with severe clipping and weaker AP than the strongest numerical and two-layer controls. The reserved 7201–7220 seeds remain unopened. Independent real confirmation and a thesis-method increment remain outstanding.

## Contracts and execution

The [append-only amendment](../G2_AMENDMENT_1.md) addresses the second PR review. It defines masked retrieval with observed B3 features, fixes raw two-sided controls and mask-fill sensitivity, and sets separate synthetic, exposed-real, and future confirmation estimands. The [eligibility addendum](eligibility_addendum.md) predeclared a 117-window sensitivity for an infeasible small bank. For all six small-bank inputs, the fixed random comparator admitted 7 of the required 8 windows with four-stride separation, before feature scoring. The first engineering attempt also stopped at a generator endpoint check. Corrected generation and the final preflight are archived. Native transductive k3 could use only two non-overlap references at some calibration windows and was excluded from the completed runs. The common chronological reference bank supports the ORIG, FIXED and OEWK readouts and comparison arms reported below.

The exact-pixel fixture showed that distant-flank changes with fixed local pixels yield B3 cosine distance 0.001406 and B0 distance 5.96e-8. Replacing the hidden motif while preserving the flanks yielded byte-identical median-masked rasters. These checks establish the limited masking and context-dependence contracts on that fixture. Saved native ORIG/FIXED/OEWK vectors were reproduced on A3 TS2 with max absolute error at most 5.65e-8. Both this parity check and scoring used the existing pinned CLIP/VLM4TS setup.

## Synthetic mechanism sensitivity

Point AP, macro-average over seeds 7101–7105. Each seed contains a separate series with 1,440 scored test samples and 96 labeled motif samples.

| Method | Mean point AP | G2 minus method |
|---|---:|---:|
| G2 masked-context B3 | .05684 | |
| Numeric contextual residual | .10861 | −.05178 |
| Joint numeric kNN | .15457 | −.09773 |
| Raw motif/flank concordance | .09370 | −.03686 |
| B3/final OEWK score fusion | .11877 | −.06193 |
| G2 unmasked-context control | .04857 | +.00827 |
| G2 permuted-association control | .04872 | +.00812 |
| G2 final-token morphology control | .08365 | −.02681 |
| B3-only OEWK k3, full readout | .22714 | −.17030 |
| Final-only ORIG, reference bank | .17665 | −.11981 |
| Final-only FIXED, reference bank | .24379 | −.18695 |
| Final-only OEWK k3, reference bank | .05563 | +.00120 |
| Absolute difference | .30344 | −.24660 |
| Chronos-Bolt residual | .17246 | −.11562 |

G2 mean VUS-PR was .16046, F1 .04582, and sample FPR .21815 at the 99th-percentile calibration threshold. The small AP advantage against the unmasked and permuted controls was positive on two of five seeds and does not rescue the prespecified comparison. Linear-fill G2 AP was .05886, close to the median-fill result. The full 26-method outputs and contrasts are in [synthetic_means.csv](results/synthetic_means.csv) and [paired_ap_contrasts.csv](results/paired_ap_contrasts.csv).

The synthetic generator balances positive and negative motif signs among ordinary and flipped motifs and matches ideal motif slope magnitudes. The five pilot sequences cover all 16 motif offsets and all four origin groups in aggregate, with 36 of 64 joint cells. They do not fully counterbalance offset by origin or anomaly status. Difference scores work unusually well on this fixture, so the benchmark does not isolate contextual information. Another concern is point scoring after 16-sample readout and overlap averaging, which can place elevated scores on nearby, unlabeled shoulders. These are limits of what can be inferred about masked contextual retrieval in general. The fixed candidate failed on the measured task, including seed 7102 with no clipping.

A post-hoc check averaged already sealed scores over each of the 12 known motif intervals per seed. This evaluates ranking flipped motifs against legal motifs while excluding the background. Mean motif AUROC was .394 for G2, .428 for numeric context, .500 for raw concordance, .569 for OEWK fusion and .422 for DIFF. DIFF’s full-trace AP advantage therefore mainly reflects its ability to find motif-like variation on this fixture. This location-informed diagnostic does not alter scoring, the gate, or the primary AP comparison. See [motif metrics](results/posthoc_motif_metrics.csv).

## Previously exposed MSL_P-10

The [source scan and hashes](results/source_scan_reproduction/inventory.json) reproduced the metadata selection of MSL_P-10 from 275 scanned records. The fixed test coverage contains 131 annotated positives among 1,440 samples. The reference and calibration intervals have no known annotations. This is one trace from an already exposed source.

| Method | Point AP | VUS-PR | Point F1 | Point FPR |
|---|---:|---:|---:|---:|
| G2 masked-context B3 | .10042 | .10425 | .20450 | .63102 |
| G2 permuted-association control | .15224 | .16199 | .20076 | .62567 |
| Numeric contextual residual | .16471 | .18072 | .22432 | .61956 |
| Raw motif/flank concordance | .37227 | .37407 | .38857 | .00764 |
| B3/final OEWK fusion | .26542 | .26698 | .18056 | .00000 |
| B3-only OEWK k3, full readout | .12929 | .12682 | .10596 | .00917 |
| Final-only ORIG, reference bank | .07369 | .07680 | .24015 | .63331 |
| Final-only FIXED, reference bank | .07368 | .07674 | .24418 | .61956 |
| Final-only OEWK k3, reference bank | .07365 | .07661 | .24015 | .63331 |
| Absolute difference | .09163 | .09401 | .01504 | .00076 |
| Chronos-Bolt residual | .11765 | .11562 | .03008 | .00000 |

On the fixed transform, 63.54% of test samples were outside the reference range before clipping, versus zero in calibration. All arms used common coverage and the clipped samples. The small improvement over final-only ORIG/FIXED/OEWK does not survive either the strongest numerical control or the permuted and unconditional B3 controls. The ratio of normal samples flagged (63.1%) exposes the poor transfer of the reference-time threshold. The rate of wholly false alarm runs is separate and may appear small when a long run overlaps the event. No source-level generalization claim follows from one trace.

## Cost and reproducibility

The base G2 masking generates 16 views per window before deduplication. The linear-fill control adds 15. For one 117/9/21-window synthetic run, the harness encoded 4,557 distinct views across chunks and returned 245.4 MB of reference feature buffers across all arms. These are harness buffers, including per-patch tensors for legacy controls. The primary B3 and masked-context reference arrays alone occupy 18.9 MB in float32. Feature extraction took 79–87 seconds per seed, excluding post-encoding scoring. Peak CUDA allocated memory was about 1.10 GB. MSL used 4,225 encoded views, including 319 test views after deduplication. An unmasked legacy detector uses one view per window. Per-run cost files give raw timings, byte counts, and forward counts on NVIDIA GB10.

The [execution hashes](results/pilot_code_hashes.txt) identify runner and score code. Each run directory has the input contract, reference scaling and clipping, 26-arm saved calibration/test score vectors and their hashes, labels, thresholds, metrics and costs. The score hash is written before the test metrics. All 182 rows (26 arms × seven completed runs) had AP, AUROC, VUS-PR and the threshold/false-alarm metrics recomputed from archived score arrays on the same host. All values matched within 1e-10 and all 14 score-file hashes matched. See [verification output](results/metric_recomputation.json). Real test labels are loaded by the fixture and recorded in the diagnostic metadata, while source choice and scoring do not consume their test location. The pilot was not a separate label-blind process for confirmation. The source scan was rerun and the selected input hash was matched to the scoring manifest. Engineering run 7100 used the earlier concordance tie handling, and is excluded from pilot means. The follow-up independent integration review ended at a service limit. Reported metric reproduction is maintainer verification from frozen outputs. The historical smoke failures remain in the remote run directory on kuo and are indexed in [engineering notes](results/engineering_notes.md).

### Reproduction entry points

From this directory on kuo, run the following with a new output path. The repository lives separately from the historical data and dependency environments.

```sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
~/vlm4ts_phase_r/venv/bin/python run.py --seed 7101 --ref-blocks 60 --out /tmp/g2-reproduction-7101
~/vlm4ts_phase_r/venv/bin/python verify.py --vus /tmp/g2-reproduction-7101
```

Use `--ref-blocks 18` for the original structural preflight. The real run uses `--dataset MSL --series MSL_P-10 --raw-dir ~/vlm4ts_phase_r/e_expand/VLM4TS/data/raw --ref-blocks 60`. The original realAdExchange eligibility results are in [nab_original_eligibility.json](results/nab_original_eligibility.json). The source-scan reproduction uses `scan_sources.py --out-json INVENTORY.json --out-csv INVENTORY.csv` with the historical roots in its defaults.

Observed environments on kuo: Python 3.12.3, NumPy 1.26.4, Torch 2.13.0 distribution, OpenCLIP 3.2.0, scikit-learn 1.7.2, Matplotlib 3.10.7 and TSB-AD 1.5, upstream VLM4TS commit `0be0fc57112debc488b646202884547465d4a0fa`. Chronos runs in the separate existing `venv_chronos` with chronos-forecasting 2.0.0 and Bolt-base snapshot `5d9f166d69f47aef3401367a7b842e78fe97b121`. Git copies normalize CSV line endings and compact numerical arrays in run-contract JSON without changing values. Score arrays are preserved byte for byte.
