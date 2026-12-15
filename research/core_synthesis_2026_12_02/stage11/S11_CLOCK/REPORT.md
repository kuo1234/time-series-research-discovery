# S11_CLOCK: measured-data evaluation

**Status:** negative / inconclusive; no independent-paper lead  
**Dataset:** Batch Distillation v1.1.3, Zenodo record 22250958  
**Scope:** causal process-clock alignment versus ordinary multichannel event detection

## Executive result

This dataset cannot validate cross-sensor desynchronization. In the held-out annotations, none of the 120 YAML events mentions two or more predeclared channels, and the event schema has no per-channel onset or offset. The preregistered synthetic gate also failed. Thus, the study does not support a shared-clock research lead.

The measured scoring pass was retained as a **general event-detection feasibility check**, not a clock-conflict test. It was too sparse to establish useful detector performance: only 14 normal-calibration windows and 47 evaluation windows were pairable under the frozen validity rule. All six arms consequently selected a zero-alert calibration threshold, all emitted zero evaluation alerts, and only 2 of 38 label-2 intervals had any scored endpoint. Both were missed; the other 36 intervals are unknown due to missing scored endpoints.

## Data and protocol

Batch Distillation v1.1.3 describes 119 experiments on one laboratory apparatus. The frozen SHA-256 condition-group split was not changed:

| Split | Groups | Runs | Normal | Anomalous |
|---|---:|---:|---:|---:|
| Reference | 25 | 56 | 16 | 40 |
| Calibration | 7 | 27 | 5 | 22 |
| Evaluation | 18 | 36 | 17 | 19 |

Only the 11 predeclared sensor channels and the `Data_interpolated` validity mask were inputs to scoring. Windows were causal 120-s windows evaluated every 10 s, with a 24-s DTW band. The prespecified feasibility audit had read held-out labels/YAML before scoring, but did not pass them into the scoring or threshold functions. The raw-score pass itself read only sensors and the interpolation mask; label-2 values for event metrics were loaded in a separate post-score pass. No operation logs or fault notes were used.

For each system with a fault-free reference run, one template was selected from reference-normal runs. Two of the three systems had such a template; the binary system had none and was left unscored rather than borrowing another system’s template. A window was scored only when every row in both the query and same-elapsed-time reference window was valid.

The YAML annotation audit found 120 held-out events: 74 listed exactly one selected channel, 46 listed none, and zero listed two or more. The annotations provide a shared event interval and sensor observations, not sensor-specific timing. This prespecified scope audit read the held-out label/annotation archive before scoring; it did not pass labels or event annotations to scoring or threshold selection. Separately, detector evaluation used the 38 contiguous held-out `Label (anomaly) == 2` intervals after raw scores were locked; labels 1 and 3 were not treated as event-hit time.

## Synthetic gate

The 64-trial deterministic synthetic check failed its preregistered criteria:

| Criterion | Result | Required |
|---|---:|---:|
| Maximum common-shift conflict alert rate | 1.00 | ≤0.10 |
| Minimum opposed-shift detection rate | 0.00 | ≥0.90 |
| Maximum amplitude-only conflict alert rate | 1.00 | ≤0.10 |

The path-feasibility arm did not detect the opposed shifts; the independent-minus-common and cross-correlation arms also generated common-shift or amplitude-only false conflict alerts. No threshold was relaxed after this failure.

## Measured general-event results

Only 3 of 5 normal calibration runs supplied any fully valid paired window, for 14 windows total (140 s = 0.0389 h). The nearest attainable calibration rate to the 1 episode/hour target was 0 episodes/hour for every arm. Evaluation had 47 paired windows total; only 16 of 34 template-available runs had any scored window. The 17 normal evaluation runs contributed just 280 s of scored exposure.

| Arm | Threshold | Calibration FAPH | Evaluation-normal FAPH | Label-2 intervals hit / with endpoint | Unknown intervals | Evaluation alerts |
|---|---:|---:|---:|---:|---:|---:|
| Common DTW | 39.5898 | 0.00 | 0.00 | 0 / 2 | 36 | 0 |
| Independent DTW | 29.9462 | 0.00 | 0.00 | 0 / 2 | 36 | 0 |
| Independent − common | −10.5777 | 0.00 | 0.00 | 0 / 2 | 36 | 0 |
| Cross-correlation delay dispersion | 65.3835 | 0.00 | 0.00 | 0 / 2 | 36 | 0 |
| Single-channel residual | 188.8993 | 0.00 | 0.00 | 0 / 2 | 36 | 0 |
| Path-feasibility conflict | 2.0 | 0.00 | 0.00 | 0 / 2 | 36 | 0 |

The calibration exposure is too short to support a stable 1-FAPH operating point: one episode over 140 seconds would correspond to 25.7 FAPH. Therefore the zero-alert results and zero recall on the two known-to-be-scorable intervals are descriptive only, not a performance estimate. No event delay or precision claim is justified.

## Conclusion

Do not promote the shared-process-clock hypothesis or claim cross-sensor desynchronization detection from this dataset. For any future use of this dataset, restrict the claim to ordinary event detection and first address reference-template coverage, interpolation-mask fragmentation, and adequate normal calibration exposure. Under the frozen protocol, the current measured detector comparison is inconclusive.

## Artifacts and reproduction

- `PLAN.md` — frozen protocol and execution addendum/results.
- `split_manifest.json` — fixed condition-group split.
- `annotation_audit.json` — held-out annotation/channel audit.
- `synthetic_results.json` — final synthetic gate output; failed.
- `raw_scores.json` — label-free sensor scores, written before label evaluation.
- `measured_results.json` — post-hoc label metrics, including per-event and per-run results.
- `s11_clock.py` — standard-library-only scoring/evaluation driver.

The scoring and evaluation passes were run on `lab` with `python3 -I`; scoring used one worker. No TRACE/VLM extension, EDB data, or Stage 7 execution data were used.
