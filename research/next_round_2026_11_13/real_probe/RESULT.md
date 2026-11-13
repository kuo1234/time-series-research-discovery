# Bounded real-series interpolation probe

Status: **executed exploratory probe; the label-blind candidate failed, while a post-hoc event midpoint gave only a small P-only score drop without specificity evidence.**

## Protocol

- Source: previously exposed `realAdExchange/exchange-2_cpc_results`, from the matching `g1_nab/VLM4TS_Adet` cache. Raw input has 1,624 samples; cached renderer covers the 1,620-sample prefix as 24 windows of 240 points with step 60. Source SHA-256 and image-cache SHA-256 are recorded in `run2/manifest.json`.
- Selection: label-free maximum of the existing P11 OEWK series score inside the rendered interior, at point 1,195 / window 18. Labels were not loaded. Eight deterministic sham intervals (seed 7113) were selected more than two windows from the target.
- Intervention: replace 12 samples with linear interpolation between the fixed shoulders. Full-series detrending, min-max scale and y range `[0,1]` remained fixed. Values outside the interval were exactly unchanged.
- Rendering: upstream 240×240 line renderer with production `markersize=0.1`; all nine untouched query-window renders matched cache pixels exactly. The explicit no-op score delta was at most `5.96e-8`.
- Reference bank: all original windows held fixed, excluding the query's overlapping windows for k3. It may contain anomalies; it is not described as a clean-normal bank.
- Readout: mean final patch-token cosine anomaly map (`P_M0` and `P_OEWK_k3`). This is a P-only diagnostic using M0 tokenwise median and third-nearest non-overlap reference. It is **not** the full three-scale OEWK or original/FIXED stitched detector score. No B3 support map was extracted in this probe.
- Numeric checks: mean absolute first difference around the edited interval and absolute residual from a centered rolling median (31 samples), before and after.
- After the candidate and scores were frozen, a label audit checked the exact raw CSV timestamps against its `anomalies.csv` intervals. The candidate at index 1,195 is outside the one labeled event; shams centered at 340, 342, 386 and 390 overlap that broad event interval.

## Measurements

`score_drop = score_before - score_after`; negative values mean the interpolation increased the anomaly score.

| P-only arm (stored arm name) | Target score drop | Sham median | Target − sham median | Sham range |
|---|---:|---:|---:|---:|
| P_M0 (`M0`) | −0.00215 | −0.00123 | −0.00092 | [−0.00834, 0.00214] |
| P_OEWK_k3 (`OEWK_k3`) | −0.00255 | −0.00167 | −0.00089 | [−0.00680, 0.00185] |

The interpolation reduced target-window mean absolute first difference by 0.0533 and rolling-median residual by 0.0821. Sham edits also reduced these quantities, often by similar amounts. The tested target therefore did not become more normal under either P-only readout; its score rose slightly, and the target-specificity gaps were negative.

### Post-hoc labeled-event midpoint diagnostic

After the label audit, a separate oracle-only probe used the midpoint of the broad annotation, sample 325 (event interval samples 244–406), with the same width 12, renderer, untouched bank and scoring code. It changed only samples 319–330; the whole-series mean absolute normalized waveform change was 0.001176, all values outside the span were identical, pixel error was 0, and the no-op score error was at most `1.63e-8`.

| P-only arm | Midpoint score drop | Prior unlabeled point 1195 score drop | Prior sham median |
|---|---:|---:|---:|
| P_M0 | +0.000104 | −0.002146 | −0.001226 |
| P_OEWK_k3 | +0.000777 | −0.002555 | −0.001666 |

The event-midpoint edit slightly lowered both P-only scores, unlike the unlabeled candidate, but both drops fall inside the existing sham ranges. Four of eight earlier shams also overlapped the broad event interval, so those are not clean negative controls. This label-informed midpoint is a mechanism diagnostic only; it cannot be used as deployable candidate selection or event-localization evidence. One selected point per location and overlapping shams do not support significance or specificity claims, and this does not reject the broader counterfactual hypothesis.

## Decision and limits

This result cannot falsify repair of a true event: the score-selected target is outside the labeled interval and is a benchmark false positive. Four sham edits land inside the broad event interval, which further confounds the target/sham comparison. For this false-positive candidate only, the fixed interpolation increased both P-only scores instead of lowering them. This is a **negative feasibility result for the tested fixed interpolation at this selected point**, not a rejection of counterfactual TSAD generally. It is consistent with the novelty review's concern that smoothing controls matter: numerical roughness fell while the visual detector's P-only score rose, and some sham interventions produced larger changes.

There is one target and eight shams from one source, so no significance claim is justified. Sham centers 340/342 and 386/390 overlap one another; interventions were only width-matched, not edit-norm- or phase-matched. There is no source-disjoint estimate, no B3 support, no full-detector/stitch comparison, and no exact event localization. NAB/AdEx benchmark intervals are broad evaluation windows, not exact affected-sample truth.

Alignment check: the matching raw CSV has 1,624 rows; the P11 OEWK score has 1,620 points and its manifest records 24 source vectors. The 24 cached windows at 240/60 cover exactly the first 1,620 raw samples. The cached windows were verified pixel-exact against the upstream renderer, and candidate/sham spans were mapped directly through the same prefix sample index. P11 scores were used only to nominate the candidate; the new P-only scores are recomputed from the matching cache. The claim that the anomaly is a physical fault or that interpolation recovers a normal counterfactual is out of scope.

## Artifacts

- `real_probe.py`: GPU inference, renderer parity/no-op check, fixed-bank P-only scoring.
- `summarize_probe.py`: post-run numerical controls and summary generation.
- `run2/`: raw candidate score archive, per-probe CSV, numerical-control CSV, summary and manifest.
- `remote_run2.log`: completed SSH output (PID 3392326; output root `~/tsad_next_round_20261113/real_probe/run2`).
- `initial_attempt_unvalidated.log`: preserved first attempt, rejected for selecting the boundary point at index 0 and using a non-production marker size. It is not included in the result statistics.
- `run2/label_audit.json`: post-score-only label and source-alignment audit.
- `event_midpoint_probe.py`, `run3_event_midpoint/`, and `run3_event_midpoint.log`: post-hoc labeled-event midpoint diagnostic and its renderer/no-op controls.
- `initial_attempt_unvalidated/`: preserved first attempt's scores, manifest, candidate archive and full log.
