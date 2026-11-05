# PPM Stage A — Addendum 1 (append-only; responds to Reviewer PR #62 comment 6660730641)

Sealed files are unchanged: `PPM_PRERUN.md`, `run/ppm_stageA.py`, `PPM_A_RESULT.md` and `results/*`.
Nothing in this addendum changes PPM, its parameters, or the Stage A label. Work done: 0 encodes, no GPU, no new
downloads, and no label reads beyond the already committed per-series VUS values. The NABU diagnostic read raw values only.

## A. ELB_SMD estimand (documentation correction, non-blocking)
The sealed ELB_SMD analysis mixes two estimands:
- The point estimate is a **channel-equal** mean over 40 channels.
- The 95 % CI is a **machine-cluster-equal** bootstrap over 23 machines.

`elb_smd_estimands.py` reads only the committed `results/ppm_A_per_series.csv`. It reports both estimands, each with its
own matching CI (seed 20261105, 10,000 resamples). Full table: `elb_smd_estimands.csv`.

| Contrast (ELB_SMD) | channel-equal mean [channel-weighted cluster CI] | machine-equal mean [cluster-equal CI] |
|---|---|---|
| A0_PPM − A0_M0 | +0.0754 [0.0281, 0.1271] | +0.0672 [0.0149, 0.1208] |
| A0_APk3_ovl − A0_M0 | +0.0785 [0.0281, 0.1319] | +0.0680 [0.0124, 0.1251] |
| A0_PPM − A0_APk3_ovl | −0.0031 [−0.0134, 0.0056] | −0.0008 [−0.0114, 0.0103] |
| A0_PPM\|HMAX − A0_M0 | −0.0368 [−0.0752, −0.0010] | −0.0329 [−0.0789, 0.0118] |
| A0_M0\|HMAX − A0_M0 (E-HYB H_max) | −0.0757 [−0.1059, −0.0454] | −0.0670 [−0.1010, −0.0306] |

The machine-equal PPM − A0 is +0.0672, which matches the Reviewer's independent recomputation. Under either estimand, C1
stays admissible and C2 stays inadmissible: C2 is −0.0368 channel-equal and −0.0329 machine-equal, both below −0.02.
The Stage A label is unchanged.

## B. NABU negative phase increment: offline, read-data, label-free diagnostic (Reviewer Q2)
`nabu_diag_labelfree.py` (kuo job 1605a0c4) reads raw values only, never labels. For each series it records:
- the frozen-rule period P and the top ACF peaks;
- a harmonic or divisor check;
- sub-patch periodicity;
- P relative to the patch width (16) and the stride (60);
- PPM's admissible-reference geometry at P-scale.

`nabu_diag_merged_with_committed_deltas.csv` joins these stats to the committed per-series VUS deltas. No new label
access was needed for the join.

Findings (n = 15 phase-masked series; 18/33 fell back, and every fallback has |PPM − APk3_ovl| = 0 exactly):
1. **The negative is robust and not driven by the fallback.**
   - Masked-subset PPM − APk3_ovl is −0.0446 (4 positive / 11 negative), median −0.0355.
   - Leave-one-series-out means range from −0.0499 to −0.0305.
   - This confirms the Reviewer's figure.
2. **The phase-specific part is not what hurts.** In the same 15 series, PPM − RANDk3_ovl (cardinality-matched random
   columns) is +0.0336 and PPM − PHWINk3_ovl (window-level phase) is +0.0439. Restricting the reference set is costly
   on NABU. Phase-consistent restriction recovers part of that cost but not all of it.
3. **Period confidence does not predict the harm.**
   - Spearman ρ(ACF at P, Δ) is +0.06 (p = 0.82).
   - Mean Δ is −0.048 for ACF < 0.4 (n = 10) and −0.038 for ACF ≥ 0.4 (n = 5).
   - A per-series ACF-confidence gate is therefore not supported by this diagnostic, quite apart from not being authorised.
4. **Reference sparsity is the leading (unconfirmed) mechanism hypothesis.**
   - Δ rises with the mean admissible reference columns per window (ρ = +0.45, p = 0.09).
   - Δ falls with P/patch (ρ = −0.41, p = 0.13).
   - Series where more than 40 % of window pairs have no admissible column average −0.070 (n = 6). Denser ones average
     −0.028 (n = 9).
   - The largest losses are long periods relative to the patch: P = 202, 289 and 91, with 0.26–0.81 admissible
     columns per window.
   - Dense short-period series (P = 18–24, Twitter/RDS) are near 0 or slightly negative.
   - With n = 15 none of these associations is significant. This is a hypothesis for a future, separately reviewed
     mechanism study, not a fix.
5. **Event duration was not examined.** It needs label intervals and was outside this label-free step.

Disposition, as the Reviewer instructed:
- The negative NABU result and the fallback rule stay exactly as sealed.
- APk3_ovl remains the default broad-family memory comparator.
- Frozen PPM is a target-specific research candidate.
