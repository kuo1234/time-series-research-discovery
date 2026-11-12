# PXE Phase I pre-registration: zero-encode replay on saved scores

**Status:** sealed before execution. Commit this file, `phase1_replay.py` and `SHA256SUMS_PHASE1_PRERUN` before the job runs.

## Authorisation (disclosed deviation)
- On 2026-11-06 the owner authorised the agent to decide data use and stopping. In the owner's words: 授權你自己絕對要用哪些資料 什麼時候該停 都由你做決定.
- The Reviewer has **not** authorised this run. It is the same kind of deviation as the TELCO run: owner-authorised, not Reviewer-authorised.
- The run re-uses labels that were **already read**: the six Stage A groups, plus TELCO labels read in the sealed TELCO run.
- All results are therefore **exploratory, label-exposed** evidence. Nothing from Phase I can be cited as confirmation.

## Design (identical to `../PPM_KNN_INTEGRATION_ASSESSMENT.md` §5)
- **Compute:** 0 encodes, no GPU, no algorithm change, no new data.
- **Inputs:** the stitched and aligned A0 vectors already saved on kuo:
  - A0_APk3_ovl, A0_PPM, A0_RANDk3_ovl (seed 123), A0_PHWINk3_ovl;
  - 288 Stage A series and 12 TELCO KPIs.
- **Arms:** fixed and parameter-free; see the `phase1_replay.py` docstring.
  - kNN, PPM;
  - **PXE = rz(kNN) + rz(PPM − RAND)**;
  - H2′ = rz(kNN) + rz(PPM − kNN);
  - FUSE, RANKAVG;
  - NEG_CARD = rz(kNN) + rz(RAND − kNN);
  - NEG_WINPHASE = rz(kNN) + rz(PHWIN − RAND).
- **Metric:** VUS-PR, exactly as in Stage A and TELCO.
- **Primary contrast:** PXE − kNN on phase-valid series (P not None, n = 258).
  - Reported per group, per regime (cycles per window ≤ 3 is sparse; > 3 is dense) and pooled.
- **Bootstrap:** cluster bootstrap with SMD clustered by machine and every other series as its own cluster; 10 000 resamples; seed 20261107.
- **Parity gate:** replayed kNN and PPM VUS must match the committed per-series CSVs to within 1e-4. Otherwise the label is `PARITY_FAIL`.
- **Fallback check:** for non-phase-valid series, PPM and RAND must equal kNN. If so, PXE is a monotone transform of kNN there.

## Stop rules (`PHASE_I_STOP_NO_UNIQUE_INTEGRATION_GAIN` if any fires)
- **(i)** PXE − kNN mean ≤ 0 in the sparse pool. This rule is evaluated **both** with TELCO (n = 40) and without TELCO (n = 28). It is stricter than §5, which stated only the n = 40 pool.
- **(ii)** In any group where PXE − kNN > 0, NEG_CARD − kNN ≥ 0.5 × (PXE − kNN). This means the cardinality-only control recovers at least half of the gain.
- **(iii)** PXE − kNN mean < −0.02 in any of A3, A4, NABDEV, NABU, ELB_SMD, TELCO.

## Outcomes
- **If no stop rule fires:** label `PHASE_I_PASS_COMPLEMENTARITY_RESEARCHABLE`.
  - The pass is exploratory.
  - It licenses Phase II only: the exact hypergeometric null at patch level.
- **Parsimony:** PXE carries forward only if PXE − H2′ > 0 in **both** sparse pools. Otherwise H2′ carries forward.
- **If a stop rule fires:** label `PHASE_I_STOP_NO_UNIQUE_INTEGRATION_GAIN`.
  - The recommendation becomes H0: pure window-kNN as the method, with PPM reported as a negative or conditional result plus the decomposition.
  - Phase II and Phase III are not run.
- **Pre-stated threats:**
  - C1: the regime is confounded with dataset family.
  - C2: RAND is a single draw. Phase I cannot remove this; Phase II addresses it.
  - C3: the labels have already been read.
