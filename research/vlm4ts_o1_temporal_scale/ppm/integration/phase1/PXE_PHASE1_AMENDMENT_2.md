# PXE Phase I amendment 2: execution fix to amendment 1

- **Bug.** Amendment 1 placed its inline comment in the middle of the job-list line. That commented out the
  `+ [TELCO jobs]` term.
- **Effect on run 21055684.** The run evaluated the 288 Stage A series only and 0 TELCO KPIs. Its parity gate passed
  (max |Δ| = 5.0e-6). Its label `PHASE_I_STOP_NO_UNIQUE_INTEGRATION_GAIN` was driven by stop rule (iii) firing in NABU
  and ELB_SMD. That rule does not depend on TELCO. The TELCO terms of rule (i) and the TELCO group row were empty.
- **Fix.** The comment now sits at the end of the line, which restores the 12 TELCO KPIs. Nothing else changed.
- **Rerun and archive.** The full replay is rerun. The 288-series output of run 21055684 is kept under `run_21055684_noTELCO/`
  for audit.
- **Debug run.** A single-KPI debug run (4ee90c37) evaluated TELCO_TS1 only, to locate the bug. It is disclosed here; it
  computed no contrast.
- **Hash.** The amended hash is in `SHA256SUMS_PHASE1_AMENDMENT_2`.
