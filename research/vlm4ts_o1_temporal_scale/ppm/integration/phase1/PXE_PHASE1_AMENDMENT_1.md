# PXE Phase I amendment 1: execution fix only, made before any VUS was computed

- **What failed.** The first submission (kuo job f00afeb8) crashed while building the job list. It stopped with
  `KeyError: 'ec2_cpu_utilization_c6585a'` before any score or label was evaluated.
- **Cause.** `ppm_stageA.jobs()` on kuo enumerates candidate series that Stage A never scored. Stage A skipped those
  silently because no score file existed for them. The committed `stage1.json` contains exactly the 288 scored series.
- **Fix.** One line: the job list is now restricted to `f in stage1_A.json["info"]`. This reproduces the Stage A
  population. Arms, metric, stop rules and outcomes are unchanged.
- **No outputs were produced** by the failed run. The remote TELCO label copy was deleted by the wrapper script.
- **Hashes.**
  - Sealed `phase1_replay.py` (commit 0b3c1a8): `d111adfc…5e70`.
  - The amended hash is recorded in `SHA256SUMS_PHASE1_AMENDMENT_1`.
