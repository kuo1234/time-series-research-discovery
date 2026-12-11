# S7 P1 full-pool run log

## 2026-12-11 — retry10 preflight correction and resume

- **Frozen source:** `S7_P1/` was not modified. Its pinned SHA-256 remains
  `08e35c1d6c1edc08a2e7b2e7e76ab1cf5b8834d9cea9da7bc0a07b703192592a`.
- **retry10 failure cause:** the external worker shim changed
  `common.MAX_GPU_PROCESSES` to `10` before S4 artifact provenance validation.
  For `TSBADU::001_NAB_id_1_Facility_tr_1007_1st_2014`, the exact mismatch was
  `gpu_runtime_policy.max_total_gpu_processes`: artifact value `6`, erroneous
  validator expectation `10`. The other checked runtime fields matched:
  `min_available_gib=20`, `memory_fraction=0.08`, `vllm_present=false`, and
  top-level artifact `memory_fraction=0.08`.
- **Correction:** retry10b keeps S4 provenance constants (`MAX_GPU_PROCESSES=6`,
  `MIN_AVAILABLE_GIB=20`) during artifact validation. Stage 7 resource controls
  are separate: process cap `10`, total GPU fraction `<=0.95`, start RAM
  `>=6 GiB`, pause below `4 GiB`, HDD scratch, and up to three shards with
  progressive starts/top-ups on slots `0–5`.
- **Preflight:** a metadata-only preflight for the ID above passed with the
  original S4 runtime values. No metrics were computed.
- **Resume:** retry9 has 59 successful encoded IDs; the approved pilot has 5.
  All 64 existing B0 checkpoints and score metadata were verified. retry10b
  excludes these IDs from worker assignment; they are not re-encoded.
- **Controller-path error:** the first retry10b workflow launch referenced a
  stale date suffix and exited before launching any shard. Its launcher log was
  preserved; the external workflow reference was corrected before relaunch.
- **H CPU error:** retry6 could not import `s4_baselines` because the worker
  lacked the external `S7/code` path. That controller was stopped after the
  errors; retry7 adds the path and requires encode status `complete` before H
  starts. The added path was separately import-tested successfully. The
  retry10b workflow will not advance on `complete_with_failures`.
- **Current run:** encode started at `2026-12-11 02:10:21` Asia/Taipei
  (`2026-12-10 18:10:21 UTC`). Shards `0`, `1`, and `2` started on slots
  `0`, `1`, and `2`; the initial resource gate reported 4 existing GPU
  processes, fraction sum `0.20`, RAM `86 GiB`, and no vLLM. At the latest
  check, the three workers were active, had passed preflight and begun series
  work, with no scoring-failed IDs yet. A preliminary encode ETA based on
  retry9 throughput is about 11 hours; revise from observed retry10b
  completions.
- No W2-R/E1 process or lock was changed. No unlock file was issued, no
  candidate metrics were computed, and no commit or push was made.

### Progress check — 2026-12-10 18:24 UTC

- All three shard workers remain active in slots `0–2`; each has emitted 339
  successful `forward_batch` records. Their per-series records are still
  `started`; no score failure or segment result has been recorded yet. The
  workers have moved beyond forward encoding, but have not yet emitted their
  final per-series score-store records.
- Latest resource check: host available RAM `43 GiB`, scratch free space
  `274 GiB`; no resource-gate stop condition observed. Do not start H CPU until
  all assigned IDs finish without scoring failures.

### Progress check — 2026-12-10 18:31 UTC

- The three workers remain active; their per-series records are still
  `started`, with zero failed IDs. Visual score checkpoints are advancing:
  two workers have committed chunks through query stops `2784` and `2880`;
  the third has reached `harmonic_fusion`. These are partial per-ID
  checkpoints, not completed IDs.
- An external fail-fast watcher (PID `1786276`) is active for encode, H CPU,
  and B0 parity. This compensates for the current supervisors' behavior of
  continuing other shards after a failed ID. It interrupts the active stage
  and records the ID on the first failed per-series result.
- Latest resource check: available RAM `41 GiB`; retry10b scratch free
  `264 GiB`. No scoring error, resource stop, or downstream-stage start has
  been observed.
- The earlier `~11 h` estimate remains only a retry9-based planning estimate;
  the first retry10b IDs are still scoring, so no measured retry10b throughput
  or updated ETA is available yet.

### Resource-stop recovery — 2026-12-10 19:22 UTC

- The requested retry9 workflow PID `640624` had already exited. Its log records
  a resource stop at `17:21 UTC` because the observed GPU memory-fraction sum
  reached `1.20` (limit `0.95`); there were no scoring-failed IDs.
- Retry10b then stopped at `18:38 UTC` when a fourth S7 GPU process appeared
  (`s7_gpu_count=4`, limit `3`). Its three workers paused cleanly; two new IDs
  completed, three IDs retained partial visual-score checkpoints, and no
  scoring failures were recorded. Together with the 64 prior checkpoints,
  `66/589` IDs are complete.
- **Recovery:** left W2-R training untouched. The current resource gate reports
  `99 GiB` available RAM, `273 GiB` HDD scratch, `53 GiB` `/dev/shm`, and GPU
  fraction sum `0.35`; two new `0.25` shards fit under the `0.95` limit
  (`0.85` projected). Frozen-tree SHA remains
  `08e35c1d6c1edc08a2e7b2e7e76ab1cf5b8834d9cea9da7bc0a07b703192592a`.
- Resumed with external retry10c workflow PID `1832419`, encoder controller
  PID `1832420`, and two workers on slots `1–2` (PIDs `1832464–1832465`).
  Fail-fast watcher PID `1833588` monitors encode, H CPU, and parity failures.
  At restart there were no scoring failures; H CPU and parity have not started.
- Current planning ETA is about `18 h`, extrapolated from retry9 throughput
  with two shards; it is provisional and will be revised after retry10c
  completions. No candidate metrics or unlock file; no commit or push.

### Fraction-accounting correction and retry10d resume — 2026-12-11 01:20 UTC

- Retry10c stopped at `2026-12-10 23:39 UTC` when its resource monitor counted
  GPU fraction `1.05`. No scoring-failed IDs were recorded; all three active
  workers paused cleanly. The miscount was an external W2-R worker whose slot
  owner record was temporarily absent: its command line still explicitly
  declared `--memory-fraction 0.05`, but the retry10c monitor conservatively
  substituted fallback `0.25`.
- Updated only the external retry10d controller to use an explicit
  `--memory-fraction` process argument when a live GPU process lacks an owner
  record; unmarked processes still use the conservative `0.25` fallback.
  W2-R processes and locks were not modified.
- Retry10d verified and excludes all `129` fully completed IDs from retry9,
  pilot, retry10b, and retry10c; all corresponding score metadata and B0
  checkpoints exist. Partial visual checkpoints remain resumable.
- Retry10d workflow PID `2195903` is active with three workers on slots `0–2`
  (PIDs `2195945–2195947`) and fail-fast watcher PID `2196426`. Start gate:
  W2-R fractions `0.10` plus three S7 fractions `0.75` = `0.85`; available
  RAM `93 GiB`, no vLLM. Initial retry10d ledger has three `started` IDs and
  no scoring failures. Frozen `S7_P1/` SHA remains unchanged.
- At the check, total complete encode count is `129/589`; H CPU and parity
  remain gated on full encode success. Retry10c measured throughput gives a
  provisional ETA of about `31 h`. No candidate metrics, unlock file, commit,
  or push.

### Resource-pause handover hardening — 2026-12-11 01:40 UTC

- Updated only external controller/workflow files outside frozen `S7_P1/`.
  Retry10e encode now pauses active workers at their checkpoints on resource
  violations, waits 120 seconds between gate checks, and resumes queued shards;
  worker/tool failures without scoring-failed IDs are retried. The GPU
  three-shard ceiling counts only `S7_P1_STREAM`; every GPU process, including
  other S7 agents such as `S7_P2`, remains in the declared-fraction sum.
- Retry10e H CPU and B0 parity resource-gate waits/retries use 120-second
  intervals; parity resource interruptions resume with fresh attempt outputs.
  The existing fail-fast watcher continues to stop on per-ID scoring failures.
- Retry10d's Python process had already loaded its original controller before
  the edit. Its workflow/controller and three workers (`2195945–2195947`) were
  left untouched. External handover supervisor PID `2255855` now watches the
  run; only if retry10d exits with a logged resource stop and no failed IDs,
  it launches the patched retry10e checkpoint-resume workflow and fail-fast
  watcher. It does not restart on scoring or frozen-tree integrity failures.
- Retry10e controller/workflow compile preflight passed; current frozen-tree
  SHA is unchanged at
  `08e35c1d6c1edc08a2e7b2e7e76ab1cf5b8834d9cea9da7bc0a07b703192592a`.
  At verification, retry10d remained active with 3 workers, `134/589`
  complete encodes, no failed IDs, and 43 GiB available RAM. No commit/push.
