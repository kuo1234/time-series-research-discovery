# H4 CPU pilot: terminal technical failure

2026-10-25 22:52 Asia/Taipei. **H4_TECH_BLOCKED; no quality conclusion.**

The owner explicitly authorized the single cached-CPU pilot after [protocol review](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6398667825). Executed sealed, remotely pushed commit `06b158f5fa18cc01df388897cb4b51e00afc8fce` on kuo with four threads, CUDA hidden, GNU timeout TERM at900s/KILL after10s. The harness exited3 after6.1s, peak memory1,841,418,240 bytes. No timeout occurred.

## Preserved outcome

- Five of five source/cache hashes, geometry/memory allocations and cache shape/finite checks completed.
- One of five no-label score/parity records completed (TS2). Its five MEAN parity checks passed, with identical masks and maximum absolute error0. The other four score/parity records did not complete.
- At `all_five_no_label_score_and_parity_preflight`, `_preflight_summary` raised `KeyError: 'S10_candidates'`. It iterated the reduced scored records, although candidate and anchor metadata exist in the original geometry records. This is a reporting/plumbing defect after the first score record, not evidence against the research mechanism.
- `labels_read=0`, `label_series_accessed=[]`, `new_encodes=0`. No encoder forward occurred. All AP/F1/FP, event coverage, paired directions, per-series quality, TS5 exclusion, NAB/A4/confirm and method success remain **NOT_ASSESSED**.
- Each configuration's deployment cost is47 unique images /25 coarse baseline =1.88x; existing caches do not make deployment free. TS2 actual time masks: P5 154/1680, S10 280/1680, intersection140, union294, dropped140, gained14. These are unlabeled time-point counts, not event or quality evidence; they do not establish all-five scoring completion.

The permanent `/home/p76141495/vlm4ts_phase_r/h4_cpu_pilot_once.claim` remains consumed with `retry_allowed=false`. No patch or retry was performed during this run. The subsequent owner instruction to repair is a separate development step; it does not erase this failed attempt. PR21 remains Draft and Issue20 open.

## Evidence

[Complete terminal manifest](results_cpu_pilot/run_manifest.json), [partial failure and traceback](results_cpu_pilot/partial_failure.json), [permanent claim snapshot](results_cpu_pilot/one_run_claim.json), [owner grant](results_cpu_pilot/owner_authorization.json), stdout/stderr (both empty), exit code and [transfer hashes](results_cpu_pilot/TRANSFER_SHA256.json) preserve the original bytes. Downloaded evidence matched remote SHA-256 checks. No private token arrays, raw scores, labels or anomaly coordinates are included.

**Decision: H4_TECH_BLOCKED.** Preserve this attempt. Any future execution requires a separately decided authorization and a reviewed amended seal; the existing claim must not be bypassed.
