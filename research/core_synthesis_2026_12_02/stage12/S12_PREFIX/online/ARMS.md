# S12-PREFIX online C×R arms (frozen setup)

This is the implementation record for `../ONLINE_PLAN.md`; it does not alter any
`PREREG_*` or Part V. The cohort is the E==1-only, de-duplicated 109-series CSV
plus a deterministic synthetic period-shift fixture. No E==0 row or label is an
input.

## Arms

N is fixed at F1 (each W240 query window receives its own detrend/min-max before
rendering). The four C×R cells are kept at each K: C fits PCW statistics on
either the target's own prefix windows or leave-one-source-group-out donor
prefix windows; R uses the matching self-prefix or the same cross-source prefix
bank. K is 3, 16, 64, 256, and up to 1,500 self-prefix windows. Cross-source K
uses the largest feasible balanced subset of sorted donor groups. The longest
target supports K=3 on 3 groups, K=16 on all 8, K=64/256 on 5, and no balanced
K=1,500 donor assignment. Per-target capacity is recomputed from frozen
metadata. An unavailable cell is not silently shrunk to another K.

The self-reference pool contains only windows fully inside `[0, train_end)`;
K references are sampled uniformly with the fixed seed. Prefix queries use only
fully-contained windows, test queries start at or after `train_end`, and
straddling windows are omitted. A query is scoreable only with at least three
non-overlapping references. A window score is the mean of its 225 B0 patch-map
values; this choice is frozen here before any new labels are read.

For the four C/R cells at each K, prefix queries use windows ending no later
than `train_end`; test queries start at `train_end` and later. The calibration
distribution contains only legal prefix-window scores. The fixed alert
threshold is the prefix 99th percentile after median/IQR calibration (std,
then 1, is the frozen scale fallback). Test-stream scores never update the
threshold. A query-window score is published only at `start+239`.

Cross-source donor windows use seed 20271217, without replacement. For each
group, the first lexical donor series with enough legal prefix windows is used;
the target's entire source group is excluded. Quotas and selected starts are
saved per target/K. Insufficient capacity makes the cell unavailable; it never
falls back to full-data B0/fff, fills missing scores with zero, or borrows future
windows. The donor bank is label-blind. The synthetic target has a generated
event and uses only E1 donor prefixes; it is a mechanism smoke test, not an
independent real-data confirmation.

The live policy publishes a window-level threshold decision at `start+239`;
it does not point-stitch scores or apply global NMS. Any optional point stitch
waits until every contributing window has released. NMS120 remains retrospective
only; if tested as a live variant, a start `s` decision waits for the `s+60`
competitor and is published no earlier than `s+299`. No decision is backdated.
The CPU future-replacement contract changes all raw points after an as-of time
and verifies already released F1 windows are unchanged; this is a causal
contract test, not a GPU end-to-end benchmark.

## First execution gate

`run_preflight.py` is the first background phase. It runs CPU contract tests,
then an unlabeled GPU cost pilot on the longest eligible E1 sequence: F1 encode,
self/cross prefix PCW, self/cross reference readout, terminal window scores,
calibration, memory, and resource timings. It loads x only and records the
donor IDs/groups and hashes. No E1 labels are read in this phase. The broader
109-series plus synthetic scoring must not be started until this cost/resource
gate has been inspected; this preserves the ordering in `ONLINE_PLAN.md`.

Review 4's two maximum-budget gates are retained separately:

```bash
PREFLIGHT_K=1500 PREFLIGHT_SELF_ONLY=1 \
  PREFLIGHT_OUT_DIR=out/review4_k1500_self bash run_preflight.sh
PREFLIGHT_K=256 PREFLIGHT_OUT_DIR=out/review4_k256_cross bash run_preflight.sh
```

The first tests the maximum self-only reference bank; the second tests the
largest feasible cross-source factorial. `run_online.sh` validates both
label-free manifests, their cohort/config/model hashes, donor quotas and four
C×R arms before it reads any E1 label. It acquires `resource.lock`, waits for at
least 20 GiB available host memory and an idle GPU, then starts the resumable run
writes one checksummed score archive and record per series; use
`run_online.py --rebuild-only` to verify and rebuild the aggregate CSV/report.

The synthetic fixture uses a deterministic period change from 24 to 48 points,
Gaussian noise SD 0.04, and the frozen event interval in `config.json`. These
defaults are part of `synthetic_fixture.py`'s SHA-bound implementation.

Frozen cohort SHA-256:
`814c21a00f2e4629532e3645ca527ee09e9bd34c6428a441f83ddacd6cd4e047`.
Frozen config SHA-256 is recorded after commit in the handoff report.
