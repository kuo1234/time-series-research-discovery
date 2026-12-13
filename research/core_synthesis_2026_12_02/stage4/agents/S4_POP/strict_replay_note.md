# Post-result strict-prefix replay note

Date: 2026-12-08

The first pilot score pass is complete and its outputs are preserved as the
as-run analysis. A code review found that the runner accepted DEV-A UCR Archive
`.txt` sources by parsing their filename train-length field, although the frozen
preregistration says to read `train_end` only from `_tr_<n>_`. This expanded the
pool for 11 UCR-linked pilot targets. The as-run analysis is therefore reported
with this deviation and is not represented as an exact reproduction of the
frozen pool rule.

To quantify the effect of this implementation deviation, a separate,
non-confirmatory, label-free replay is fixed as follows:

- Use the exact same 40-group frozen pilot manifest and score definitions.
- For the 11 pilot targets with `group_family == UCR-linked-source` and an
  external group, construct the reference pool using only DEV-A sources whose
  filename contains `_tr_<n>_`; exclude `.txt` sources without that marker.
- Retain same-family/different-group eligibility, train-contained 240/60
  windows, the original stable ordering/equidistant cap at R≤400, RAW/PCW
  transformations, and all query/reference/readout rules.
- Reuse the 29 unaffected target score files from the as-run pass; do not
  rescore or alter their banks.
- Do not read labels or metric outputs until all 11 strict-replay score files
  are complete. Then report the same paired group-bootstrap contrasts and
  cohort summaries using seed `202712070402`.
- The strict preflight estimated at most 3,118 new layer-12 forwards for the 11
  affected targets; no full-universe run is authorized by this replay.

This replay was specified after the as-run labels/metrics had been inspected.
It is a protocol-correction sensitivity, not a new preregistration, not
confirmatory evidence, and cannot by itself authorize the full 289-series run.
The as-run files remain preserved separately.
