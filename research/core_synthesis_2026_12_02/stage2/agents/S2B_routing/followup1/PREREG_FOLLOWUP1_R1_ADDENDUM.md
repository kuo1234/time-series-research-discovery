# Follow-up 1 R1 correction addendum

Frozen before re-running Follow-up 1 against the Sol R1-corrected harness.
This addendum does not change the three registered fusion rules or the
label-aware oracle 2×2; it pins their corrected parent-mask and calibration
semantics.

- Every held base H gets one gate calibrated from the other five bases' N0/N1.
  That frozen gate is applied to those same five calibration bases and all H
  conditions. The final arm threshold is calibrated only from the five
  calibration bases' complete outputs under that same gate.
- Primary `VIEW_EXCLUDE` uses the preregistered ±16-point mask expansion:
  views intersecting expanded mask points are excluded; eligible points are
  those sharing a global view with the expanded mask and outside the original
  mask. If no unblocked view covers an eligible point, use that branch's local
  score. The query-side implementation does not change OEWK reference-view
  eligibility.
- Primary `CP_SEGMENT` searches raw difference hits only in each LMP gate
  run's half-open interval `[a,b)`, then applies the registered segment
  expansion. `VIEW_EXCLUDE_RAW0` and `CP_SEGMENT_PM32` are post-hoc DEV
  controls, not candidate-selection alternatives.
- Follow-up 1's `DET_TRIM` and `CP_SEGMENT` masks refer to these corrected
  primary definitions. All label-aware matched-FP summaries remain separate
  diagnostics.

The original `PREREG_FOLLOWUP1.md` remains byte-for-byte unchanged; both
preregistration hashes are recorded in the corrected manifest.
