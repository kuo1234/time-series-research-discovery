# Root verification

Read upstream `align_anomaly_vector` and `g1_pilot_metrics.labels` from remote
owning sources and compared their semantics with the audit runner. For selected
valid timestamp intervals the inclusive searchsorted label mapping agrees, and
stitched-vector interpolation plus tail linear extrapolation agrees.

Independently loaded the ten persisted aligned-array NPZ files locally and
recomputed point AP, AUROC, covered-only AP and covered-only AUROC for all sixty
method/series rows with sklearn. All 240 comparisons matched CSV within 1e-9.
This checks metric calculations, not original encoder inference or data provenance
beyond the recorded hashes. No statistical independence or novel-method assertion.
