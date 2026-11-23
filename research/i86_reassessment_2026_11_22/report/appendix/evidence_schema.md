# Evidence-map row schema (CSV, UTF-8, one row per substantive claim)

row_id            short id, e.g. EA-012 (early) / EB-034 (late)
chain             study name as used in the repo (Phase R, G1, E-ENC, E-EXPAND, MM-2, MM-D, PPM/PXE, I65 M-G0, PAPER11-C, MA-P0, SCALE-P0, DX-1, PXD-1, E-READ, E-CAUSE, Q-B, Q-BF, ...)
claim             the claim in one sentence, as the evidence supports it (not as later summaries phrase it)
direction         positive | negative | null_inconclusive | technical_flaw | correction_erratum
estimate          main number(s) with CI and metric, e.g. "dVUS +0.068 [0.04,0.10]"
metric            VUS-PR | point AP | AUPRC | F1-max | event AUC | label-free | ...
data_scope        families/benchmarks and split (e.g. "NAB+NASA DEV non-Yahoo 65 series")
n_units           n series / events / clusters actually used
evidence_tier     synthetic | exposed_read_data | same_source_holdout | external_owner_source | source_independent_confirm
layer             representation | rendering | memory_scoring | readout_aggregation | temporal_support_scale | evaluation_metric | alert_decision | stage2_vlm | training_adaptation | data_quality | multichannel
failure_scope     method_failed | hypothesis_refuted | inconclusive | supported_scoped | not_applicable
mechanism_status  confirmed_controlled | consistent_not_isolated | post_hoc_interpretation | confounded_unidentified | not_a_mechanism_claim
preregistered     yes | no | partial (amendment / post-hoc addendum)
source_pr         PR/Issue number(s)
source_commit     commit SHA(s) holding the result (short SHA ok)
source_file       repo path(s) of the protocol/result/table
later_status      overclaimed_later | erratum | superseded | still_valid | unknown  (+ where)
notes             confounds, caveats, exposure, anything a strict reviewer must know
