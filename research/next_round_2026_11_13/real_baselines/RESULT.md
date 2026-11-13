# Existing real-data baseline audit

Exploratory re-evaluation, selected by the first five lexicographic filenames in
each dataset index before metric inspection. realAdExchange has five available
files; Yahoo A3 is a synthetic benchmark, not an additional real-source result.
No new model is proposed here. Original/FIXED and OEWK use existing saved outputs.

| Dataset (5 series each) | ORIG | FIXED | OEWK k3 | Difference | Median residual | Seasonal lag residual |
|---|---:|---:|---:|---:|---:|---:|
| NAB realAdExchange | .3751 | .3547 | .3568 | .1286 | .1186 | .1431 |
| Yahoo A3 synthetic | .0838 | .0981 | .1067 | .5937 | .5585 | .5725 |

Mean per-series unadjusted point AP. Full per-series AP/AUROC and raw aligned
arrays are retained. No point adjustment, score smoothing or label-selected
thresholds. Seasonal period is estimated from the full series without labels;
it is a transductive baseline, not an online causal result. Zero-prefix seasonal
scores and w7 median residual are explicit simple controls, not an exhaustive
strong numerical benchmark.

The seasonal baseline and covered-span sensitivity were added after inspecting
the initial difference/median comparison; treat the entire study as exploratory.
The result tables were extended, not a new independent confirmation. Removing
extrapolated tails gives realAdExchange AP .3776/.3582/.3618 for ORIG/FIXED/OEWK,
so the ordering is unchanged. NAB event windows are broad tolerance annotations,
not exact affected-sample support; these metrics cannot establish fine localization.

Root independently read the upstream alignment and label functions and recomputed
all 60 method/series rows × four metrics from persisted arrays (tolerance 1e-9).
Artifact hashes are saved. The reported 0.136 s is audit I/O and CPU calculation,
not pretrained model extraction/inference cost. Windows are not independent n;
no significance claim is made from these five selected sequences.

Implication: numerical spike sensitivity dominates this small A3 sample, while
visual matching retains useful benchmark-ranking information on this real source
relative to the three simple controls. This motivates real contextual-anomaly
experiments; it does not prove a novel detector, shallow-layer benefit, or a
universal visual advantage. Original ViT4TS must remain a baseline: OEWK does not
beat it on the aggregate here.
