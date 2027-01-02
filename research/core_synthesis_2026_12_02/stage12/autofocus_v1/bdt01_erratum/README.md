# BDT01.1 — only the unpermutable field

The immutable `a0103dc6` release had two counters inside the R-MOVE slot loop instead of the valid-strata loop. Use this supplement for `random_controls.csv`. The full corrected evaluator is `metrics.py`. Original manifest, ZIP, decisions, and all 600 predictions per pair of panels are unchanged. No new cases were scored. The original host used `erratum.py` to read sealed random decision receipts, recount independently from the sealed full alternative rankings by file and stratum, and require both counts to agree. No labels or new proposals. Public readers can compare with the original aggregate table; verifying stratum membership itself needs private traces.

|panel|arm|old|corrected for each of 100 repetitions|
|---|---|---:|---:|
|U350|R-POS|25|960|
|U350|R-ALT|21|955|
|U279|R-POS|24|843|
|U279|R-ALT|21|839|

400 changed entries, one column only. R-MOVE stays 957 / 840. Zero changes to any other cell, efficacy, matching, or stopping decisions.
