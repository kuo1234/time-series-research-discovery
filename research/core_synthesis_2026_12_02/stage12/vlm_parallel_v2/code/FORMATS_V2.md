# v2 files and columns

All private paths are below `private/`, `<s>` is dev, confirm or U. Every directory or batch has a `SEAL.json` with the SHA-256 of each member. Positions are zero based and half open, and stay private.

|file|content|
|---|---|
|`synth/<s>/*.csv`|truth: manifest, events, T4/T5 pairs with a unique `group_id`, expected answers of FR, FG, FL|
|`n0/<s>/<key>.npz`|`a`, `H__<d>`, `thr/seg/peak__<d>__<alpha>`, identical to v1|
|`pseg/<s>/segments.jsonl`|scheduled segments, interval I, query centres with their admissible reference centres|
|`zoom/<s>/<key>.npz`|`W<30,60,240>__<alarm>`: score on I. A missing member means unavailable|
|`cands/<s>/cands.jsonl`|per source A, Z240, Z60, Z30: all legal maxima, spaced maxima, top three, edge flags, `best_any`, `best_far`; `k3`, `k4` common counts|
|`queue/<s>/<batch>.jsonl`|sealed questions of batch R, P, L, audit, smoke with image digest|
|`answers/<s>/<batch>.index.jsonl`|decision per question. `action`: R1, R2 evidence -1, 0, 1; G 1 = add; L chosen point or null|
|`pred_r/<s>/<key>.npz`|`H__<m>__<d>`, `thr/seg__<m>__<d>__<q>__<alpha>`, `peak__<m>__<d>__<q>__<rule>__<alpha>`|
|`pred_p/<s>/<key>.npz`|`padd__<m>` one added point or -1 per N0 Bi 0.1 segment, `peaks__One_<source>`|
|`eval/<s>/`|per-file tables, `agg_*.csv`, `zgate.json`, `agg.json`|

Status of an answer: ok, abstain (a legal unsure), conflict (R2 backgrounds disagree), contradiction (legal codes without a defined action), and the technical failures invalid, no_http, timeout, other.

Public tables use `method`, `threshold` (q0, q2, qG), `peaks` (Amax, Anchor), `direction`, `alpha`, `stage`. R2-std is R2 with q2 and Amax. R2-op is R2 with qG and Anchor. The nine rank metrics belong to a curve, so their `threshold` is empty. In `paired.csv` percentages are in points (`pp`) and counts are counts.
