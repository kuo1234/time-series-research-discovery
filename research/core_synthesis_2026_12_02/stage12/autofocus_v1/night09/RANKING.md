# NIGHT09 point rankings

`ranking.predict(x)` scores all points of one file, higher first. Inputs are
finite float64 vectors of equal length T. Original Bi `boxes` must be integer
pairs `0 <= start < stop <= T`; they are validated but never used to weight
or mask points. There is no training, cross-file reference, raw series,
metadata, label, official window or threshold search.

For each nonconstant map, `R(v)` is the within-file midrank
`(# strictly below v + 0.5 * # equal to v) / T` at each point. A constant
map contributes zero. All operations below are pointwise except ranks and
M2 scale estimation.

- Long evidence `L = (R(deep) + min(R(c), R(c2))) / 2`. The cached W240
  and W480 maps must agree for their contribution. Reusing W240 for missing
  W480 is neutral. The deep distance is already minimized across views.
- Short evidence `S = min(R(fine), R(local)) * (1 + I) / 2`, with
  `I = R(ink)` where signed prominence is positive, zero elsewhere. Ink can
  strengthen W60/L4 agreement, not create a peak by itself.
- **C1** starts at `L` and lets short evidence fill at most half the remaining
  range: `L + (1 - L) * S / 2`.
- **C2** takes `max(L, S)`: either branch can win without the other's support.
- **C3** adds `std(d) * C2` to the raw M2 score `d` (population standard
  deviation; use one unit for constant M2; saturate at float64 maximum).

C1 and C2 never fall below L; C3 never falls below M2 plus its scaled long
contribution. These are **score floors**, not guarantees about relative
rank, top-k membership, downstream smoothing, alarms or event coverage.
Midranks can reward small fluctuations on quiet files and ties can dilute
broad plateaus. Long and short refer to the input views, not inferred event
durations. Scores are not calibrated or comparable across files.

NumPy only; O(T log T) time and O(T) working space for the maps. Run
`python test_ranking.py` for synthetic controls and input checks.
