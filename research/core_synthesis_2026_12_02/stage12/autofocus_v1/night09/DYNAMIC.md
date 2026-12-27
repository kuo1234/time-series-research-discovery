# NIGHT09 dynamic candidates

`dynamic.propose(x)` returns `{'B1': (longs, shorts), ..., 'B4': (longs, shorts)}`. Each list contains Python integer center times in priority order, with no quota or minimum. The function reads only `c`, `c2`, `deep`, `d`, `fine`, `local`, `ink`: equal-length, finite 1-D float64 arrays. Supply `c2=c` when the second coarse map is unavailable. Shape, dtype and finiteness are checked even for sequences shorter than five, which have no legal reviews. `boxes` is ignored; supplementation happens outside this function.

## Scores and thresholds

Normalize each map over the whole sequence: subtract its median, divide by 1.4826 times MAD, clip to [0,12]. Before these operations divide by max absolute magnitude (at least float64 `tiny`) for arithmetic safety. If MAD is zero use the largest positive deviation divided by 12; floor the denominator at 1e-12 in rescaled units. Flat maps give zero. Nonpositive signed `ink` cannot vote.

- Long experts: pointwise minimum of normalized `c` and `c2` (one vote even on fallback), and normalized `deep`. For each, score `[p-30,p+31)` by the minimum of its 47 contiguous 15-sample means. A single isolated peak cannot supply sustained evidence.
- Short experts: normalized `d`, `fine`, `local`, `ink` at the same center. Only centers with a full `[p-2,p+3)` review are scored.

| Arm | Evidence | Inclusive threshold |
| --- | --- | --- |
| B1 | strongest expert | 3.5 long, 5 short |
| B2 | both long or at least three short experts | 3 per agreeing expert |
| B3 | mean of two strongest experts | 3 + 0.5 log2(j), for the j-th new review in that list, starting at j=1 |
| B4 | same consensus as B2 | sqrt(2 ln(100 n)), n = sequence length |

B3 charges an increasing marginal review cost. Suppressed peaks do not count. At the first insufficient gain, all remaining scores are no higher, so stop. B4 scans against a sequence-wide threshold: no crossing anywhere yields two empty lists. The length penalty is a heuristic, not a calibrated false-positive guarantee. A short crossing never unlocks a long proposal.

## Selection and limits

Take local maxima on each legal center domain (one-sided at boundaries), using the lower midpoint of each maximal plateau. Sort descending by score, earlier time first on ties. Greedily accept long centers at least 61 samples apart. Lock all long lists before scoring shorts. Require short centers at least five samples from every previously accepted center in that arm, including longs. A distinct short review can lie inside long support but cannot overlap its five-sample review. Complexity is O(n log n) time and O(n) space with fixed windows. Run `python test_dynamic.py` for synthetic checks.

These rules are retrospective and untrained. Correlated maps can agree on noise; zero-MAD scaling can amplify small or repetitive excursions. Broad events can shift the median or yield only one plateau center. Clipping can tie different amplitudes; exact-time consensus can miss misaligned peaks. No arm guarantees a bounded review count independent of sequence length.
