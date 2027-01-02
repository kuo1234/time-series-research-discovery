# NIGHT04 — independent latent memory proposals

`memory.propose(st, column, ok)` uses only W60 starts, finite float32 column embeddings (`L4`, `L8`, `L12`: N × 15 × 896), and the supplied legal-center mask of length T. Inputs are not modified. No fitting, old peaks, scores, labels, file identifiers, or random draws.

- **MEM**: sort starts and take up to 48 evenly spaced window indices including both ends. Exclude references with `abs(start - ref_start) < 60`. Re-normalize the vertically pooled vectors (norm floor `1e-12`). At each column compare to the **same column** in each remaining reference, preserving patch position. Rarity is `1 - max_ref(mean_layer(cosine))`, clipping similarity to [−1, 1]. A match must explain all three layers jointly. A window with no disjoint reference has priority −1, below all measured rarities.
- **HALF**: move each MEM column's four points forward by `T // 2` modulo T **before** checking legality. Do not roll the mask or the two selected centers.
- **L4**: identical bank and exclusions, with only the L4 cosine.

Column `j` begins at `st[i] + 4*j`. Try offsets `1, 2, 0, 3` in order (nearest to 1.5, earlier tie), skipping columns with no legal point. Keep the maximum rarity at each proposed point. Choose the highest remaining score twice, breaking ties by earlier time and removing the selected `p // 60` cell after each choice. If coverage is insufficient, the earliest legal point in any remaining cell fills the budget. Each list has exactly `min(2, number of cells containing True)` Python integers.

NumPy CPU only; no GPU allocation. Sorting costs O(N log N); matching uses at most 48 references per query and 256 queries per batch, never a full-length pairwise search. Selection is O(15N + T). Run `python -I test_memory.py` in an environment with NumPy installed.
