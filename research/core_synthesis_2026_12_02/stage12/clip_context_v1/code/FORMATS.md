# clip_context_v1: predictor output formats (agent A)

Written by `predict.py <stage>`, where stage is one of `dev`, `confirm`, `U`. Paths are relative to `$WORK/private`.
All coordinates are zero-based. Segments are half-open `[start, end)`.
Methods are `m ∈ {N0, ctx_center, ctx_flank, ctx_swap}` (G = ctx_center, C = ctx_flank, S = ctx_swap). Directions are `d ∈ {F, Bi}`. Alpha strings are `α ∈ {"0.1", "0.01", "0.001"}`.

## `pred/<stage>/<key>.npz` (D series and U; `np.savez`, no pickle)

| member | dtype / shape | meaning |
|---|---|---|
| `T` | int64 scalar | series length |
| `a__<m>` | float64 [T] | unsmoothed point score: `signals.vectors(grid, m, large, None, T, eu)["A"]`, where grid is `p` (N0) or the mixed P |
| `H__<m>__<d>` | float64 [T] | `nf.smooth(a, d)`: F = `ewm(span=max(1,T//100), adjust=True).mean()`; Bi = mean of forward F and reversed F |
| `thr__<m>__<d>__<α>` | float64 scalar | `mean(H) + ndtri(1-α) * std(H, ddof=0)` (`nf.q`) |
| `seg__<m>__<d>__<α>` | int64 [n,2] | maximal runs of `H > thr` (strict), half-open, ascending. A key with no alarm has shape (0,2) |
| `peak__<m>__<d>__<α>` | int64 [n] | first argmax of `a__<m>` inside each run |

Alarms come from the pinned `nf.alarms_from(H, a)`. `test_predict.py` checks this function against a literal implementation of EVALUATION §2.

## `diag/<stage>/<key>.npz` (`np.savez_compressed`)

W is the number of full windows, `1 + (T-240)//60`. Window w starts at `60w`. Grids are `[W,225]`, with flat index `i*15 + j`: i is the row (vertical), j the column (time).

| member | dtype / shape | meaning |
|---|---|---|
| `T`, `W` | int64 scalar | |
| `starts` | int64 [W] | window starts `60w` |
| `n_refs` | int64 [W] | n = number of legal references (`s ± 240m` inside the series), before subsampling |
| `n_used` | int64 [W] | references actually searched: `min(n,16)` if n ≥ 3, otherwise 0 |
| `fallback` | bool [W] | n < 3. G, C and S keep `p` for this whole window |
| `ref_starts` | int64 [W,16] | starts of the searched references, ascending, padded with -1 |
| `sel__G__start`, `sel__C__start` | int64 [W,11,3] | for centre columns j = 2..12 (axis 1, index `j-2`), the three chosen references' starts, in selection order `(cost, start, k)`. Fallback windows hold -1 |
| `sel__G__k`, `sel__C__k` | int64 [W,11,3] | chosen column k ∈ 2..12 (or -1) |
| `sel__G__cost`, `sel__C__cost` | float32 [W,11,3] | selection cost: g = D(j,k;r) for G; c = mean over u∈{−2,−1,1,2} of D(j+u,k+u;r) for C. NaN on fallback windows |
| `sel__S__kprime` | int64 [W,11,3] | S reads `k' = 2+((k-2+5) mod 11)` with C's (r,k). -1 on fallback windows |
| `p` | float32 [W,225] | original N0 P |
| `P_new__<m'>` | float32 [W,225] | new-branch P before mixing, `m' ∈ {ctx_center, ctx_flank, ctx_swap}`. NaN on columns 0, 1, 13, 14 and on fallback windows (not computed there) |
| `P_mix__<m'>` | float32 [W,225] | `P_test` actually scored: `0.5p + 0.5P_new` on columns 2..12 of non-fallback windows, an exact copy of p elsewhere |
| `quantile_levels` | float64 [9] | 0, .01, .05, .25, .5, .75, .95, .99, 1 |
| `q_a__<m>` | float64 [9] | quantiles of `a__<m>` |
| `q_P__<m>` | float64 [9] | quantiles of the scored grid (p for N0, `P_mix` otherwise) |
| `zero_vectors` | int64 scalar | count of all-zero token vectors (normalised to 0, so cosine is 0). Non-finite tokens abort the key |
| `token_sha256` | str scalar | SHA-256 of the float32 token bytes `[W,225,896]` (C order) |

## `pred/<stage>/M/<mkey>.csv` and `pred/<stage>/M.csv` (M mechanism test)

`M.csv` concatenates the per-mkey files in `keys_M.txt` order and keeps a single header. There is one row per (mkey, query_idx, bank, method): 4 queries × 2 banks × 4 methods = 32 rows per mkey.

Rendering and encoding: each 240-point array goes directly through the pinned `full()` with the fixed y-axis [0,1] (no normalize). Arrays are encoded once, in the order query0..3, bank0[0..15], bank1[0..15], in batches of 16. The last batch is padded with copies, so every image is encoded in a full batch. A query's tokens are therefore identical for both banks.

N0 uses `signals.distances` on 17 windows (the query plus that bank's 16 images), and its P row is the query's. G, C and S search only that bank's 16 images: all 16 are legal, with no subsampling and no fallback. The search covers every j and k, and the CSV reports column j = 7.

| column | meaning |
|---|---|
| `mkey`, `query_idx` (0..3, file order), `bank` (`bank0`/`bank1`), `method`, `n_refs` (16) | |
| `z` | main measurement. N0: mean over the 15 rows of N0 P at column 7. G/C/S: mean over the 15 rows of the pre-mix `P_new[:,7]` |
| `p_n0_col7` | N0 P column-7 mean for this query and bank (same value in all four method rows) |
| `mixed_col7` | column-7 mean of `0.5p + 0.5P_new`. Empty for N0 |
| `r1..r3`, `k1..k3`, `cost1..cost3` | the three selections at j=7, in selection order. r is the bank position 0..15 (the tie order uses this position as "start"). S repeats C's (r, k, cost). Empty for N0 |
| `kprime1..3` | S only: column actually read |
| `centre1..3` | D(7,k;r) at the selected (r,k). For S this is C's centre |
| `read1..3` | the D value that the method scores: G and C give D(7,k;r), S gives D(7,k';r) |
| `flank{t}_{m2,m1,p1,p2}` | D(7+u,k+u;r) for u = −2, −1, +1, +2 at selection t. G uses G's (r,k); C and S use C's |
| `query_img_sha256`, `query_tok_sha256` | SHA-256 of the query's float32 image [3,240,240] and of its tokens [225,896]. Equal across banks by construction |
| `bank_img_sha256`, `bank_tok_sha256` | the same for the 16 bank images and tokens, in bank order |
| `bank_centre_multiset_sha256` | SHA-256 of the sorted list of per-image SHA-256s of pixel columns 112..127 (patch column 7) over the 16 bank images |
| `query_out_of_range`, `bank_out_of_range` | number of input values outside [0,1] (these are clipped by the fixed axis) |

All floats are written with Python `repr` (round-trip exact).

## `pred/U/n0_replay.csv` (stage U only)

Columns: `key,T,windows,identical,max_abs`. These compare the new `a__N0` with the previous round's stored `"A"`, read through the pinned `scores.read($U_PREV/private/encode, meta)` (receipt-checked, no labels).

## `pred/<stage>/SEAL.json` (written last; every listed file and SEAL.json itself become mode 0400)

`utc`, `stage`, `plan`, `config` (the code SHA-256 of `readout.py`, `predict.py` and every loaded pinned module; weights and evaluator SHA-256; window, stride, batch and dtype; TF32 off; memory fraction; chunk; λ; input listing digests), `counts` (D and M keys, missing keys, windows, fallback windows, n bins 0/1/2/3/4–16/>16, zero vectors, file count), `n0_replay` (U only: keys, identical, max_abs), and `files` (path relative to `$WORK/private` → SHA-256 for every pred, diag and M file). An input with T < 240 is listed under `counts.missing` and has no files.

## Logs (`$WORK/logs/`)

- `predict_<stage>.jsonl`: one `series` event per key, with `encode_s`, `readout_s` (GPU readout, synchronised), `cpu_s` (distances + 4× vectors + alarms + writing, overlapped with the next encode), `seconds`, `gpu_peak`/`gpu_reserved` (bytes, per key), `rss_peak_kb` (process lifetime), `fallback_windows`, `n_bins`, file SHA-256s and, for U, `replay`. Resuming uses these receipts.
- `predict_<stage>_config.json` is the frozen configuration. A changed configuration refuses to resume.
- `tests_A.jsonl` holds the test results (param, expected, observed, error, status).
