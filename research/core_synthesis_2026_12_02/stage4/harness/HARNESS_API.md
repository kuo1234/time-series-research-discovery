# Stage 4 benchmark harness API

All scripts are Python 3.12-compatible. `s4_data.py`, `s4_vit4ts.py`,
`s4_baselines.py`, and `s4_metrics.py` are the shared implementation. Do not
put raw labels or per-point event locations in the local manifest.

## Data and manifest

```bash
python s4_data.py \
  --tsb-zip ~/vlm4ts_phase_r/e_expand/dl/TSB-AD-U.zip \
  --eva-csv ~/vlm4ts_phase_r/e_expand_smoke/exs/TSB-AD-U-Eva.csv \
  --ucr-zip ~/core2612/S3_DATA/ucr_raw/UCR_TimeSeriesAnomalyDatasets2021.zip
```

The loader builds the one-row-per-key manifest and writes label-bearing NPZ
records only under `~/core2612/S4_BENCH/data/series/`. Raw numeric SHA-256 is
over canonical little-endian float64 values; `z_sha256` is over population
z-normalized values. Duplicate matching prefers raw SHA-256, then normalized
SHA-256. `id` keeps both source namespaces; matching does not delete either
manifest row. Event intervals/labels are only in remote NPZ records.

Manifest fields include `id`, `dataset`, `family`, `T`, `train_end`,
event-count/length aggregates, both hashes, Eva/Tuning membership, and
`ucr_archive_match`.

## ViT4TS

The remote CUDA runner reads data NPZs, renders upstream 240-point windows at
stride 60, encodes once, and saves all arms and their diagnostics:

```bash
free -g  # owner-updated policy: do not start if available <20 GiB
python s4_vit4ts.py --dataset UCR-Archive-2021 --limit 3 --batch-size 32
```

Before a full run, use `--ids ...` to smoke-test and run parity selections.
`--min-views` / `--max-views` filter manifest records by rendered 240-point,
stride-60 window count before loading raw series. The current throughput
defaults are image batch 32, query batch 48, and reference batch 512. Each
successful output records these block sizes, scoring TF32 mode, and
`torch.cuda.max_memory_allocated()`. Scoring matmuls use fp32; optional `--tf32`
is confined to detector scoring and must pass the per-point/VUS-PR parity
tolerances before production use. Experimental `--tf32-refine` uses TF32 only
to screen references, then recomputes every candidate within a conservative
distance margin using IEEE FP32 before selecting k; it must still pass point
parity before production use. The frozen image encoder is unaffected.
When vLLM is absent, each process requires `free -g` Mem: available >=20 GiB,
respects a six-total-GPU-process limit and four S4_BENCH-process limit, and sets
`torch.cuda.set_per_process_memory_fraction(0.08)` before model allocation.
If vLLM reappears, it automatically reverts to the legacy >=10 GiB,
0.05-fraction, three-S4-GPU/two-S4_BENCH limits.
`torch.cuda.mem_get_info()` is logged as a GB10 reference only, not a gate.
Batch size is capped at 128. It refuses a planned forward
count above the cumulative 800,000 cap. Rendering uses global full-series
detrend/min-max and no extra end-aligned window. E-EXPAND's actual
`preprocess.py` entry point sets marker size to 0.1 (rather than
`draw_image`'s library default 2); the uncovered tail uses historical
linear interpolation/slope extrapolation.
Arms include `ORIG`, `FIXED`, `PONLY`, `ORIG_PONLY`, `FIXED_PONLY`,
`AP_k1_ovl`, and
`AP_k3_ovl`, plus `AP_k1_ovl_PC`, `AP_k3_ovl_PC`, `AP_k3_ovl_W`, and
`AP_k3_ovl_PCW`, `AP_k3_ovl_NWP`, and `AP_k3_ovl_NW`. Every AP arm writes point-level and per-view LMP and P-only
readouts (`score_<arm>` / `score_<arm>_PONLY` and matching `view_` keys),
float16 15×15 L/M/P distance grids, rendering metadata, and UCR layer-12
tokens only for `T <= 30,000`.

All geometry arms reuse the same encoded tokens, reference IDs, overlap
exclusion, cosine-distance/readout, and stitching. `PC` subtracts the P-token
mean at each patch position over all windows of that sequence, then applies
the pinned upstream linear mean-pooling masks to derive L/M. `W` applies
independent per-scale, sequence-global ZCA using
population covariance and shrinkage `lambda=0.1`; `PCW` performs the same
per-position centering/pooling followed by independent per-scale ZCA. The
per-series NPZ metadata also records layer-12 P `pos_var_share`, top-8 PCA variance ratio, and the
mean cosine of 8,192 seeded random token pairs. These operations use no labels.

The two view-nuisance arms estimate `Sigma_N = E[delta delta^T]/2` from only
that series' raw layer-12 P tokens. For each exact start offset `j*60` for
`j=1,2,3`, they pair all rows and valid columns after linear interpolation of
the co-located P token at column offset `3.75*j`. A fixed-seed sample of at
most 200,000 deltas is used, followed by symmetric inverse-square-root
whitening with `lambda=0.1` trace shrinkage. `NWP` subtracts each P position's
sequence-wide mean; `NW` instead subtracts the global P-token mean. Both derive
L/M by the pinned upstream linear mean-pooling masks and use the same k=3
references, overlap exclusion, readout, and stitching as `AP_k3_ovl`.
Diagnostics record `nuis_trace_ratio`, effective `nuisance_pair_count`, and
eligible `nuisance_pair_available_count`; all are label-free and require no
additional image forward.

OEWK references are all views for `n_views <= 1,500`; longer series use exactly
1,500 deterministic, uniformly spaced references selected by
`np.unique(np.linspace(0, n_views-1, 1500, dtype=np.int64))`. This rule is
label-free and is recorded per output. For each geometry and scale, query-patch
to reference-view minimum cosine distances are computed once; k=1 and k=3 are
selected from the same matrix. `--quantify-approx` additionally computes exact
`AP_k3_ovl` LMP and P-only scores for up to five series with 1,501–3,000 views.
Those exact-reference scores are stored as
`score_AP_k3_ovl_EXACT_REFERENCE[_PONLY]` so the remote metrics evaluator can
compare official VUS-PR without exposing labels to the runner.

`--unique-only` keeps all TSB-AD-U keys and drops matched UCR rows. If the
throughput forecast is within the approved budget, encode all UCR rows and all
350 Eva rows directly. If the forecast exceeds eight hours, wait for owner
direction; the proposed deduplicated ordering is Eva rows without a UCR raw
match, then UCR, then alias the 69 Eva raw matches from their UCR artifacts.
Both namespaces retain score artifacts; labels stay remote.
Alias metadata records the source key and zero target forwards; ID-seeded
random-token diagnostics retain the source key's seed and are marked as reused.

Remote output: `~/core2612/S4_BENCH/out/vit4ts/`. Remote ledger:
`~/core2612/S4_LEDGER/stage4_ledger.jsonl`; duplicate per-batch entries are
written to `~/core2612/S4_BENCH/out/ledger_local_pending.jsonl` for sync to
`stage4/ledger/stage4_ledger.jsonl`.

The S4_BENCH cumulative forward guard is 1,200,000, authorized by the main
model on 2026-12-06 because the Owner set no encode cap and the former 800,000
was a main-model quota. The runner records this authorization in run metadata.

## Frozen confirmation runner

`s4_confirm_run.py` is label-free and has no metrics/evaluator import. Its
`--dry-run` reads only INCART `numeric_npz/*.npz` with the exact `x`,
`record_id`, `patient_id`, `fs`, `train_end` schema and the verified MCM
manifest plus its `values/mcm/**/*.tsv` exports (exactly `Timestamp` and
`Value` columns). It records input/code/weight SHA-256 values, sequence groups,
and planned image forwards; it does not initialize the model or write scores.
MCM rows without a 240-point finite, non-degenerate series are listed as
excluded using only label-free manifest fields.

Scoring is opt-in via `--execute`. `--arms prereg` selects only `ORIG` and
`FIXED` (LMP/P-only), raw `AP_k3_ovl` and `AP_k3_ovl_PCW` (LMP/P-only), and
P-only `AP_k3_ovl_W` / `AP_k3_ovl_PC`; it skips k1, NW, and NWP scoring. The
confirmation run uses IEEE FP32 scoring. In this profile, its CPU baselines are
MatrixProfile, Sub_PCA, POLY, IForest, multiscale discord, NUM_knn1_m4, DIFF,
and train-prefix AB-join (not applicable to MCM, which has no protocol-defined
train prefix). The default `--arms all` remains available for DEV full runs.
The opt-in exploratory `--arms prereg_plus_rarity` adds
`AP_x05_ovl`, `AP_x10_ovl`, `AP_x30_ovl` and their `_PCW` variants, each with
LMP and P-only readouts. For each query the statistic is the mean of the
smallest `ceil(X * m_q)` allowed per-reference-window distances, where `m_q`
counts references remaining after temporal-overlap exclusion and is at least 1.
All X values share the same per-geometry query-patch/reference-window distance
matrix with k=3 (and k=1 as well when requested); this adds no image forwards.
`x05` with a selected count of 3 is the mean of the first three distances, not
the existing `k=3` third order statistic, so those outputs are not generally
equal.
For the complete DEV sweep, `s4_vit4ts.py --arms all_plus_rarity` preserves
the full existing DEV arm set (including k1, NW/NWP, PC/W) and adds the same
raw/PCW x05/x10/x30 arms. On raw geometry, requested k1, k3, and all X
statistics share one distance matrix. The DEV reader selects only ID, numeric
values, and input hashes from each NPZ; it does not materialize labels or
event metadata, and the manifest reader selects only label-free execution fields.
Before freeze/push, `--execute` additionally requires
the explicit `--owner-authorized-execute` override. It uses the same
`score_one` ViT4TS implementation, marker size 0.1, and `s4_baselines` CPU suite.
For split execution, `--defer-cpu-baselines` makes this process score ViT4TS only;
run `s4_confirm_cpu_worker.py` on the exact remaining ID lists. CPU workers cap
each BLAS/Numba pool at 1–3 threads, force `CUDA_VISIBLE_DEVICES=""`, skip
validated existing score artifacts, and refuse to overwrite an invalid artifact.
Baseline NPZ writes use an atomic replace so an interrupted worker leaves prior
completed series untouched.
The runner writes per-point score
NPZs and a provenance manifest only; it never reads a `sealed/` path and never
computes evaluation metrics. Without an owner override, wait until the model
has been frozen and pushed before passing `--execute`.

## CPU baselines

```bash
nice -n 10 env OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMBA_NUM_THREADS=6 \
  python s4_baselines.py --dataset UCR-Archive-2021
```

Default suite: TSB-AD `MatrixProfile`, `Sub_PCA`, `POLY`, `IForest`,
`KShapeAD`, `Sub_KNN`, plus multi-scale period discord, train-prefix stumpy
AB-join, `NUM_knn1_m4`, `lvl`, and `DIFF`. Scores are saved to
`~/core2612/S4_BENCH/out/baselines/`.

## Metrics

```bash
python s4_metrics.py
# Or evaluate a parity subset:
python s4_metrics.py --ids TSBADU::... TSBADU::...
```

The evaluator joins remote series and detector outputs; writes
`per_series_metrics.csv.gz`, dataset/family summaries, and run metadata under
`~/core2612/S4_BENCH/out/results/bench_v1/`. Sync these result tables to
`research/core_synthesis_2026_12_02/stage4/results/bench_v1/`.

The local, event-position-free manifest is
`research/core_synthesis_2026_12_02/stage4/data_manifests/dev_series_v1.csv`.
The reports and API are local to `stage4/agents/S4_BENCH/` and
`stage4/harness/`.
