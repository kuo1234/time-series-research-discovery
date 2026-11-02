# ECL historical prefix: provenance and fixed study contract

2026-10-24. Phase 0B, [owner instruction](https://github.com/kuo1234/time-series-research-discovery/issues/22#issuecomment-6381702362).
CPU only, no labels, weights, model forward, training or API. This branch is
independent of Draft #23 and does not modify its evidence or blocked gate.

## Source, permission and acquisition

- Publisher: [THUML Time-Series-Library dataset](https://huggingface.co/datasets/thuml/Time-Series-Library/tree/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/electricity),
  revision `2b66e59ee19dac8f6f19fb5d4997f289fdfea357`, `electricity/electricity.csv`.
- The pinned dataset card labels this forecasting derivative CC-BY-4.0 and identifies
  it as UCI Electricity. [Original UCI record](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)
  independently grants CC-BY-4.0. Attribution: Trindade, A. (2015),
  *ElectricityLoadDiagrams20112014*, UCI Machine Learning Repository,
  [DOI 10.24432/C58C86](https://doi.org/10.24432/C58C86), processed derivative
  distributed by THUML/TSLib. PNGs here are derived visualizations under that attribution.
- Source file is 95,581,762 bytes. Only HTTP range `bytes=0-8388607` was requested
  and returned as **206**, with `Content-Range: bytes 0-8388607/95581762`.
  No full benchmark/archive download or fallback was attempted. The fetcher rejects
  a server that ignores the range before reading its body.
- Fetched 8,388,608 bytes, prefix SHA256
  `891efca9374bee2854279a92ec95b57ebb3ebf74dfe4b5ca151174f9d1dba087`.
  Kept header and first 1,008 complete rows, 3,672,212 bytes, SHA256
  `59f52f83c02ba78a0c9178e1b2fd3b60660feabeee3201211d02d27ecc528f20`.
  This is a **subset hash**, not a verified full-file checksum.
- [Acquisition metadata](artifacts/acquisition.json) retains URL, revision, ranges,
  channel headers and attribution. Reproduce with `python tools/o2b_fetch_ecl.py <data-dir>`.
  The raw CSV remains outside Git, at
  `/home/p76141495/codex-research/o2-phase0b-20261024/data/ecl_prefix.csv` on `kuo`.

## What is known and what is not

Verified input: date column plus **321** numerical channels (`0` through `319`,
then `OT`); anonymous processed benchmark client series, not named industrial
sensors. The selected 1008x321 matrix is finite, nonnegative, contains 2,690 zero
values, and has no fit-constant channels. Missing values: zero in this prefix,
no imputation. All adjacent timestamps differ by exactly 3,600 seconds.

Observed timestamps are **2016-07-01 02:00:00** through **2016-08-12 01:00:00**.
Original UCI describes 370 clients in 2011–2014, 15-minute kW readings, late-created
clients encoded as zero, and daylight-saving aggregation artifacts. This derivative
has 321 columns and hourly timestamps outside those original years. We have **not**
verified original-meter ID correspondence, dropped-client selection, timestamp
relabeling, exact aggregation or whether the processed values are kW averages or
kWh totals. Do not repair timestamps, invent meter identities or equate this
derivative with the original raw series. The licensed publisher snapshot verifies
the numerical input used here; physical acquisition-time and unit conversion
provenance remain unresolved.

For grouping only, channels are treated as a common load-unit stratum with verified
hourly cadence, **an assumption about this processed benchmark**, not a unit audit.
No mixed-source or mixed-cadence grouping is performed. Results describe this
snapshot, not original-client physical redundancy. There are no trustworthy anomaly
labels, no normal-only certification, no event recall or TSAD evaluation. Zeros,
calendar structure and regime shifts may drive apparent similarity.

## Declared before running groupability / visibility

The root assigned this fixed plan before viewing groupability or raster results:

| Item | Fixed choice |
|---|---|
| Fit | rows [0,672), 28 hourly days: July 1 02:00 through July 29 01:00 |
| Historical holdout | rows [672,1008), 14 days: July 29 02:00 through August 12 01:00 |
| Similarity | Positive Spearman correlation with average ties, deterministic complete-link grouping; constants singleton; no lag search |
| Allowed configurations | rho 0.8 / 0.9 crossed with cap 2 / 4, four configurations total |
| Primary visualization | rho=0.8, cap=4, chosen before results; secondary configs describe sensitivity, not winner selection |
| Diversity proxy | Fit-only greedy farthest-point against maximum absolute correlation, starting with lowest active channel index; 50 channels; proxy is not official MLLM4TS selection |
| Random control | Fit-valid channel indices, seeded NumPy RNG 17, 50 without replacement |
| Coverage | Full 321-channel mother set; at most 50 whole natural groups, size-descending then lowest-ID order; never merge groups to meet budget |
| Raster | First 168 holdout samples, same times; 224 and 168 square canvases; fixed fit min/max and viewport [-0.5,1.5]; record saturation |
| Arms | SEP_C, similarity overlay, same-size-distribution seeded random overlay, real representative per group |
| Interpretation | Pixel/14- and 16-grid raster sensitivity only, no neural features or anomaly claims |

Holdout is separate in row custody, not an independent physical episode. Both
selection and scaler use fit rows only. Holdout refitting is used solely to report
membership drift; it is never substituted for frozen-fit evaluation groups. No
threshold, renderer or selection is chosen from future anomaly results. Fit/holdout
is a bounded historical example, not a seasonal stability or statistical power claim.

## Resource use

CPU execution on `ssh kuo` (`spark-3994`), in the dedicated `o2-phase0b-20261024`
directory, existing NumPy/Pillow/pytest. Grouping is only on 1008 rows and 321
channels, not a full-dataset scan. No Traffic auxiliary data, test labels, original
SWaT/HAI data, new libraries, weights, GPU calls or latency profiling are needed.
CLIP implementation/configuration audit is separately documented; source-level
input support is not measured latency or scorer compatibility.
