# S12-FUSE Part V｜無標籤成本試跑（retry2）

日期：2026-12-17。目的只為估計 W240/S60 FP32 編碼與讀出成本；不是 Part V 帶標籤結果，也不取代全量的逐點 parity gate。

## 執行界線與輸入

- 主機：`kuo`（SSH hostname `spark-3994`）；Part V 全量也固定在 kuo，以便新編碼 L12 與 Stage 7 release FIX240 逐點比較，不搬到 lab。
- 樣本由 `cost_metadata.csv` 的 `id,T,train_end` 三欄按 `T` 遞減、ID 字典序選五筆。此清單不含 E 欄、標籤或結果；腳本只讀 `x`、既有 B0 分數作 parity，manifest 記錄 `labels_loaded: false`。
- 五筆是最長 metadata 樣本，不是隨機／代表性抽樣。五個 ID 中有兩個相同 raw-`x` SHA，因此只有四個不同的訊號位元組；計時只用於規劃，不外推為統計估計。
- dtype FP32；W=240、S=60；L12/L6 各跑 B0 與 OM-PERM 讀出；GPU per-process memory fraction 0.25。權重 SHA-256：`8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`，上游 commit `0be0fc5`。

## 結果

`cost.retry2.status` 為 `0`；`cost.retry2.log` 結尾為 `PASS: 5 unlabelled E0 samples`。五筆 L12-B0 對 S7 的 `max_abs_diff` 全為 0。

| ID | T | train_end | views | candidate windows | encode (s) | elapsed (s) |
|---|---:|---:|---:|---:|---:|---:|
| `TSBADU::331_UCR_id_29_Facility_tr_50000_1st_837400` | 900000 | 50000 | 14997 | 14163 | 479.2 | 3446.5 |
| `UCR2021::240_UCR_Anomaly_taichidbS0715Master_240030_884100_884200` | 900000 | 240030 | 14997 | 10996 | 459.5 | 3335.4 |
| `UCR2021::241_UCR_Anomaly_taichidbS0715Master_250000_837400_839100` | 900000 | 250000 | 14997 | 10830 | 458.3 | 3378.2 |
| `UCR2021::239_UCR_Anomaly_taichidbS0715Master_190037_593450_593514` | 897667 | 190037 | 14958 | 11790 | 462.7 | 3364.2 |
| `TSBADU::171_MITDB_id_2_Medical_tr_50000_1st_88864` | 650000 | 50000 | 10830 | 9997 | 346.9 | 2501.7 |

Per-sample elapsed median 3364.2 s (56.1 min), range 2501.7–3446.5 s; sum 16025.9 s (4.45 h). This is shared-host wall time: SHORT and LAYER were also running during the observed COST interval, so it is not an isolated latency benchmark.

| Stage | Median seconds [min, max] |
|---|---:|
| Encode | 459.5 [346.9, 479.2] |
| L12 PCW / B0 / OM-PERM | 109.1 / 1253.0 / 71.5 |
| L6 PCW / B0 / OM-PERM | 118.9 / 1245.4 / 77.5 |
| Peak CUDA allocated | 3,291,723,776 bytes |
| Peak process RSS | 50,712,973,312 bytes |

The largest measured costs were the L12 and L6 B0 scoring passes. End-of-run available host memory was 90,822,340,608 bytes; free GPU memory was 62,637,002,752 / 130,661,208,064 bytes. These five runs do not establish full-dataset runtime or memory bounds; full Part V must retain its preregistered resource checks and per-series parity stop.

## Reproduction and verification

On `kuo`, with the existing S12-X environment:

```bash
cd "$HOME/tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_X"
source env.sh
cd ../S12_FUSE/V
"$py" -B -m unittest -v test_cost_trial.py
"$py" -B cost_trial.py --output cost-output-reproduce
```

The output directory must not already exist; the trial is GPU-expensive and must only be rerun with resource authorization. Expected: four metadata-selection tests pass; the run emits five sample rows, five timing rows, `labels_loaded: false`, GPU memory fraction 0.25, and exact L12-B0 parity (`max_abs_diff` 0 for all five). To verify the collected run without rerunning: compare the SHA values in `manifest.json` to `samples.csv`, `timings.csv`, `cost_metadata.csv`, and `cost_trial.py`; confirm the encoder hash against `~/core2612/S7/code/encode_s7_tokens.py`; recompute `select_longest(cost_metadata.csv)` and compare to `samples.csv`; then check row counts, all five parity values, `labels_loaded`, and exit status. All checks passed for retry2; the repository-local `python3 -B -m unittest -v test_cost_trial.py` also passed (4 tests).

## Identity and SHA-256

| Artifact/input | SHA-256 |
|---|---|
| `cost_metadata.csv` | `30899f3f53e79608176188ec1d7efc4fec43f2d2358cddaaff5f186a47c2563e` |
| `cost_trial.py` | `9822544c18ff83ee40cf99436eb9387d7aca5233829ae7e0df61464d9b22b412` |
| S7 `encode_s7_tokens.py` on kuo | `11d6de9e7292919b29e4e91592c1e55ed5919c16a3b4ab80770d6c9d768f1243` |
| Weights | `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba` |
| `out/retry2/cost-output-retry2/manifest.json` | `82b5007b700824c1ca6e2b4ee55d969e678fbfb432faefd61db85b55b74c27fa` |
| `out/retry2/cost-output-retry2/samples.csv` | `06fff423e1b3817057a5a03bf563d2b2c7c769158786f9cca5eb56bf2aa654cd` |
| `out/retry2/cost-output-retry2/timings.csv` | `40e068e6a8241b1e392974bdde130ba319cc2c117cb6bcff467bcd246546bd40` |

`manifest.json` also carries the per-sample raw-x, L12-B0, and L6-OM-PERM hashes and the two output-file hashes.

## Earlier attempts

- `out/attempt0/`: exit 1 before sample selection; the remote copy lacked `S12_FUSE/L/series.csv`. No sequence or label was loaded.
- `out/attempt1/`: one sample completed its encoding, parity, and readouts, but writing `timings.csv` failed because a relative output path broke after the working-directory change. No labels were loaded.
- Both failure logs/statuses and the partial sample selection are retained. Retry2 fixes the metadata source and resolves the output path at startup; it completed all five samples with exit 0.
