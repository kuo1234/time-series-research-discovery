# Stage 4 DEV 官方對照表（dev_core）

- 產生時間：`2026-12-08T06:38:19.777566+00:00`
- 範圍：僅 completed `dev_core` manifest 列出的 600 個 DEV logical IDs：UCR Archive 250 + TSB-AD-U 官方 Eva 350。
- DEV-A、DEV-B 均為已曝光開發資料；本分析明確讀取這 600 個 DEV label records。
- 輸入 allowlist 只從 `dev_core_manifest.json` 取得；未讀 INCART、MCM、Stage 1 CONFIRM 或任何 sealed 路徑。
- 指標 worker：3 個 CPU processes（外層以 `nice` 執行）；bootstrap：source-group paired bootstrap，10,000 次，seed=`20261208`。
- 官方主指標：TSB-AD `get_metrics` 預設 `version=opt, thre=250` 的 whole-series VUS-PR；sliding window 使用原始 x 的 `find_length_rank(rank=1)`。另列同一官方呼叫的 whole-series AUC-PR。
- 3 條 UCR 序列的 anomaly 起訖相同、實際 DEV label 全零；TSB-AD v1.5 `RangeAUC_volume_opt` 會因沒有 anomaly interval 而 `IndexError`。依官方套件同一 `basic_metricor.metric_PR` 保留 AUC-PR；VUS-PR 明確標為 `undefined_no_positive_events`（NA），不把 library crash 當成分數。
- 操作點：每序列只用 `train_end` 前正常訓練前綴分數的 99.5th percentile 作門檻；在後綴 test 區計算事件召回（±8 點容差）、point FAR、false episode 數及每千點率。episode 以 ≤8 點間隔合併。
- `FIXED_LMP` 是 FIXED 的 LMP readout；`FIXED_PONLY` 是 FIXED 的 P-only readout。raw/PCW 四臂只有 P-only 分數，因此第一項配對對比是 `RAW_k3 − FIXED_PONLY`（readout 相同）。
- 最強非視覺基線以全 DEV source-group macro VUS-PR 選定：**Sub_PCA**；各候選均值：`MatrixProfile`=0.3319, `Sub_PCA`=0.4218, `discord_multiscale`=0.3474, `NUM_knn1_m4`=0.3866。此選擇與比較均為描述性，不作獨立確認或多重比較推論。
- raw-SHA aliases：bootstrap 以 `groups_v1.csv` / `dev_split_v1.csv` 的 `group_id` 為來源組；69 個 alias/source 配對合併到 27 個來源組，確保同組抽樣。官方 Eva-350 文獻對照表仍保留原始 350 條系列，不刪除 69 個官方成員；其 paired CI 以 source groups 為 cluster。
- `TSB Eva UCR-linked` 分層定義為 TSB-AD-U 官方 Eva 中 `family=UCR`（70 條，其中 69 條 raw-SHA aliases）；`multi-event` 為其餘 Eva 序列中 `event_count>1`；`non-UCR other` 為其餘 Eva 序列。四類與 UCR Archive 互斥。
- DEV 分層的估計量為每來源組等權的 group macro；Eva-350 對文獻的點估計為 350-series arithmetic mean，CI 以來源組 cluster resampling 保留群內成員數。所有 paired CI 都在成對有效來源組上計算。
- 95% CI 為 bootstrap percentile interval；`positive/negative/tie` 只計來源組內配對差方向，不是 p 值；沒有顯著性或因果宣稱。
- 每序列 CSV 保留每個 logical ID 的分數列，因此同一 alias group 可有多個官方資料集列；推論時按來源組合併/抽樣。

## Cohort 盤點

| Split | 分層 | 序列數 | 合併後來源組數 |
|---|---|---:|---:|
| DEV-A | UCR Archive | 121 | 29 |
| DEV-A | TSB Eva UCR-linked | 30 | 16 |
| DEV-A | multi-event | 107 | 94 |
| DEV-A | non-UCR other | 61 | 56 |
| DEV-B | UCR Archive | 129 | 20 |
| DEV-B | TSB Eva UCR-linked | 40 | 11 |
| DEV-B | multi-event | 82 | 71 |
| DEV-B | non-UCR other | 30 | 30 |
| ALL DEV | 全部 | 600 | 295 |
| TSB-AD Eva | 官方 350 | 350 | 274 |

## TSB-AD 官方 Eva 350 整體（系列等權，whole-series）

| 方法 | VUS-PR | AUC-PR | VUS/AUC 有效數 | 事件召回 | point FAR | false episodes/test | false episodes/1k test points |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIXED_LMP | 0.5453 | 0.4690 | 350/350 | 0.7230 | 0.0400 | 29.1400 | 0.7511 |
| FIXED_PONLY | 0.4815 | 0.4039 | 350/350 | 0.6829 | 0.0239 | 35.6914 | 0.9043 |
| RAW_k3 | 0.5690 | 0.4813 | 350/350 | 0.7809 | 0.0419 | 27.2743 | 0.8302 |
| RAW_x30 | 0.5889 | 0.5029 | 350/350 | 0.7784 | 0.0405 | 26.8829 | 0.7611 |
| PCW_k3 | 0.5684 | 0.4895 | 350/350 | 0.7666 | 0.0516 | 31.0686 | 0.8999 |
| PCW_x30 | 0.6508 | 0.5609 | 350/350 | 0.8199 | 0.0577 | 27.5600 | 0.8864 |
| MatrixProfile | 0.3496 | 0.2559 | 350/350 | 0.6294 | 0.0325 | 55.7971 | 1.5494 |
| Sub_PCA | 0.4234 | 0.3742 | 350/350 | 0.5701 | 0.0678 | 28.4743 | 0.7567 |
| discord_multiscale | 0.3662 | 0.2708 | 350/350 | 0.6483 | 0.0329 | 53.7829 | 1.6819 |
| NUM_knn1_m4 | 0.4035 | 0.3208 | 350/350 | 0.7879 | 0.0152 | 48.3429 | 1.4097 |

## 全 DEV source-group macro

| 方法 | VUS-PR（95% 組級 CI） | AUC-PR（95% 組級 CI） | 事件召回 | point FAR | false episodes/test | false episodes/1k |
|---|---:|---:|---:|---:|---:|---:|
| FIXED_LMP | 0.5339 [0.4944, 0.5739] | 0.4510 [0.4116, 0.4898] | 0.7114 [0.6675, 0.7537] | 0.0404 [0.0321, 0.0497] | 32.3290 [22.4191, 43.9673] | 0.7381 [0.6360, 0.8512] |
| FIXED_PONLY | 0.4711 [0.4310, 0.5120] | 0.3851 [0.3474, 0.4239] | 0.6781 [0.6327, 0.7228] | 0.0245 [0.0194, 0.0305] | 38.5981 [26.8856, 51.9976] | 0.9094 [0.7840, 1.0446] |
| RAW_k3 | 0.5536 [0.5178, 0.5893] | 0.4592 [0.4246, 0.4943] | 0.7597 [0.7182, 0.7991] | 0.0426 [0.0345, 0.0518] | 30.8150 [19.2925, 45.1557] | 0.8200 [0.7003, 0.9503] |
| RAW_x30 | 0.5716 [0.5341, 0.6097] | 0.4807 [0.4444, 0.5176] | 0.7680 [0.7271, 0.8069] | 0.0410 [0.0332, 0.0502] | 30.1246 [19.4907, 43.2849] | 0.7494 [0.6453, 0.8643] |
| PCW_k3 | 0.5459 [0.5092, 0.5822] | 0.4599 [0.4241, 0.4965] | 0.7522 [0.7114, 0.7913] | 0.0530 [0.0430, 0.0642] | 35.3112 [22.2975, 51.5651] | 0.9184 [0.7747, 1.0724] |
| PCW_x30 | 0.6282 [0.5932, 0.6629] | 0.5294 [0.4941, 0.5656] | 0.7991 [0.7597, 0.8370] | 0.0590 [0.0482, 0.0705] | 31.6326 [19.9030, 46.5133] | 0.9011 [0.7526, 1.0622] |
| MatrixProfile | 0.3319 [0.2980, 0.3661] | 0.2403 [0.2124, 0.2694] | 0.6105 [0.5606, 0.6593] | 0.0320 [0.0261, 0.0385] | 61.9849 [41.6517, 86.0251] | 1.6291 [1.3911, 1.8873] |
| Sub_PCA | 0.4218 [0.3786, 0.4653] | 0.3758 [0.3329, 0.4186] | 0.5597 [0.5095, 0.6087] | 0.0681 [0.0533, 0.0846] | 31.6398 [20.4994, 44.5049] | 0.7464 [0.6189, 0.8821] |
| discord_multiscale | 0.3474 [0.3135, 0.3813] | 0.2504 [0.2216, 0.2807] | 0.6430 [0.5944, 0.6908] | 0.0328 [0.0263, 0.0401] | 58.4125 [39.8129, 81.1996] | 1.7077 [1.4791, 1.9567] |
| NUM_knn1_m4 | 0.3866 [0.3480, 0.4257] | 0.3002 [0.2700, 0.3314] | 0.7677 [0.7255, 0.8086] | 0.0150 [0.0103, 0.0214] | 51.1861 [37.6653, 66.8970] | 1.3383 [1.1541, 1.5335] |

## 主比較：VUS-PR paired source-group bootstrap

下表報告每來源組等權的平均配對差及 95% CI；正值表示方法 A 較高。DEV-A/DEV-B × 四分層的 8 列均保留，另列 ALL DEV。

| Population | 方法 A − 方法 B | 有效組數 | 平均差 | 95% CI |
|---|---|---:|---:|---:|
| 全部 DEV | RAW_k3 − FIXED_PONLY | 295 | 0.0825 | [0.0518, 0.1120] |
| 全部 DEV | PCW_k3 − RAW_k3 | 295 | -0.0077 | [-0.0298, 0.0151] |
| 全部 DEV | PCW_x30 − RAW_k3 | 295 | 0.0746 | [0.0569, 0.0928] |
| 全部 DEV | PCW_x30 − RAW_x30 | 295 | 0.0566 | [0.0362, 0.0776] |
| 全部 DEV | PCW_x30 − strongest baseline (Sub_PCA) | 295 | 0.2065 | [0.1606, 0.2536] |
| DEV-A / UCR Archive | RAW_k3 − FIXED_PONLY | 29 | 0.2746 | [0.1943, 0.3591] |
| DEV-A / UCR Archive | PCW_k3 − RAW_k3 | 29 | 0.1630 | [0.1099, 0.2207] |
| DEV-A / UCR Archive | PCW_x30 − RAW_k3 | 29 | 0.0345 | [-0.0197, 0.0870] |
| DEV-A / UCR Archive | PCW_x30 − RAW_x30 | 29 | 0.1489 | [0.0826, 0.2235] |
| DEV-A / UCR Archive | PCW_x30 − strongest baseline (Sub_PCA) | 29 | 0.2721 | [0.1623, 0.3834] |
| DEV-A / TSB Eva UCR-linked | RAW_k3 − FIXED_PONLY | 16 | 0.2477 | [0.1358, 0.3696] |
| DEV-A / TSB Eva UCR-linked | PCW_k3 − RAW_k3 | 16 | 0.1760 | [0.1010, 0.2583] |
| DEV-A / TSB Eva UCR-linked | PCW_x30 − RAW_k3 | 16 | 0.0679 | [-0.0205, 0.1575] |
| DEV-A / TSB Eva UCR-linked | PCW_x30 − RAW_x30 | 16 | 0.1718 | [0.0678, 0.2884] |
| DEV-A / TSB Eva UCR-linked | PCW_x30 − strongest baseline (Sub_PCA) | 16 | 0.3496 | [0.1972, 0.5116] |
| DEV-A / multi-event | RAW_k3 − FIXED_PONLY | 94 | 0.0307 | [-0.0191, 0.0827] |
| DEV-A / multi-event | PCW_k3 − RAW_k3 | 94 | -0.0995 | [-0.1405, -0.0612] |
| DEV-A / multi-event | PCW_x30 − RAW_k3 | 94 | 0.0808 | [0.0551, 0.1096] |
| DEV-A / multi-event | PCW_x30 − RAW_x30 | 94 | 0.0227 | [-0.0034, 0.0491] |
| DEV-A / multi-event | PCW_x30 − strongest baseline (Sub_PCA) | 94 | 0.1735 | [0.0978, 0.2518] |
| DEV-A / non-UCR other | RAW_k3 − FIXED_PONLY | 56 | 0.0972 | [0.0188, 0.1785] |
| DEV-A / non-UCR other | PCW_k3 − RAW_k3 | 56 | 0.0408 | [-0.0025, 0.0897] |
| DEV-A / non-UCR other | PCW_x30 − RAW_k3 | 56 | 0.0561 | [0.0098, 0.1060] |
| DEV-A / non-UCR other | PCW_x30 − RAW_x30 | 56 | 0.0512 | [-0.0071, 0.1103] |
| DEV-A / non-UCR other | PCW_x30 − strongest baseline (Sub_PCA) | 56 | 0.2565 | [0.1232, 0.3869] |
| DEV-B / UCR Archive | RAW_k3 − FIXED_PONLY | 20 | 0.2618 | [0.1648, 0.3672] |
| DEV-B / UCR Archive | PCW_k3 − RAW_k3 | 20 | 0.1287 | [0.0889, 0.1710] |
| DEV-B / UCR Archive | PCW_x30 − RAW_k3 | 20 | 0.0611 | [0.0291, 0.0970] |
| DEV-B / UCR Archive | PCW_x30 − RAW_x30 | 20 | 0.1429 | [0.0909, 0.2021] |
| DEV-B / UCR Archive | PCW_x30 − strongest baseline (Sub_PCA) | 20 | 0.2852 | [0.1681, 0.4150] |
| DEV-B / TSB Eva UCR-linked | RAW_k3 − FIXED_PONLY | 11 | 0.3205 | [0.1913, 0.4691] |
| DEV-B / TSB Eva UCR-linked | PCW_k3 − RAW_k3 | 11 | 0.1479 | [0.0970, 0.2060] |
| DEV-B / TSB Eva UCR-linked | PCW_x30 − RAW_k3 | 11 | 0.0838 | [0.0247, 0.1545] |
| DEV-B / TSB Eva UCR-linked | PCW_x30 − RAW_x30 | 11 | 0.1938 | [0.1072, 0.3001] |
| DEV-B / TSB Eva UCR-linked | PCW_x30 − strongest baseline (Sub_PCA) | 11 | 0.3010 | [0.1738, 0.4483] |
| DEV-B / multi-event | RAW_k3 − FIXED_PONLY | 71 | 0.0450 | [-0.0005, 0.0907] |
| DEV-B / multi-event | PCW_k3 − RAW_k3 | 71 | -0.0479 | [-0.0890, -0.0055] |
| DEV-B / multi-event | PCW_x30 − RAW_k3 | 71 | 0.1064 | [0.0638, 0.1503] |
| DEV-B / multi-event | PCW_x30 − RAW_x30 | 71 | 0.0562 | [0.0162, 0.0995] |
| DEV-B / multi-event | PCW_x30 − strongest baseline (Sub_PCA) | 71 | 0.1620 | [0.0826, 0.2456] |
| DEV-B / non-UCR other | RAW_k3 − FIXED_PONLY | 30 | 0.0167 | [-0.0950, 0.1275] |
| DEV-B / non-UCR other | PCW_k3 − RAW_k3 | 30 | 0.0287 | [-0.0195, 0.0833] |
| DEV-B / non-UCR other | PCW_x30 − RAW_k3 | 30 | 0.0528 | [-0.0001, 0.1104] |
| DEV-B / non-UCR other | PCW_x30 − RAW_x30 | 30 | 0.0158 | [-0.0558, 0.0881] |
| DEV-B / non-UCR other | PCW_x30 − strongest baseline (Sub_PCA) | 30 | 0.2082 | [-0.0018, 0.4157] |

## 來源組 macro VUS-PR 分層明細

| Split / 分層 | N series / groups | FIXED_LMP | FIXED_PONLY | RAW_k3 | RAW_x30 | PCW_k3 | PCW_x30 | MatrixProfile | Sub_PCA | discord_multiscale | NUM_knn1_m4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 全部 DEV | 600 / 295 | 0.5339 | 0.4711 | 0.5536 | 0.5716 | 0.5459 | 0.6282 | 0.3319 | 0.4218 | 0.3474 | 0.3866 |
| DEV-A / UCR Archive | 121 / 29 | 0.1568 | 0.0955 | 0.3701 | 0.2558 | 0.5331 | 0.4046 | 0.3534 | 0.1325 | 0.3901 | 0.0979 |
| DEV-A / TSB Eva UCR-linked | 30 / 16 | 0.1873 | 0.1197 | 0.3674 | 0.2635 | 0.5433 | 0.4353 | 0.3657 | 0.0858 | 0.3919 | 0.0832 |
| DEV-A / multi-event | 107 / 94 | 0.5734 | 0.5263 | 0.5570 | 0.6152 | 0.4575 | 0.6379 | 0.2849 | 0.4644 | 0.3189 | 0.4310 |
| DEV-A / non-UCR other | 61 / 56 | 0.6775 | 0.5831 | 0.6803 | 0.6853 | 0.7211 | 0.7364 | 0.3515 | 0.4799 | 0.3606 | 0.4690 |
| DEV-B / UCR Archive | 129 / 20 | 0.1767 | 0.0941 | 0.3559 | 0.2741 | 0.4846 | 0.4171 | 0.3186 | 0.1318 | 0.3277 | 0.1047 |
| DEV-B / TSB Eva UCR-linked | 40 / 11 | 0.2072 | 0.1228 | 0.4433 | 0.3333 | 0.5912 | 0.5270 | 0.4234 | 0.2261 | 0.4456 | 0.1691 |
| DEV-B / multi-event | 82 / 71 | 0.5928 | 0.5299 | 0.5750 | 0.6251 | 0.5271 | 0.6814 | 0.3325 | 0.5193 | 0.3407 | 0.4429 |
| DEV-B / non-UCR other | 30 / 30 | 0.6046 | 0.5482 | 0.5649 | 0.6018 | 0.5936 | 0.6177 | 0.4278 | 0.4095 | 0.4028 | 0.4036 |

## 指標定義與重現資訊

- 官方 metric 實作：`harness/s4_metrics.py::evaluate_one` → `TSB_AD.evaluation.metrics.get_metrics`；VUS-PR/AUC-PR 使用 `whole_series` scope。`agents/S4_MAIN/analyze_bench.py` 只彙總既有 `bench_v1` 長表且未涵蓋 dev_core 600-ID allowlist、Eva aliases 與本次交叉分層，因此本次以 `agents/S4_BENCH/analyze_dev_core.py` 作為等價計算/彙總器，直接重用官方 harness evaluator。
- 每序列 false episode 原始數由同一 `evaluate_one` episode merge / ±8 event-overlap 邏輯直接記錄；另列 `/1000 test points` rate。
- workers=`3`（上限 3），bootstrap replicates=`10000`，seed=`20261208`；輸出 per-series rows=`6000`。
- 資料使用範圍只有 DEV split labels 與 dev_core 分數；未載入或遍歷其他 benchmark / sealed 資料。

輸入 SHA-256：

- `dev_core_manifest.json`: `de903a2401803bdf563e8d38f574643cb755dff75157c301568f8d643111e62f`
- `dev_series_v1.csv`: `3ae502adbe19f7bc30ff7bf1d9e54b2bde1a272ca05a6052e7cfa1a8112f7616`
- `dev_split_v1.csv`: `c01e17421b4c6918577c10fe20db4872e409c1f2fb2ad55283af8f96d8a15573`
- `groups_v1.csv`: `24bc7a86fbdbeb32b117414389cd330461086b15b5dc476abbf74c877620fa29`
- `s4_metrics.py`: `accf58f95992c389a9af1653f9a59bc512613894aa754518c12f65b93302020e`
- `analyze_dev_core.py`: `3a6134e334daa636267a73c09621d69bd4eb21705482bc2748630f4fca5127af`

dev_core manifest SHA-256：`de903a2401803bdf563e8d38f574643cb755dff75157c301568f8d643111e62f`。

輸出：`S4_BENCH_DEV_per_series_metrics.csv`、`S4_BENCH_DEV_group_bootstrap.csv`。
