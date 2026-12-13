# G1″：固定警報數下的 prompt 探索與一次驗證

探索勝出：**P3**。驗證集組等權唯一事件召回差（相對 B0，95% CI）： **+0.0005 [+0.0000, +0.0016]**。

探索用 manifest v2 的全部 64 包（D+C），與 G1′ 僅看 D 的主要分析不同。先用探索集組等權召回增量挑最高者，同分依較低組等權 R_del′、再依 prompt 編號。選定後才抽驗證資料，只跑勝出者一次。探索數字有選擇偏差。

驗證用 P5，排除 v1/v2 的全部來源組，沿用 label-free 抽樣程式，seed 20261214。以 PCW_x30 的 1% 與 5% 選擇器建構兩層，候選按 NMS 後的視窗平均分數排名。兩集序列與來源組均無重疊。驗證序列從未用於前次 VLM 呼叫，但曾納入 G0′ 全池描述；這是 DEV 內部留出驗證。每階段預測完成後才接回 G0′ 的事件範圍與 B1′ robust-z 排名。

使用 Qwen/Qwen4-35B-A3B-FP8、temperature 0、關閉思考模式，所有 prompt 都有全局圖、局部圖與數值。P0 原版；P1 明示異常任務與圖示；P2 增加數值解釋；P3 增加層級與排名；P4 使用相同資訊，輸出依候選順序排列的 0–10 整數，程式按分數取前 k，同分取 PCW 排名較前者。P4 無證據不足退回 B0 的提示；所有組的技術解析錯誤才整包退回 B0。

召回差以比例表示，組等權先算每包再平均到組，pooled 直接合併事件。R_del′ 是 B0 原有命中被丟失的比例，組等權只含有原命中的組。區間為配對組級 bootstrap 10,000 次、seed 20261213 的描述性 95% CI，未校正多重比較。

## 探索：64 包，48 組，5412 個事件

| 臂 | 組等權召回 | 對 B0 差 [95% CI] | pooled 差 | 新增 / 丟失 | R_del′ 組等權 | 丟失 / B0 命中 | 受影響組 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.4857 | +0.0000 [+0.0000, +0.0000] | +0.0000 | 0 / 0 | 0.00% | 0 / 360 | 0 |
| B1_prime | 0.4550 | -0.0307 [-0.1000, +0.0331] | -0.0031 | 146 / 163 | 24.45% | 163 / 360 | 19 |
| P0 | 0.4674 | -0.0184 [-0.0747, +0.0281] | +0.0011 | 86 / 80 | 12.82% | 80 / 360 | 10 |
| P1 | 0.4566 | -0.0291 [-0.0927, +0.0292] | -0.0020 | 155 / 166 | 21.25% | 166 / 360 | 16 |
| P2 | 0.4757 | -0.0100 [-0.0677, +0.0387] | -0.0028 | 90 / 105 | 11.14% | 105 / 360 | 9 |
| P3 | 0.4961 | +0.0104 [+0.0000, +0.0312] | +0.0002 | 1 / 0 | 0.00% | 0 / 360 | 0 |
| P4 | 0.4570 | -0.0287 [-0.0889, +0.0230] | -0.0041 | 97 / 119 | 19.05% | 119 / 360 | 16 |

## 驗證：64 包，48 組，4688 個事件

| 臂 | 組等權召回 | 對 B0 差 [95% CI] | pooled 差 | 新增 / 丟失 | R_del′ 組等權 | 丟失 / B0 命中 | 受影響組 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0.4844 | +0.0000 [+0.0000, +0.0000] | +0.0000 | 0 / 0 | 0.00% | 0 / 279 | 0 |
| B1_prime | 0.4621 | -0.0223 [-0.0682, +0.0170] | +0.0064 | 152 / 122 | 24.17% | 122 / 279 | 17 |
| P3 | 0.4849 | +0.0005 [+0.0000, +0.0016] | +0.0026 | 20 / 8 | 1.62% | 8 / 279 | 2 |

驗證 P3 − B1′：組等權 +0.0228 [-0.0167, +0.0688]；pooled -0.0038。

P3 的 ID 集合與 B0 完全相同：探索 62/64 包、驗證 61/64 包。探索集觀察到零錯刪不代表母體風險為零。驗證的兩個組等權差值區間都包含 0，沒有明確證據優於兩個對照。

## 同圖換提示與重複一致性

固定 8 包各重複一次，選取集合完全相同 38/40。不同 prompt 的 10 對 × 64 包中，完全相同 390/640，平均 Jaccard 0.7236。按包等權計算 ID 集合交集 / 聯集；重複呼叫不計入召回。

| 比較 | 集合完全相同 | 平均 Jaccard |
|---|---:|---:|
| P0 | 8/8 | 1.0000 |
| P1 | 7/8 | 0.9062 |
| P2 | 8/8 | 1.0000 |
| P3 | 8/8 | 1.0000 |
| P4 | 7/8 | 0.9583 |
| P0-P1 | 45/64 | 0.7928 |
| P0-P2 | 45/64 | 0.7832 |
| P0-P3 | 41/64 | 0.6956 |
| P0-P4 | 32/64 | 0.6690 |
| P1-P2 | 48/64 | 0.8133 |
| P1-P3 | 34/64 | 0.6309 |
| P1-P4 | 32/64 | 0.6842 |
| P2-P3 | 44/64 | 0.7707 |
| P2-P4 | 37/64 | 0.7440 |
| P3-P4 | 32/64 | 0.6529 |

## 執行紀錄

探索 320 + 重複 40 + 驗證 64 = 424 次，fallback 0 次。kuo 服務監控最低可用 RAM 25.93 GiB，最高 GPU 合計比例 0.700。服務已停止，8000 埠已關閉。服務 GPU 程序已退出；共享主機可用 RAM 從啟動前 118.43 GiB 到關閉後 102.66 GiB，未回到基準值的 2 GiB 以內，無法從主機總量確認記憶體全數歸還。沿用內網 TLS 與 API key，未設主機防火牆。逐包選擇、P4 評分與分層候選見 `G1PP_REPORT.json`。

## 實際 system prompts

### P0

Select exactly k distinct candidate IDs from the supplied candidate set for this complete time-series packet. Use only the supplied intervals, numeric measurements, and charts. The listed baseline IDs are the current B0 alerts; if evidence is insufficient, return those baseline IDs. Do not create or edit candidate intervals. Return only a JSON object with the form {"selected_candidate_ids":["..."]}, containing exactly k IDs.

### P1

You are a time-series anomaly detection analyst. Each candidate is a time interval. Identify intervals most likely to contain a real anomaly. The whole-series chart shows the global context and marked candidates. Each independently scaled crop highlights one interval with up to 240 samples of context on either side. Compare shape and dynamics to normal patterns, not just amplitude. Choose exactly k distinct IDs most likely to contain anomalies. If evidence is insufficient, keep the listed baseline alerts. Return only JSON {"selected_candidate_ids":["..."]}.

### P2

You are a time-series anomaly detection analyst. Each candidate is a time interval. Identify intervals most likely to contain a real anomaly. The whole-series chart shows the global context and marked candidates. Each independently scaled crop highlights one interval with up to 240 samples of context on either side. Compare shape and dynamics to normal patterns, not just amplitude. candidate_id links the interval and crop; evidence_id identifies its measurements. reference_n counts finite samples in the surrounding context excluding the interval. reference_median is its typical level, reference_mad the median absolute deviation, reference_iqr the interquartile range. max_abs_robust_z is the largest absolute departure inside the interval from that median, scaled by 1.4826*MAD (IQR/1.349 if MAD is zero). Larger means more extreme, not necessarily anomalous. missing_fraction is the missing share inside the interval. Null means unavailable. Choose exactly k distinct IDs most likely to contain anomalies. If evidence is insufficient, keep the listed baseline alerts. Return only JSON {"selected_candidate_ids":["..."]}.

### P3

You are a time-series anomaly detection analyst. Each candidate is a time interval. Identify intervals most likely to contain a real anomaly. The whole-series chart shows the global context and marked candidates. Each independently scaled crop highlights one interval with up to 240 samples of context on either side. Compare shape and dynamics to normal patterns, not just amplitude. candidate_id links the interval and crop; evidence_id identifies its measurements. reference_n counts finite samples in the surrounding context excluding the interval. reference_median is its typical level, reference_mad the median absolute deviation, reference_iqr the interquartile range. max_abs_robust_z is the largest absolute departure inside the interval from that median, scaled by 1.4826*MAD (IQR/1.349 if MAD is zero). Larger means more extreme, not necessarily anomalous. missing_fraction is the missing share inside the interval. Null means unavailable. Tier T1 denotes current alerts at 1% budget, T2 additional candidates at 5%. pcw_rank is the descending rank of the PCW window mean among retained candidates (1 strongest). Use it as a prior, not ground truth. Choose exactly k distinct IDs most likely to contain anomalies. If evidence is insufficient, keep the listed baseline alerts. Return only JSON {"selected_candidate_ids":["..."]}.

### P4

You are a time-series anomaly detection analyst. Each candidate is a time interval. Identify intervals most likely to contain a real anomaly. The whole-series chart shows the global context and marked candidates. Each independently scaled crop highlights one interval with up to 240 samples of context on either side. Compare shape and dynamics to normal patterns, not just amplitude. candidate_id links the interval and crop; evidence_id identifies its measurements. reference_n counts finite samples in the surrounding context excluding the interval. reference_median is its typical level, reference_mad the median absolute deviation, reference_iqr the interquartile range. max_abs_robust_z is the largest absolute departure inside the interval from that median, scaled by 1.4826*MAD (IQR/1.349 if MAD is zero). Larger means more extreme, not necessarily anomalous. missing_fraction is the missing share inside the interval. Null means unavailable. Tier T1 denotes current alerts at 1% budget, T2 additional candidates at 5%. pcw_rank is the descending rank of the PCW window mean among retained candidates (1 strongest). Use it as a prior, not ground truth. Score EVERY candidate independently from 0 (normal) to 10 (clearly anomalous). Return only JSON with one integer per candidate in the supplied candidate order, e.g. {"scores":[2,9,4]}. Do not select IDs yourself.
