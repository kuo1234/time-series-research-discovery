# S4_ONLINE：線上零樣本視覺 TSAD 記憶庫實驗

## 摘要（事實與判讀）
- 【事實】DEV-A 固定樣本含 59 條多事件序列／59 組、20 條單事件 UCR／13 組；另有 3 個正常來源組、6 條機制玩具序列。
- 【事實】完成 85 條序列、850 個方法×序列列；實際 ViT forward 27,874 次，低於 150,000 上限。
- 【事實】所有數值主比較沿用 S4_MAIN lab 讀出及 VUS-PR(sw=100)、AUC-PR、top-1 ±100；組內先平均，再以 10,000 次 paired group bootstrap 計 CI。
- 【事實】按唯一來源組合併後 primary_all 為 71 組；原始 as-run bootstrap 將一個跨 cohort 重複來源組算成兩單位，已保留原檔並另提供修正版。
- 【事實】primary_all 中 ON_FULL−ON_K1 的 VUS-PR 差為 +0.0050，95% CI [−0.0007, +0.0121]；衰減 ON_M1−ON_K1 為 +0.0057 [−0.0007, +0.0149]。
- 【事實】閘門 ON_M23−ON_K1 的 primary_all VUS-PR 為 +0.0009 [−0.0015, +0.0034]；多事件略正、單事件 UCR 為 −0.0067 [−0.0118, −0.0025]。
- 【事實】離線 OFF_PCW_x30−ON_FULL 的 primary_all VUS-PR 為 +0.1046 [+0.0568, +0.1564]；離線方法可用整段序列參考，不能視為線上因果優勢。
- 【事實】PCW 的 ON_M23 在 79 條真實序列共擋下 236 窗、M3 接納 0 窗、235 窗到期；ON_FULL 同樣沒有 M3 接納。
- 【事實】22/59 條多事件序列的 `_tr_` 前綴含標註異常（942 個點、98/4,156 個 train windows）；主分析的這些記憶庫並非純正常參考。
- 【事實】排除任何含污染前綴的整個來源組後，保留 55 條／49 組；ON_FULL−ON_K1 為 +0.0031 [−0.0027,+0.0088]，OFF_PCW_x30−ON_FULL 為 +0.0904 [+0.0357,+0.1553]。
- 【事實】正常前綴 q99 補充操作點分析涵蓋 57 條／50 組；Primary-all 的 ON_K1／ON_FULL group-macro event recall 為 4.2%／5.3%，point FAR 為 0.34%／0.81%。未白化 raw 對照 recall 約 67%，但 FAR 約 4.7%。
- 【推論】目前證據不支持「衰減／隔離閘門普遍提升偵測」；效應小且依 cohort 反向，且多事件主結果受異常暖機參考污染，需以乾淨正常前綴重驗。
- 【限制】Own 使用整段序列線性 detrend＋min-max，且視窗長 240；前處理及視窗讀出均非嚴格逐點因果。
- 【限制】預先固定的漂移門檻只找出 1 個真實漂移來源組，漂移分層不足以作推論。

## 設計與執行

抽樣、超參數、漂移定義及 bootstrap seed 在分數計算前凍結於 `preregistration.md`。多事件、單事件及 toy 清單分別見 `sample_manifest.csv`、`toy_sources.csv`；分配統計見 `selection_metadata.json`。唯一跨 cohort 重複的來源組為 `G520d60c9514c`（一條多事件及兩條 UCR 序列），combined bootstrap 因而以 71 個全域 group 為單位；cohort-specific bootstrap 分別為 59 與 13 組。

固定的核心條件為 window=240、stride=60、marker=0.1、layer-12 P tokens、X=0.30；PCW 為 λ=0.1 shrinkage-ZCA、每 16 個新視窗 refresh；M1 半衰期 200 windows；M2 使用視窗 rarity 的 95th percentile、歷史 99th percentile 閘門；M3 條件為最近 8 視窗至少 6 個遭擋，隔離最久 8 視窗。詳細公式與 warm-up 規則見預註冊檔。

【事實】模型為 OpenCLIP ViT-B-16-plus-240、權重 SHA-256 `8fb26589…facba`、上游 `0be0fc5`；遠端裝置 NVIDIA GB10，啟動 available memory 72 GiB、5 個既有 GPU 程序、vLLM 不存在，每程序 memory fraction 0.08。GPU forward ledger 有 85 筆成功項目，合計 27,874 forward、2,525.65 GPU 秒。第一次啟動在 `row.T` 欄位讀取衝突時、任何 forward 前退出（0 forward）；修正後完成，無 OOM。執行版本與 package versions 見 `actual_run.json`。

實際方法為 `OFF_X_k3`、`OFF_PCW_k3`、`OFF_PCW_x30`、`ON_K0`、`ON_K1`、`ON_M1`、`ON_M23`、`ON_FULL`、`ON_K1_raw`、`ON_FULL_raw`。`raw` 表示不做 PCW whitening；OFF 方法使用整段序列非重疊 reference，僅作離線上限／控制。ON 方法不取未來視窗作 reference，但視窗分數仍使用其 240 點內容。

## 主要結果

下表為唯一來源組的 group-mean VUS-PR。主要差異與 CI 使用 `paired_group_bootstrap_corrected.csv`；正值表示左方法較高。

| Cohort | Groups | OFF_X_k3 | OFF_PCW_k3 | OFF_PCW_x30 | ON_K0 | ON_K1 | ON_M1 | ON_M23 | ON_FULL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 多事件 | 59 | 0.699 | 0.626 | 0.728 | 0.687 | 0.598 | 0.601 | 0.601 | 0.602 |
| 單事件 UCR | 13 | 0.410 | 0.685 | 0.577 | 0.351 | 0.549 | 0.578 | 0.543 | 0.565 |
| Primary all | 71 | 0.645 | 0.635 | 0.700 | 0.624 | 0.591 | 0.596 | 0.591 | 0.596 |

### 預註冊 paired comparisons：VUS-PR(sw=100)

| Cohort | 比較（左−右） | 平均差 | 95% group-bootstrap CI | 組數 |
|---|---|---:|---:|---:|
| 多事件 | ON_FULL − ON_K1 | +0.0040 | [+0.0001, +0.0081] | 59 |
| 多事件 | ON_M1 − ON_K1 | +0.0027 | [−0.0006, +0.0060] | 59 |
| 多事件 | ON_M23 − ON_K1 | +0.0025 | [+0.0001, +0.0052] | 59 |
| 多事件 | ON_FULL − ON_K0 | −0.0845 | [−0.1388, −0.0350] | 59 |
| 多事件 | OFF_X_k3 − ON_FULL | +0.0962 | [+0.0306, +0.1679] | 59 |
| 多事件 | OFF_PCW_k3 − ON_FULL | +0.0234 | [−0.0524, +0.1028] | 59 |
| 多事件 | OFF_PCW_x30 − ON_FULL | +0.1262 | [+0.0710, +0.1875] | 59 |
| 單事件 UCR | ON_FULL − ON_K1 | +0.0159 | [−0.0168, +0.0664] | 13 |
| 單事件 UCR | ON_M1 − ON_K1 | +0.0288 | [−0.0111, +0.0956] | 13 |
| 單事件 UCR | ON_M23 − ON_K1 | −0.0067 | [−0.0118, −0.0025] | 13 |
| 單事件 UCR | ON_FULL − ON_K0 | +0.2141 | [+0.1101, +0.3127] | 13 |
| 單事件 UCR | OFF_X_k3 − ON_FULL | −0.1552 | [−0.2563, −0.0612] | 13 |
| 單事件 UCR | OFF_PCW_k3 − ON_FULL | +0.1196 | [+0.0355, +0.2247] | 13 |
| 單事件 UCR | OFF_PCW_x30 − ON_FULL | +0.0114 | [−0.0320, +0.0606] | 13 |
| Primary all | ON_FULL − ON_K1 | +0.0050 | [−0.0007, +0.0121] | 71 |
| Primary all | ON_M1 − ON_K1 | +0.0057 | [−0.0007, +0.0149] | 71 |
| Primary all | ON_M23 − ON_K1 | +0.0009 | [−0.0015, +0.0034] | 71 |
| Primary all | ON_FULL − ON_K0 | −0.0286 | [−0.0841, +0.0240] | 71 |
| Primary all | OFF_X_k3 − ON_FULL | +0.0490 | [−0.0112, +0.1153] | 71 |
| Primary all | OFF_PCW_k3 − ON_FULL | +0.0392 | [−0.0262, +0.1079] | 71 |
| Primary all | OFF_PCW_x30 − ON_FULL | +0.1046 | [+0.0568, +0.1564] | 71 |

Primary-all AUC-PR 的 OFF_PCW_x30−ON_FULL 差為 +0.0545，95% CI [+0.0235,+0.0884]；其他主要在線比較的 AUC-PR CI 均涵蓋 0。Top-1 ±100 的 primary-all 比較 CI 均涵蓋 0。TSB-AD `get_metrics` 回傳的 VUS-PR 與 `RangeAUC_volume_opt` 在本批有效列數值相同，故不是獨立方法驗證。全 cohort／family／drift 結果、AUC-PR 及 top-1 完整表見 `summary_by_family_drift.csv`、`group_mean_metrics_corrected.csv` 與兩份 bootstrap CSV。

本 runner 的 top-1 ±100 操作定義為最高分點落在首個正例點−100 至最後正例點+100 的包絡區間；多事件序列中這可能包含事件間的正常長間隔，故只作預註冊輔助指標，不解讀為逐事件命中。

### 訓練前綴正常性稽核（事後資料品質診斷）

【事實】抽樣及預註冊並未要求所有多事件序列的 `_tr_` 前綴標註全為 0。以實際已保存 label 稽核，22/59 多事件序列在 `train_end` 前已有異常標籤，共 942 個正例點；其中 98/4,156 個多事件 train-contained windows 與異常重疊。這些視窗已進入正式 online memory，故主分析不等同「僅以正常 train memory」的部署條件。單事件 UCR 20 條均為正常前綴。

此外，凍結主分析的 VUS/AUC/top-1 是對完整序列評估，而非只評估 `t ≥ train_end`。在上述 22 條序列中，warm-up 區異常也進入標籤評估；未被 query view 評分的點由序列可用分數中位數填補。因此主表照預註冊規則保留，但不能當成乾淨正常前綴後的線上部署效能。

另計算 `t ≥ train_end` 的 AUC-PR 與 top-1 ±100 作快速事後診斷（`post_train_per_series_metrics.csv`）。唯一來源組的 descriptive group means 中，Primary-all ON_FULL−ON_K1 AUC-PR 差 +0.0032、top-1 差 0；ON_M23−ON_K1 分別 +0.0007、0；OFF_PCW_x30−ON_FULL 分別 +0.0611、+0.0892。此切片不重算 VUS，也不另作 bootstrap 推論；它只按標籤位置切分既存分數，OFF arms 仍用全序列 reference，ON 分數也可能由跨越 `train_end` 的 240 點 query window 產生，故不是重新建立的嚴格因果 test-only 評估。程式與執行摘要為 `post_train_metrics.py`、`post_train_metrics.json`。

作為明確標示的事後敏感度分析，若一個來源組任一成員的前綴有異常，就排除整個來源組；剩 55 條、49 組（多事件 37 組、UCR 12 組）。Primary-all 的 ON_FULL−ON_K1 VUS 差 +0.0031，95% CI [−0.0027,+0.0088]；ON_M23−ON_K1 +0.0013 [−0.0020,+0.0049]；OFF_PCW_x30−ON_FULL +0.0904 [+0.0357,+0.1553]。此分析是標註後的資料品質敏感度，不取代凍結樣本主結果。逐序列稽核見 `train_prefix_audit.csv`，結果見 `clean_prefix_group_means.csv`、`clean_prefix_sensitivity_bootstrap.csv`。

【執行註記】首輪 q99 補充分析在 `TSBADU::217_LTDB_id_2_Medical_tr_500_1st_266` 的前綴標註檢查處中止；沒有新 encode，但此前合格序列已用 cached tokens 執行部分評分，例外發生前未保存累計 GPU 秒數或 ledger 行。此未計時部分只屬補充分析，沒有產出或改寫正式分數；稽核記於 `preliminary_calibration_attempt.json`。修正版只評估標註確認為正常的前綴並記錄總 GPU 時間。

### 閘門與隔離觀察

【事實】79 條真實序列的 PCW `ON_M23` 共 21,073 個可評分視窗，236 個遭隔離、0 個 M3 接納、235 個到期、1 個仍隔離；PCW `ON_FULL` 也是 21,073 個可評分視窗，214 個遭隔離、0 個接納、211 個到期、3 個仍隔離。`ON_FULL_raw` 遭擋 452 個，接納 13 個、到期 437 個、2 個仍隔離。這表示以預註冊 6/8 觸發規則，PCW 主臂幾乎沒有實際隔離回灌。

玩具重複異常每個事件有 4 個重疊 query views。`ON_M23`／`ON_FULL` 的第一個注入事件平均分別有 2.33/4 views 遭擋，而第 2–5 次平均均為 0/4；`ON_FULL_raw` 第 1、2 次平均為 2.00/4、0.33/4，之後為 0。三個來源、所有 repeat arms 均無 M3 接納。永久 +1.5 SD step 玩具上，PCW `ON_FULL` 的 rarity median 由變化前 0.4033、變化後前 480 點 0.4101、其後 0.3964；`ON_M23` 對應 0.4039、0.4102、0.3965，且都沒有 M3 接納。這些結果只描述預設合成機制，不作真實資料效能證據；完整逐事件／逐 toy 表見 `toy_repeat_event_summary.csv` 與 `toy_mechanism_summary.csv`。

### train-only 合法操作點（補充、非預註冊）

閾值只由標註確認全正常的 train prefix 校準；對每序列、每個 online arm 以 train-contained windows 做前四窗 warm-up、之後因果逐窗評分，再取有覆蓋分數點的 q99。僅評估 `t ≥ train_end`，逐事件用預測點與標註區間精確重疊計 recall；point FAR 只以 test normal points 為分母，false episodes 是 test normal 上連續預測正例區段。這是事後操作點診斷，非主比較或超參數選擇；可用序列／方法覆蓋及結果見 `legal_threshold_run.json`、`legal_threshold_per_series.csv`、`legal_threshold_per_group.csv`、`legal_threshold_exclusions.csv`。

【事實】57 條合法正常前綴（多事件 37 條、UCR 20 條）覆蓋 50 個唯一來源組，產生 396 個序列×方法列；另 22 條多事件序列因前綴含正例排除，3 條 `ON_K0` 列因沒有足夠有限校準分數排除。其 GPU 計算 2,598.481 秒、0 次新 encode。Primary-all 各方法 group-macro 結果如下；它們沒有信賴區間，不應與預註冊全序列排序混為一談。

| 方法 | 可用序列／組 | Event recall | Point FAR | 每組 false-positive episodes |
|---|---:|---:|---:|---:|
| ON_K0 | 54／47 | 34.1% | 0.38% | 2.35 |
| ON_K1 | 57／50 | 4.2% | 0.34% | 0.45 |
| ON_M1 | 57／50 | 5.3% | 0.68% | 0.94 |
| ON_M23 | 57／50 | 4.4% | 0.34% | 0.47 |
| ON_FULL | 57／50 | 5.3% | 0.81% | 1.09 |
| ON_K1_raw | 57／50 | 67.3% | 4.74% | 14.80 |
| ON_FULL_raw | 57／50 | 67.6% | 4.66% | 14.58 |

此操作點診斷顯示 whitening 與 raw 分數在此閾值下有明顯 recall–FAR 差異；它不能證明任何方法的整體排序，且每序列 q99 的 test 命中率受序列分佈差異影響。cohort 摘要見 `legal_threshold_cohort_summary.csv`。

## 評估契約、限制與分級結論

- 【事實】Own 前處理是整段序列線性 detrend + min-max；因此特徵尺度使用了未來點，嚴格說不是端到端線上因果。ON reference bank 本身仍不讀取未來視窗。
- 【事實】共有 82 條有正例序列（79 真實 + 3 repeat toy）；3 條 new-normal toy 沒有正標籤，其四種評估指標留為 NaN，未納入效能摘要。
- 【事實】run log 有一次 PCW 特徵轉 float16 的 overflow cast warning。所有儲存點分數有限，且所有 post-warm-up `window_r` 有限；沒有因 warning 重跑或改寫正式結果，但不能排除有限數值擾動。
- 【事實】目前漂移規則（兩半 layer-12 正規化 token centroid cosine distance >0.05）只在 79 條真實序列中辨識到 1 條（distance=0.06473）；漂移層 bootstrap 的 1 組結果只列描述，不作推論。
- 【限制】此批未比較傳統 TSAD 強基線。另做的逐序列 q99 合法閾值診斷只用標註確認為正常的 train prefixes；結果、覆蓋率及排除名單見 `legal_threshold_per_series.csv`、`legal_threshold_per_group.csv`、`legal_threshold_exclusions.csv`，不是預註冊主要證據。
- 【推論】在固定樣本主結果及乾淨前綴敏感度中，decay/gate 效應均小、UCR 閘門反向；OFF_PCW_x30 的 combined VUS/AUC 優勢較穩，但使用未來 reference，只能支持 rarity 聚合機制值得進一步線上化驗證。
- 【假說】M3 的觸發門檻或隔離壽命可能太保守，導致 PCW 主臂的隔離多到期；是否降低觸發門檻能改善而不吸收真異常，需另行預註冊測試。

## 交付物與重現

- `per_series_metrics.csv`：逐序列×方法 850 列；`per_group_metrics.csv`：cohort/group 聚合結果。
- `paired_group_bootstrap.csv`：原始 as-run；`paired_group_bootstrap_corrected.csv`：修正 combined source-group key 後的 10,000 次 bootstrap；`bootstrap_group_audit.json` 說明唯一 group 重複。
- `series_run_manifest.json`、`actual_run.json`、`run_manifest.json`：逐序列分數/token 檔 hash、實際執行、套件與資源資訊。大型 tokens 與逐點 NPZ scores 僅留遠端 `~/core2612/S4_ONLINE/`。
- `legal_threshold_run.json`、`legal_threshold_per_series.csv`、`legal_threshold_per_group.csv`、`legal_threshold_cohort_summary.csv`、`legal_threshold_exclusions.csv`：正常前綴 q99 補充操作點及覆蓋；`post_train_metrics.json`、`post_train_per_series_metrics.csv`：train_end 後 AUC-PR/top-1 分數切片診斷。
- `online_runner.py`、`select_samples.py`、`recompute_group_bootstrap.py`、`analyze_toys.py`、`calibrate_online.py`、`summarize_legal_threshold.py`、`post_train_metrics.py`、`audit_train_prefixes.py`、`analyze_clean_prefix_sensitivity.py`、`build_artifact_manifest.py` 與 `dependencies/` 為重現程式與 helper 副本。
- `artifact_manifest.json` 列出本地交付物 SHA-256（用 `build_artifact_manifest.py` 重建）；`local_artifact_manifest.json` 保留為指向 canonical manifest 的相容索引。正式 encode 共 27,874 forwards；q99 使用既有 tokens，另記錄 2,598.481 GPU 秒、0 forwards。GPU ledger 已追加至本地／遠端 Stage 4 共用 ledger。未 commit、push 或 merge。
