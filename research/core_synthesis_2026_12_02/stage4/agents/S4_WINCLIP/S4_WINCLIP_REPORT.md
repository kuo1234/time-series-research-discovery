# S4_WINCLIP 結果報告：凍結 CLIP 文字塔的折線圖 patch 分數

**日期：** 2026-12-07  
**範圍：** DEV-A 分層 pilot 40 條、toy mechanism replay；沒有使用 DEV-B、INCART、MCM 或 Stage 1 CONFIRM。  
**預登記：** [`PREREG.md`](PREREG.md) v1.0；主要提示為 P1。

## 決策摘要

**[推論] 不建議把此凍結 CLIP 文字塔分數投入主模型。** 預登記的主要比較未只是不顯著，而是明確負向：固定 rank-average 融合臂比 RAW_x30 平均低 **0.3700 VUS-PR**，group paired-bootstrap 95% CI **[-0.4732, -0.2696]**。預登記 Go 條件（增量至少 +0.01 且 CI 下界 > 0）不成立，故不擴大至完整 DEV-A。

**[事實]** WinCLIP 單獨的平均 VUS-PR 為 0.1465；固定融合為 0.2681；RAW_x30 為 0.6381。40 條中，融合只有 2 條高於 RAW_x30，WinCLIP 單獨則 0 條高於 RAW_x30。WinCLIP 單獨與融合的平均 AUC-PR 亦低於 RAW_x30。

**[推論]** 這個結果否定的是「不訓練、直接將 ViT4TS 的 layer-12 patch token 投影到既有 CLIP 文字空間」這個具體實作；不是對所有視覺語言模型或有訓練 patch–text 對齊頭的否定。由於負向差異大且跨 strata 一致，現階段沒有理由再為此 P1 做主模型工程或擴樣。

## 研究定位與先例

**[事實]**

- **WinCLIP**（Jeong et al., CVPR 2023）以 normal/anomalous compositional prompt ensemble 建立文字類別原型，並以視窗／多尺度特徵定位。其論文指出，未直接接受語言監督的 CLIP patch feature 直接作密集文字預測效果較弱。此處沿用的是其提示與兩類文字比較思路，不是 WinCLIP 的視窗特徵抽取方法。
- **AnomalyCLIP**（ICLR 2024）學習 object-agnostic normal/abnormal prompts，並用輔助異常資料的 global/local objectives 訓練；本 pilot 不學 prompt，也不使用輔助資料。
- **APRIL-GAN**（CVPR 2023 VAND challenge report）使用多階段 patch features、額外的 stage-specific 線性投影頭及異常標註訓練，將 patch 映射進 joint text-image space；這與本實驗沒有訓練投影頭的條件不同。VAND 是挑戰賽，不是單一方法。
- **AdaCLIP**（ECCV 2024）使用可學的靜態與輸入條件動態 prompts；本 pilot 使用凍結的文字模板。
- **TAMA**、Zhou & Yu 的 LLM 時序圖表研究，以及 **VisualTimeAnomaly**，研究的是通用多模態／生成式模型讀取圖表或序列，不是逐 patch 的凍結 CLIP cosine 分數。**VLM4TS** 則以 ViT4TS 提候選，再由較大型 VLM 作全域驗證；它的第一階段本身不依賴 CLIP 文字塔。

**[推論]** 因此，本候選不是新的 CLIP 異常提示方法；可檢驗的差異是：在 ViT4TS 固定折線圖上，不訓練地重用同一 CLIP 文字塔，產生逐時間點語意分數，再與 RAW_x30 融合。WinCLIP 與 APRIL-GAN 的結果都預示 patch 對文字的對齊風險；本 pilot 的結果與此風險相符。

主要文獻：  
WinCLIP (CVPR 2023): https://openaccess.thecvf.com/content/CVPR2023/html/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.html  
AnomalyCLIP (ICLR 2024): https://arxiv.org/abs/2310.18961  
APRIL-GAN / VAND (2023): https://arxiv.org/abs/2305.17382  
AdaCLIP (ECCV 2024): https://arxiv.org/abs/2407.15795  
TAMA: https://arxiv.org/abs/2411.02465  
Can LLMs Understand Time Series Anomalies?: https://arxiv.org/abs/2410.05440  
VLM4TS (AAAI 2026): https://arxiv.org/abs/2506.06836  
VisualTimeAnomaly (WWW 2026): https://arxiv.org/abs/2502.17812

## 方法與固定評估

**[事實]**

- Backbone 固定為 `open_clip ViT-B-16-plus-240 laion400m_e31`；權重 SHA-256 為 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`。執行環境為 open_clip 3.2.0、torch 2.13.0+cu130。
- 先取 layer-12、`ln_post` 後、投影前的 896 維 patch tokens；同一影像前向另計 RAW_x30。WinCLIP 臂將 token 乘上既有 `visual.proj`（joint 維度 640），與固定 P1 的 normal/anomalous text prototypes 比較。文字與 patch 向量皆 L2 normalize，logits 乘原始 CLIP `exp(logit_scale)=100.0000`，兩類 softmax 的 anomalous 機率為 patch 分數。
- P1 每類 6 種事先固定狀態描述 × 3 個模板，共 18 prompts；每類的 18 個文字向量先各自 normalize、再平均並 normalize。全 pilot 未換 prompt。
- 15×15 patch 圖使用固定 P-only `lab.readout`：依 coarse centres 雙線性插值至 240×240，再對每個時間欄取最高 25% rows 的平均；視窗向量 resample 回原 240 點並對重疊視窗平均。RAW_x30 使用同次 forward 的投影前 token，最多均勻取樣 400 個參考視窗並排除重疊窗，對每 patch 取各參考窗最近 patch 距離後平均最近 30% 參考。沿用 240 點視窗、stride 60、序列級 `own` 正規化、crop 規則及 VUS-PR (`sw=100`)。融合分數為每條序列內 WinCLIP 與 RAW_x30 點分數 rank percentile 等權平均，未調權重。
- Pilot sample 為 27 MULTI、10 UCR、3 NONUCR，40 條、40 個 group；抽樣 seed 依序 20271207/08/09。所有提示、樣本及判準均在任何影像前向前鎖定。逐點陣列留在遠端 `/home/p76141495/core2612/S4_WINCLIP/pilot/point_scores/`。

## DEV-A pilot 結果

**[事實]** 下表是這個事先分層抽樣 pilot 的每條序列等權平均；不是按 DEV-A 母體 strata 比例加權的全母體估計。VUS-PR 是預登記主要指標，AUC-PR 為次要描述指標。

| arm | 平均 VUS-PR | 中位 VUS-PR | 平均 AUC-PR |
|---|---:|---:|---:|
| WinCLIP P1 單獨 | 0.1465 | 0.0852 | 0.0566 |
| RAW_x30 | 0.6381 | 0.7923 | 0.3941 |
| RAW_k3 | 0.6144 | 0.6983 | 0.3571 |
| 固定 rank-average (WinCLIP, RAW_x30) | 0.2681 | 0.1924 | 0.1117 |

主要對比為 **融合 − RAW_x30**：

| 對比 | 平均 paired Δ VUS-PR | group bootstrap 95% CI | n groups |
|---|---:|---:|---:|
| 全 pilot | -0.3700 | [-0.4732, -0.2696] | 40 |
| MULTI | -0.4164 | [-0.5325, -0.3060] | 27 |
| UCR | -0.2536 | [-0.4943, -0.0373] | 10 |
| NONUCR | -0.3407 | [-0.6597, 0.0248] | 3 |

**[事實]** 預登記次要對比 WinCLIP 單獨 − RAW_k3 為 **-0.4679**（95% CI **[-0.5684, -0.3645]**）。各 strata 平均 VUS-PR：

| stratum | n | WinCLIP | RAW_x30 | RAW_k3 | 融合 |
|---|---:|---:|---:|---:|---:|
| MULTI | 27 | 0.1823 | 0.7455 | 0.6951 | 0.3291 |
| UCR | 10 | 0.0164 | 0.3377 | 0.4460 | 0.0841 |
| NONUCR | 3 | 0.2585 | 0.6733 | 0.4497 | 0.3326 |

所有 CI 使用 10,000 次 paired group bootstrap、seed `202712070432`；每條樣本各屬唯一 group。NONUCR 僅 3 組，區間很寬，應以描述性結果看待。RAW_x30 的新鮮重算與既有 `e20_s*.csv` 指標 40/40 配對，平均絕對 VUS-PR 差 **2.42×10⁻⁶**、最大 **6.49×10⁻⁵**，支持評估契約與讀出 parity。

## Repeat-5 toy mechanism

**[事實]** 完全重播 `e21a_toy.py` 的 3 個無異常訓練前綴、固定 seed、60 點平滑噪音 pattern，以及 none/single/repeat5 注入位置。單次異常在 t=5700；repeat5 在 t=3300/4500/5700/6900/8100。none 無正例，故不計 supervised 指標。

| toy source | WinCLIP single→repeat5 注入區平均分 | repeat5/single | repeat5 背景平均分 | WinCLIP VUS-PR single→repeat5 |
|---|---:|---:|---:|---:|
| 253_SVDB | 0.7189 → 0.6966 | 0.969 | 0.7739 | 0.1284 → 0.0461 |
| 237_SVDB | 0.6224 → 0.6397 | 1.028 | 0.7060 | 0.0092 → 0.0614 |
| 172_MITDB | 0.6383 → 0.6279 | 0.984 | 0.6560 | 0.0744 → 0.1253 |

**[事實]** repeat5 注入區平均機率都維持在 single 的 80% 以上，但三個來源的 repeat5 注入區平均分都低於背景平均分；整體 toy mechanism 判準因此**未通過**。VUS-PR 在 3 個來源中有升有降，不能解讀為可靠的重複異常辨識。RAW_x30 toy VUS-PR single/repeat5 分別為：253_SVDB 0.9853/0.9997、237_SVDB 0.9179/0.8301、172_MITDB 0.9853/0.9995。

**[推論]** 此 toy 顯示，WinCLIP 機率對重複副本本身沒有明顯均值崩塌，但未能把注入區與背景排序開；單看 anomaly-window 平均機率保留，會高估實際偵測能力。

## 計算、交付與限制

**[事實]**

- 正式執行共 **12,118 image forwards**：pilot 10,642、toy 1,476；皆在 CPU、`nice -n 10`、最多 3 執行緒下完成，沒有使用 GPU。vision encode time 5,926.95 秒，完整 wall time 8,428.93 秒。權重、程式、提示、樣本與輸出雜湊記錄於 `run_metadata_start.json`、`run_metadata_end.json`。
- 正式 run 的 783 個 forward ledger records 全部為 `ok`；遠端中央 ledger 與本地 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/ledger/stage4_ledger.jsonl` 均有記錄。
- 前兩次啟動期驗證在第一張影像前退出（修正遠端程式路徑與一筆 manifest group 欄位）；兩次皆為 0 image forwards，未讀取 pilot 標籤，也未影響正式 run。成功正式 run metadata 的 `prior_image_forwards` 為 0。

交付檔案：`PREREG.md`、`pilot_sample.csv`、`run_winclip.py`、`pilot_per_series.csv`、`pilot_bootstrap.json`、`toy_summary.csv`、`toy_mechanism.json`、run metadata 與 ledger。逐點 `.npz` 陣列僅留遠端工作目錄。

**限制：** pilot 僅 40 組，且為固定分層樣本；結果不代表整份 DEV-A 的母體加權平均。兩類 prototype、模板、投影 token 層與 readout 都是此 preregistration 的固定選擇，沒有對提示做比較或後驗挑選。WinCLIP 文字語意與 line-chart patch 的對齊仍可能受通用自然影像預訓練限制。

**[假說／後續]** 若未來要重訪，應視為新的研究問題與獨立預登記：例如先在允許的輔助資料上訓練小型 patch-to-text 投影頭，再用未觸碰的 DEV split 評估；不能將本 pilot 的 DEV-A 標籤拿來調提示或校準後，再宣稱是零樣本結果。就本輪決策而言，不建議續投。
