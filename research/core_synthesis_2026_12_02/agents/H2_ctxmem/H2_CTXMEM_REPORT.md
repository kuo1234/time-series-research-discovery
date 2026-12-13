# H-CM：強事件上下文非事件 token 記憶增強

## 摘要

- **結論：部分支持，不支持「同時消 halo、保留弱／強事件」的完整 H-CM 主張。**
- 6 個已曝光 DEV base、144 個條件，只重放既有 P1/I1 token；**0 新 encode、0 訓練、未讀 CONFIRM**。
- BASE_P 與 LMP replay 對封存分數的 288 項 parity 全過；最大絕對差 `1.14e-7`（門檻 `1e-5`）。
- m=1 下，XTYPE-P 的 WS H1 halo uplift 比 BASE_P 低 `0.465 N0-IQR`，6/6 base 同向；相對等容量隨機 token 對照也低 `0.442`。
- 但 WS 弱事件局部對比下降 `0.123 IQR`、弱 recall 下降 `0.042`；S-only 強覆蓋下降 `0.038`，SHIFT128 中心 64 點覆蓋下降 `0.141`。
- XTYPE-LMP 的弱-local AP 近似 BASE_LMP，但弱 recall 下降 `0.083`；H1 halo 有下降，SHIFT128 中心覆蓋仍有下滑方向。
- 因此記憶內容會影響 halo，不只是多放 reference；但收益伴隨弱／長強事件取捨。DEV 已曝光且 n=6，僅作探索性證據。

## 1. 問題與判定

檢驗 H-CM：在同一 base 的正常記憶中，加入來自強事件條件、但已排除強事件 patch 欄及其 ±m 鄰欄的**非事件 token**，能否降低強事件周圍 halo，同時保留弱事件局部對比及強事件辨識。

本報將「降低 halo」操作化為 WS 強事件周圍 H1（距事件邊界 >8 至 60 點）的 `halo_uplift_iqr` 與 `halo_exceed` 下降；「保留辨識」同時檢查 WS 弱事件局部對比、local AP、recall，以及 S-only 強事件 coverage、local AP 和 SHIFT128 中心 64 點 coverage。Halo uplift 是相對 N0 分數 IQR 的平均分數增幅；exceed、coverage、recall 使用各方法自己的 leave-one-base-out（LOBO）normal-only 門檻，目標 FAR=1%。

判讀以 base 序列為單位：每 base 先平均同一 family 的條件，再對 n=6 base 做 10,000 次配對 percentile bootstrap（seed `202612021001`）。以下 `+ / −` 是配對差為正／負的 base 數；平手不計入兩者。完整分層及配對結果見 `results/paired_family_contrasts.csv`、`results/paired_contrasts_overall.csv`。

## 2. 資料與重放設計

- 資料為 P1 的 6 個 DEV base（AR2、RWS、SEAS 各 2），每 base 24 條件，共 144；DEV 已曝光，沒有確認性推論。
- 讀出為 P-only 與封存 LMP；k=3。記憶參照視窗依 OEWK 排除：query/reference 起點距離至少 240 點（60 點步幅下 index 差 ≥4）。
- m=1 為主分析，m=0/2 為敏感度。每個 donor strong-event 視窗只保留未與強事件相交、且未落在 ±m patch 欄的 token；L/M 尺度也排除任何涵蓋被排除欄的 scale token。
- `XTYPE` 對 query 強事件取同 base、另一強事件類型、不同位置的 S-only donor；`XPOS` 固定事件類型而改位置；`ORACLE` 使用同類型、同位置 donor。W/N0/N1/BEN 等無強事件 query 使用固定的 label-free generic donor template。
- `RAND` 對照沿用相同 donor-view/reference-slot 結構，但以 N0/N1 正常 token 取代 donor token；每個新增 slot、每個讀出尺度抽取數精確等於該 donor 視窗經 event ±m 排除後的 token 數，且不放回。實作見 `analyze_ctxmem.py:300-365`，選 donor 及排除欄位見 `:220-275`。
- 所有 augmented arms 在各自 LOBO fold 用其 N0/N1 scores 校準門檻；held-out base 不參與校準，詳 `analyze_ctxmem.py:805-825`。

### Replay parity 與完整性

`results/parity.json` 記錄 144 條件、288 項 BASE_P/LMP 檢查全數通過；最大絕對差 `1.1409e-7`，平均絕對差 `1.2101e-8`，遠低於 `1e-5`。`parity_by_condition.csv` 可逐 base、condition、arm 查核。

執行 manifest 記錄 `no_new_encode=true`、`no_training=true`、`confirm_accessed=false`。分析程式只載入 P1/I1 cache、封存 scores 及 evaluator；I1 的 `c̃` 是移除強事件的既有對照，並非含強事件 context 的固定-renderer donor。因此本輪沒有合格的 fixed-renderer augmentation arm；這限制了對「純 context」因果效果的歸因。

## 3. 主要結果（m=1）

### 3.1 各 arm 的 base 等權平均

表中數值為 base 內先平均 family 條件後的平均。FAR/coverage/recall/exceed 為比例；`uplift`、`contrast` 以 N0-IQR 為單位；AP/VUS 為 0–1。

| 指標 | BASE_P | XTYPE-P | RAND-P | BASE_LMP | XTYPE-LMP | RAND-LMP | TILE_P |
|---|---:|---:|---:|---:|---:|---:|---:|
| WS H1 halo uplift | 3.274 | 2.809 | 3.252 | 5.229 | 4.737 | 5.216 | 0.689 |
| WS H1 halo exceed | 0.457 | 0.375 | 0.609 | 0.533 | 0.445 | 0.691 | 0.123 |
| WS weak local contrast | 4.475 | 4.352 | 4.348 | 3.643 | 3.529 | 3.580 | 9.678 |
| WS weak-local AP | 0.810 | 0.797 | 0.809 | 0.624 | 0.628 | 0.617 | 0.858 |
| WS weak recall | 0.806 | 0.764 | 0.875 | 0.625 | 0.542 | 0.722 | 0.889 |
| S strong coverage | 0.976 | 0.937 | 0.997 | 1.000 | 0.987 | 1.000 | 0.640 |
| S strong-local AP | 0.936 | 0.949 | 0.932 | 0.954 | 0.964 | 0.952 | 0.883 |
| S SHIFT128 中心 64 點 coverage | 0.914 | 0.773 | 0.990 | 1.000 | 0.948 | 1.000 | 0.058 |
| WS VUS-PR | 0.612 | 0.611 | 0.603 | 0.574 | 0.580 | 0.569 | 0.689 |

`RAND` 是等容量 N0/N1 token slot 對照，不是未增強 baseline。XTYPE-P 在 H1 的 uplift/exceed 均低於 BASE_P 與 RAND-P，但仍有明顯正 halo；弱 local AP 與 VUS 幾乎未變，弱 contrast、弱 recall及強覆蓋則下降。strong-local AP 小幅上升不能抵銷 coverage，尤其 SHIFT128 中心 coverage 下滑。

W-only（query 沒有強事件）是重要反例：XTYPE-P 的 weak-local AP/contrast/recall 約為 0.859/4.177/0.583，BASE_P 為 0.858/4.173/0.583；未見明顯收益或損失。退步集中在含強事件的 WS，而非所有弱事件條件一概變差。

### 3.2 XTYPE-P：配對差（bootstrap 95% CI）

| 指標 | 對照 | 平均配對差 [95% CI] | 正／負 base |
|---|---|---:|---:|
| WS H1 halo uplift | BASE_P | −0.465 [−0.597, −0.350] | 0 / 6 |
| WS H1 halo uplift | RAND-P | −0.442 [−0.567, −0.328] | 0 / 6 |
| WS H1 halo exceed | BASE_P | −0.082 [−0.118, −0.045] | 0 / 6 |
| WS H1 halo exceed | RAND-P | −0.234 [−0.295, −0.168] | 0 / 6 |
| WS weak local contrast | BASE_P | −0.123 [−0.210, −0.023] | 1 / 5 |
| WS weak local contrast | RAND-P | +0.004 [−0.133, +0.123] | 3 / 3 |
| WS weak-local AP | BASE_P | −0.013 [−0.031, +0.003] | 1 / 5 |
| WS weak-local AP | RAND-P | −0.012 [−0.031, +0.005] | 3 / 3 |
| WS weak recall | BASE_P | −0.042 [−0.069, −0.014] | 0 / 3 |
| WS weak recall | RAND-P | −0.111 [−0.153, −0.056] | 0 / 5 |
| S strong coverage | BASE_P | −0.038 [−0.064, −0.015] | 0 / 5 |
| S strong coverage | RAND-P | −0.060 [−0.091, −0.026] | 0 / 5 |
| S strong-local AP | BASE_P | +0.013 [+0.005, +0.021] | 5 / 1 |
| S strong-local AP | RAND-P | +0.017 [+0.008, +0.026] | 5 / 1 |
| SHIFT128 中心 coverage | BASE_P | −0.141 [−0.240, −0.055] | 0 / 5 |
| SHIFT128 中心 coverage | RAND-P | −0.216 [−0.331, −0.094] | 0 / 5 |
| WS VUS-PR | BASE_P | −0.001 [−0.019, +0.011] | 4 / 2 |
| WS VUS-PR | RAND-P | +0.008 [−0.002, +0.017] | 4 / 2 |

這組對照支持「donor 內容會影響 halo」：XTYPE-P 相對等容量 RAND-P 的 H1 halo exceed 低 23.4 個百分點，6/6 base 同向；但 RAND-P 的 weak recall、strong coverage 與 SHIFT128 coverage 較高。因此結果不是無代價的記憶增量，也不是可以只看 VUS 的整體改善。

### 3.3 LMP、XPOS、Oracle 與既有方法

XTYPE-LMP 相對 BASE_LMP 的 WS H1 uplift 差為 −0.493 [−0.638, −0.354]（0/6 正、6/6 負），halo exceed 差 −0.089 [−0.130, −0.048]；weak-local AP +0.004 [−0.014, +0.031]（2/4），但 weak recall −0.083 [−0.153, −0.028]（0/4），weak contrast −0.113 [−0.193, −0.029]（1/5）。S strong coverage −0.013 [−0.039, 0]、SHIFT128 中心 coverage −0.052 [−0.156, 0]；strong-local AP +0.010 [+0.003, +0.018]。故 LMP 較能維持 AP/強事件整體覆蓋，但弱事件操作點仍退步。

| P-only arm | WS H1 exceed | WS weak AP | WS weak recall | S strong coverage | SHIFT128 中心 coverage | WS VUS-PR |
|---|---:|---:|---:|---:|---:|---:|
| BASE_P | 0.457 | 0.810 | 0.806 | 0.976 | 0.914 | 0.612 |
| XTYPE | 0.375 | 0.797 | 0.764 | 0.937 | 0.773 | 0.611 |
| XPOS | 0.287 | 0.826 | 0.653 | 0.853 | 0.485 | 0.625 |
| Oracle | 0.393 | 0.801 | 0.736 | 0.949 | 0.811 | 0.615 |
| RAND-XTYPE | 0.609 | 0.809 | 0.875 | 0.997 | 0.990 | 0.603 |
| RAND-XPOS | 0.610 | 0.809 | 0.875 | 0.997 | 0.990 | 0.603 |
| RAND-Oracle | 0.570 | 0.809 | 0.847 | 0.996 | 0.986 | 0.605 |

XPOS 的 H1 halo 最低，但伴隨較大的弱 recall、強 coverage 及 SHIFT128 中心 coverage 損失；Oracle 也未形成均衡勝出。等容量隨機 arm 的弱／強 coverage 較高，顯示「有額外 slot」和「slot 裡的事件上下文」必須分開解讀。

XTYPE-P 的 S-only strong coverage 代價主要來自 SHIFT128：相對 BASE_P，SHIFT128 coverage 在 FAR/NEAR/SAME 分別 −0.120/−0.089/−0.021；SPIKE4 coverage 多數已在上限而不變。反過來，SHIFT128 strong-local AP 在 FAR/SAME 上升（+0.049 [+0.015,+0.084]、+0.021 [+0.004,+0.038]），呈現「排序 AP 改善但中心／逐點 coverage 下降」的操作點反例。

同一 LOBO 評估下，既有 TILE_P 的 WS weak AP/recall 為 0.858/0.889，強 coverage 0.640；ZFUSE 為 0.892/1.000、0.904；OVL_MIN 為 0.748/0.542、0.805。XTYPE-P 的 WS VUS-PR 0.611，低於 TILE_P 0.689、ZFUSE 0.681 及 OVL_MIN 0.666。`ZFUSE` 經 robust-z 合成，其 IQR-normalized uplift/contrast 不與原尺度分數直接相比；AP、coverage、FAR 指標仍可列為既有 readout/control 比較。

### 3.4 正常／benign 誤報

XTYPE-P 的 N1 FAR 為 0.0079（BASE_P 0.0080）；BEN_LVL FAR 0.0603（BASE_P 0.0618），BEN_AMP 0.0434（BASE_P 0.0453）。配對差沒有顯示 XTYPE-P 相對 BASE_P 增加這些 FAR。XTYPE-LMP 的 N1 FAR 為 0；BEN_LVL/BEN_AMP 分別 0.0810/0.0787，與 BASE_LMP 的 0.0803/0.0749 接近。RAND-LMP 的 benign FAR 較高（BEN_LVL 0.1108），但各方法使用自己的 LOBO 門檻，故這些比例不是相同實際 FAR 下的完全配對操作點。逐條件 bootstrap 數值見 `paired_family_contrasts.csv`。

## 4. 機制、敏感度與反例

### 4.1 記憶實際被使用，且效應隨距離衰減

XTYPE-P m=1 的 P-token 最近鄰稽核顯示，H1 query token 中 37.7% 的最近 reference 來自新增 donor（95% CI 29.5–46.2%）；H2/H3/FAR 依序為 28.7%/21.1%/11.5%。相同位置的 RAND-P H1 nearest-augmented 比例約 1.6%（H2 約 0.3%）。平均最近距離在 H1 由 0.0774 降至 0.0735。這與 donor memory 在事件附近被選中、且可改變 halo 分數一致，但不是單獨的因果證明。詳 `mechanism_nn_summary.csv`，原始條件列在 `mechanism_nn.csv`。

另比較 P1 含強事件 token 與 I1 event-removed `c̃` 的位移：排除兩種強事件的 event ±1 欄後，同 base、同 view/patch 座標配對的跨類型位移 cosine 平均 0.445，座標打亂對照 0.162；配對差 +0.283 [0.250, 0.318]，6/6 base 為正。這支持跨事件類型存在位置對齊的共享變化，但因 `c̃` 沒有注入事件 context，也沒有固定 renderer 的增強記憶介入，故僅列為機制線索，不作識別因果來源的證據。程式見 `analyze_ctxmem.py:874-920`、獨立 hash 驗證見 `context_delta.py`。

### 4.2 排除寬度 m 與 renderer scale

XTYPE-P 對 BASE_P 的關鍵差異在 m=0/1/2 同方向：WS H1 halo uplift 約 −0.519/−0.465/−0.445 IQR（各 0/6 base 為正）；WS weak contrast 約 −0.134/−0.123/−0.122；S strong coverage 約 −0.039/−0.038/−0.036；SHIFT128 中心 coverage 約 −0.142/−0.141/−0.136。增加或移除一欄 exclusion 沒有消除弱／強取捨。

Renderer 尺度比為 donor/query 各自尺度的幾何平均比；m=1 的 144 個 XTYPE-P query 條件中，19 個 `<0.67`、77 個 `0.67–1.5`、48 個 `>1.5`。在 WS H1，halo exceed 約為 0.268（n=4 base）、0.374（n=5）、0.543（n=2）；weak AP 約為 0.707、0.762、0.954（各 n=4/5/2）。尺度不匹配較大的 bin 似有較高殘餘 halo，但 base 數小、分組非隨機，不能作尺度因果結論；詳 `renderer_scale_family_summary.csv`。

### 4.3 反例與失敗條件

1. XTYPE-P 在 H1 降 halo，卻在 S-only 強 coverage 5/6 base 下降、SHIFT128 中心 coverage 5/6 下降；其強 local AP 提升不代表長事件中心仍被覆蓋。
2. XTYPE-LMP 的 WS weak-local AP 對 BASE_LMP 近似不變，但弱 recall 下降；VUS 微升也不能掩蓋 operating-point 損失。
3. XPOS-P halo 更低，但強 coverage/SHIFT128 和弱 recall更差，說明單獨把 halo 壓低會得到誤導性「成功」。
4. XTYPE 與 Oracle-P 的 WS weak AP/contrast 接近 BASE_P；沒有顯示知曉同位置事件的 Oracle 能解決複合任務。

## 5. 分級結論

### 已驗證事實（限本次 DEV replay）

- BASE_P/LMP scorer parity、cache/token hashes 與 LOBO bootstrap 均可由交付 CSV/manifest 查核。
- 在本資料與 m=1 設定下，XTYPE-P/LMP 相對 baseline 與同容量隨機記憶均降低 WS H1 halo 指標；XTYPE-P 對 baseline 為 6/6 base 同方向。
- P-only XTYPE 的弱 contrast、weak recall、strong coverage 和 SHIFT128 中心 coverage 均出現負向配對差；m=0/1/2 方向一致。
- XTYPE-P 的新增 reference 確實改變近事件 token 的最近鄰選擇；跨強事件類型的 event-linked token 位移在匹配位置比打亂位置更相似。

### 合理推論

同 base 強事件條件的非事件 token 不是純容量冗餘：它們能成為鄰近 query 的最近記憶並壓低 halo。但受影響的 query/reference 關係同時改變弱事件操作點和 SHIFT128 長事件中心證據；目前不能把 halo attenuation 視為安全、可獨立套用的收益。

### 未驗證假說／適用範圍

未測真實工業資料、未曝光 base、CONFIRM 或部署流；也沒有固定 renderer 下含強事件 context 的配對臂。跨類型 delta cosine 不能排除 renderer/context 混合效應。H-CM 的外部泛化及任何重新設計的 gating/校準仍未驗證。

**決策：**將 H-CM 保留為「事件周邊記憶可調整 halo」的窄機制假說；不升格為同時保留弱／強事件辨識的通用解法。若要繼續，下一個可否證實驗應先補足 fixed-renderer、事件內容與容量分離的對照，並以 WS weak recall、S coverage 和 SHIFT128 center coverage 設不劣界。

## 6. 交付物與雜湊

本目錄包含：

- `analyze_ctxmem.py`：P1/I1 cache 重放、parity、指標、NN 機制稽核。
- `context_delta.py`：P1/I1 token 檔 hash 驗證與跨類型位移 cosine 對照。
- `finalize_ctxmem.py`：按 base 重算分層／family 配對 bootstrap 和 renderer-scale 摘要。
- `results/condition_metrics.csv`、`base_level_metrics.csv`、`metric_summary.csv`：條件列、base 聚合列及原始分層 summary。
- `results/metric_family_summary.csv`、`paired_family_contrasts.csv`、`metric_summary_overall.csv`、`paired_contrasts_overall.csv`：家族等權與配對 bootstrap 結果。
- `results/parity.json`、`parity_by_condition.csv`、`verified_token_hashes.csv`、`input_hashes.csv`、`context_delta_inputs.csv`：parity 與來源／token provenance。
- `results/mechanism_nn.csv`、`mechanism_nn_summary.csv`、`context_delta_cosine*.csv`、`renderer_scale_*.csv`：機制與尺度分析。

`results/run_manifest.json` 記錄遠端 `enhanced_scores.npz` 的大小 11,952,394 bytes、SHA-256 `8accd434c4b7bb6ea42afcb76ea0897a3abce4dd3d55e25baf5fa849a1b9b70e`；大型 score bank 保留於 `~/core2612/H2_ctxmem/results/`，未複製回本機。輸入及程式雜湊列於 `results/input_hashes.csv`；交付檔案另由同目錄 `SHA256SUMS.txt` 核對。
