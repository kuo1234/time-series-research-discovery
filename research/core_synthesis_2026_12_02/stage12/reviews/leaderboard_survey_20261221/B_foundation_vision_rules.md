# TSB-AD 技術調研：視覺模型、Foundation Models 與榜單規則

調研日期 2026-12-21；上游 TSB-AD 固定於 `2d7471eb05`；只讀公開文件、程式、PR、論文與已提交結果，未執行任何 detector、未下載資料集或權重、未載入 binary。

**核心結論：建議維持 synthetic-only 主線，公開標註資料版另立實驗。**

- **VETime 是最接近我們的方法。** 榜單 U 實際分數為 **0.567461**，與我們雙向 N2 的 0.567 相當。它使用凍結 ViT、合成監督的時序 Transformer，以及額外的融合特徵近鄰評分。
- **榜上的 FT 通常表示逐檔無標籤前綴微調。** TSPulse、MOMENT 都是如此。不能直接用其 FT 增益推論公開真實異常標籤對 N6 的效果。
- **ZS 不表示完全沒有使用真實標籤。** TSPulse ZS 明確使用 Tuning 標籤，按來源資料集選擇最佳 scoring head。
- **Online 允許最多一個視窗的延遲，而且部分打勾方法仍使用全序列統計量。** 不宜直接與我們嚴格 causal 的 0.495 比較。
- **TopoVoid 的實際提交模型只有 7.02M 參數。** 0.2B 是產品族名稱。作者稱採用合成波形與非 Eva 資料預訓練，但無法獨立驗證。

查核版本：[2026-12-19 首頁](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/docs/index.html#L163-L179)、[實際榜表 HTML](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/docs/static/leaderboard/TSB-AD-updated.html#L184-L319)，固定 commit `2d7471eb05`。

本次僅查閱公開文件、程式碼、檔名清單及已提交的評估結果。未執行 detector、未下載資料集或模型權重、未載入 binary。

---

## 一、逐方法比較

分數由固定版本的 [leaderboard_results CSV](https://github.com/TheDatumOrg/TSB-AD/tree/2d7471eb05/benchmark_exp/leaderboard_results) 重算檔案等權平均，顯示至小數第四位。所查 U 結果均涵蓋相同 350 檔，M 為 180 檔。

時間優先採用提交 CSV 的 `Time` 欄平均；硬體及計時範圍不統一，僅供估算。

| 方法 | U / M | 核心機制 | 視覺？ | Pretraining | FT 資料與標籤 | Test-time 資料 | HP 選擇與風險 | 成本 | 證據 |
|---|---|---|---|---|---|---|---|---|---|
| **TopoVoid-0.2B-Acoustic** | .7308 / .5716 | 雙波形編碼器、前綴校準、跨通道與密度比評分。舊版另述能量、頻譜、子空間殘差與雙向 SSM | 純波形，無 LLM | 作者稱 non-eval 資料＋合成波形，與 Eva 零重疊 | 凍結，逐檔前綴校準；預訓練標籤未知 | 前綴＋全檔，離線 | `{}`；有 Tuning 與擾動結果，訓練來源未披露 | **7.02M**；CUDA/CPU；1.70 / 15.16 秒 | [PR96](https://github.com/TheDatumOrg/TSB-AD/pull/96)、[PR95](https://github.com/TheDatumOrg/TSB-AD/pull/95)；Binary |
| **VERITY-AD** | .6061 / — | NumPy/sklearn，按前綴建立基準，核心演算法未公開 | 未知 | 無 | 無標籤前綴校準 | 前綴＋全檔，離線 | `{}`；作者稱 Tuning 未用於 HP search | CPU；3.86 秒 | [PR78](https://github.com/TheDatumOrg/TSB-AD/pull/78)、[wrapper](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/model_wrapper.py#L692-L697)；Binary |
| **Anlu** | .5993 / — | 凍結雙編碼器，32-token 參考記憶、四層 gated adapters，反事實監督 | 否，1D patch 16 | 合成單變量，遮罩重建＋異常分類 | 約百萬合成樣本，訓練 memory/adapters；Eva 只存參考前綴 | 前綴最多 10k＋全 query，窗 10k、步 1,500；榜線上 | 固定 s38000；全檔統計量，checkpoint 選法未確認 | 94.86M；CUDA/CPU；1.19 秒 | [論文](https://arxiv.org/pdf/2610.06180)、[模型卡](https://huggingface.co/thu-sail-lab/Anlu)、[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/Anlu.py#L109-L174) |
| **Time-RCD+MAFT (FT)** | .5856 / — | Time-RCD 與 MultiAdapter 分數加法或乘法融合 | 主體 1D；adapter 未知 | Time-RCD 合成監督 | 作者稱逐檔前綴訓練，亦可載入預存 adapter；無明示傳入標籤 | 前綴＋全檔，離線 | 主庫固定參數；作者重現程式有 **23 組來源設定**，來源未解釋 | 基底約 35.5M；CPU 預設，5 epochs；時間未知 | [PR69](https://github.com/TheDatumOrg/TSB-AD/pull/69)、[wrapper](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/model_wrapper.py#L603-L641)；Binary |
| **VETime** | .5675 / .3882 | RGB 週期折圖、MAE ViT-B、Time-RCD 時序分支、視覺時間對齊及門控融合 | **是，ViT，無 VLM** | MAE＋Time-RCD；論文稱 0.5B 公式合成點 | 合成異常監督，時序 LoRA、對比學習、融合；無目標 FT | 全檔，不取前綴，離線 | 論文稱 HP 只用合成驗證集；榜單額外讀出選法未知 | 論文 157.96M；單 H20；0.43 / 3.34 秒 | [論文](https://arxiv.org/html/2602.16681v2)、[PR105](https://github.com/TheDatumOrg/TSB-AD/pull/105)、[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/VETime.py#L1056-L1113) |
| **TSPulse (FT)** | .5516 / .3866 | 時域、FFT 重建及預測誤差，多頭選擇 | 否，1D patch 8 | 約 1B 樣本；Monash、LibCity 等，作者稱與評測互斥 | 每個 Eva 檔無標籤前綴做遮罩重建，最多 20 epochs；短檔縮短或跳過 | 前綴＋全檔；榜線上 | Tuning 標籤按來源選頭；論文 U FT .52，榜單 .5516 | 1.06M；CPU 可推論，FT 宜 GPU；每檔未報 | [論文](https://proceedings.iclr.cc/paper_files/paper/2026/file/6572721b15834cb37599abec23b5784f-Paper-Conference.pdf)、[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/TSPulse.py#L113-L245) |
| **TSPulse (ZS)** | .4801 / .3610 | 同上，直接使用預訓練頭 | 否 | 同 FT，自監督 | 不更新模型；仍用 Tuning 標籤選模式 | 全檔，無前綴；榜線上 | 聚合窗選 96，逐來源選 time/FFT/forecast/ensemble | 1.06M；論文每批 GPU 7.16 ms、CPU 60 ms | [模型卡](https://huggingface.co/ibm-granite/granite-timeseries-tspulse-r1)、[教學](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/tutorials/TSPulse.py#L34-L112) |
| **Time-RCD** | .5224 / .3168 | 8 層 Transformer 建模相對情境差異，直接逐點異常分類 | 否，1D patch 16 | **2.5B 合成點**，上下文相關異常標籤 | 無目標 FT；CE＋masked MSE | 全檔標準化後切非重疊窗；榜線上 | 論文主表 5k，榜單 15k；選擇來源未確認 | 論文 35.5M；GPU 10k / 15k 為 21.8 / 86.2 ms | [論文](https://arxiv.org/html/2509.21190v5)、[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/Time_RCD.py#L450-L482) |
| **SRSA** | — / .4731 | 時間及跨通道注意力，六尺度降採樣，對齊 logits 後 Softplus 平均 | 否，時空 patch | 合成多變量，201.6 萬窗語料池；異常、根因 BCE＋遮罩 MSE | 凍結 16k step，無目標 FT | 全檔觀測，雙向離線 | 在 12 個內容不重疊 M-Tuning 檔五選一；作者披露曾在公開 benchmark 分析失敗及比較 checkpoint | 全 29.51M，推論 22.41M；A100 174.35 秒 | [模型卡](https://huggingface.co/ayumurephael/SRSA-256-step16000)、[PR93](https://github.com/TheDatumOrg/TSB-AD/pull/93) |
| **MOMENT (FT)** | .3857 / — | T5 式時序 encoder，重建誤差評分 | 否 | Time-series Pile，含 TSB-UAD、UCR 分類、Monash 等 | 每檔無標籤前綴，遮罩 30% patches、MSE、2 epochs | 前綴＋全檔滑窗；榜線上 | Tuning 選窗 64；有同源污染風險，預設空驗證集問題 | Base 約 113.5M；指定 CUDA；第三方約 44 秒/檔 | [程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/MOMENT.py#L21-L145)、[第三方表2](https://arxiv.org/html/2611.40311v1) |
| **MOMENT (ZS)** | .3790 / — | 同模型直接重建，滑窗分數置中補齊 | 否 | 同 FT，自監督 | 無目標 FT | 全檔，無前綴；榜線上 | 同窗長、同源風險、全檔正規化 | 同模型，第三方約 43 秒/檔 | [原論文](https://arxiv.org/html/2402.03885v1)、[程式](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/MOMENT.py#L57-L84) |

---

## 二、最重要的技術發現

### 2.1 VETime：視覺路線與我們的差異

論文：[VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection](https://arxiv.org/html/2602.16681v2)，NeurIPS 2026。

VETime 使用三個主要步驟：

#### A. Traceable Image Conversion

[VETime.py L31–168](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/VETime.py#L31-L168)：

1. 從最多前 20,000 點用 ACF 估計週期。
2. 移動平均分解序列。
3. 將原始值、趨勢、殘差分別映射為 RGB 強度。
4. 根據週期折疊成二維影像；週期不足時採近方形布局。
5. Resize 到 224×224，保留原始索引與折疊座標。

這是一種**密集數值影像**。相較於 ViT4TS 式滑窗折線圖，它可以在一張圖內容納更長的時間上下文。

#### B. 視覺與時序編碼器

論文 §3、Appendix B.5：

- 影像端：凍結 MAE ViT-Base，768 維。
- 時序端：Time-RCD 初始化的 8 層 Transformer，512 維。
- 時序端使用 LoRA，rank 8、alpha 16。
- 將視覺 token 還原至時間座標，再做跨模態 attention。
- 透過異常窗對比學習及 task-adaptive fusion，整合視覺與時序資訊。

其異常窗對比學習 AWCL 特別值得注意：短異常使用局部 patch 級對比，長異常使用跨窗池化表徵，讓模型分別學習點異常與情境異常。

#### C. 榜單 U 版實際使用融合特徵近鄰評分

**這是本次最值得注意的程式發現。**

[VETime.py L1056–1113](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/VETime.py#L1056-L1113)：

- 從 `mm_w` 第二次呼叫擷取融合 patch 特徵。
- 對每個 patch 計算與其他 patch 的均方距離。
- 排除時間上鄰近約 ±10% 的候選。
- 取最近鄰距離作為異常分數。
- 每個 patch 分數展開回 16 個時間點。
- 使用四個不同時間位移，分別排名，再取中位數。

[固定配置 L1345–1357](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/VETime.py#L1345-L1357)：

```python
window = 15008
layer_radii = (8, 6, 6, 4, 3, 2, 1, 0)
phases = (0, 4, 8, 12)
exclusions = (0.1,)
```

M 版另融合分類與新穎度分數：

- 分類排名權重 25%。
- 新穎度排名權重 75%。
- 平滑窗 64。

參見 [L1224–1233](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/VETime.py#L1224-L1233)。

因此，VETime 的榜單表現包含額外的特徵空間異常評分與相位融合貢獻。

#### D. VETime 的 synthetic-only 證據

論文 Appendix B.3 明確指出：

> “VETime is trained solely with anomaly supervision on a synthetically generated corpus (0.5B points) constructed from mathematical equations.”

以及：

> “All model selection, early stopping, and hyperparameter configurations … are determined exclusively on a held-out validation set split from our synthetic corpus.”

這與我們的研究限制高度相容。

仍須保留兩個限制：

1. 原始影像 MAE 權重的預訓練語料未在本次查核中逐一核實。
2. 榜單版另外使用 U/M checkpoint、四位移、局部 attention 半徑與近鄰讀出，未找到獨立的選參紀錄，不能將論文的隔離聲明直接延伸為榜單所有細節的獨立證明。

論文亦使用逐檔 POT 取得二值指標，其方式不符合我們禁止真實資料定標的限制；榜單 U 的連續 VUS-PR 評分路徑不需要這一步。

---

### 2.2 Anlu：合成反事實監督

[Anlu 論文](https://arxiv.org/pdf/2610.06180) 的主要創意是：

同一段 query，可以因 reference 不同而得到相反的異常標籤。

例如：

- 正常情境 A：固定週期應有尖峰 → 缺少尖峰是異常。
- 正常情境 B：該段本來就不應有尖峰 → 同一段 query 是正常。

模型必須學會比較 reference，單靠 query 的形狀無法同時滿足兩種標籤。

訓練方式：

- 合成單變量語料預訓練 Toto-style backbone。
- 約百萬個合成樣本訓練 reference memory 與 gated adapters。
- 凍結雙 encoder、原始分類及重建頭。
- 將參考序列壓縮至 32 tokens。
- 在第 3、5、7、8 層注入參考資訊。

論文消融：

| 條件 | U VUS-PR |
|---|---:|
| 凍結 backbone，無 reference | .542 |
| Anlu，reference 改成全零 | .499 |
| Anlu，正常 reference | .607 |

正式榜單為 .599281。[模型卡](https://huggingface.co/thu-sail-lab/Anlu)說明使用現行 `find_length_rank(..., rank=1)` 與 250 thresholds，舊版 metric-window fallback 結果另行保存。

**可移植之處是反事實的合成訓練方式。** 我們不需要採用官方 `tr` 邊界，可以改用固定過去上下文，讓 N6 或額外輕量分支學習相對異常。

---

### 2.3 Time-RCD+MAFT：FT 與逐來源設定的疑點

主庫 [model_wrapper.py L603–641](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/model_wrapper.py#L603-L641)：

- `adapter_mode="train"`
- `epochs_adapter=5`
- `lr_adapter=1e-3`
- 預設 CPU。
- 傳入完整 `data_test` 與編碼前綴長度的檔名。

主庫 [HP_list.py L349](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/HP_list.py#L349) 使用：

```python
win_size = 512
weight = 0.2
fusion = "mul"
lr_adapter = 1e-3
epochs_adapter = 5
```

作者在 [PR69](https://github.com/TheDatumOrg/TSB-AD/pull/69) 另外提供重現倉庫。其 [README](https://github.com/chy181/TSB-AD/blob/8df271b9502f4bfabdd1591277bbc3eae97ef4d9/README.md#L133-L144) 明確表示：

> “train the MAFT adapter from the prefix split encoded in the file name”

但該倉庫的 [HP_Tuning_U_MAFT.py L30–52](https://github.com/chy181/TSB-AD/blob/8df271b9502f4bfabdd1591277bbc3eae97ef4d9/benchmark_exp/HP_Tuning_U_MAFT.py#L30-L52) 使用 **23 組來源專屬設定**：

| 來源 | Window | Fusion | Weight |
|---|---:|---|---:|
| UCR | 512 | add | .10 |
| WSD | 512 | mul | .99 |
| MITDB | 64 | mul | .30 |
| IOPS | 64 | mul | .50 |
| MGAB | 512 | mul | .20 |
| SMD | 512 | add | .99 |
| YAHOO | 64 | mul | .01 |

甚至 CATSv2、Daphnet、Power、SWaT 這四個不存在於 U-Tuning 的來源，也有專屬設定。

此外，[L120–200](https://github.com/chy181/TSB-AD/blob/8df271b9502f4bfabdd1591277bbc3eae97ef4d9/benchmark_exp/HP_Tuning_U_MAFT.py#L120-L200)：

- 預設讀取 `TSB-AD-U-Eva.csv`。
- 依資料來源選擇既定設定。
- 傳完整檔名給 binary，包含 `_1st_`。
- 主庫則使用人工構造的 `_1st_0` 檔名。

**判讀：**

這是需要揭露的可比性風險。腳本本身套用固定表，標籤用於事後評分；現有證據不足以斷言作者使用 Eva 標籤搜尋參數，或利用 `_1st_` 位置。

目前亦無法確認正式 .585595 使用主庫統一設定或作者的來源專屬設定。

---

### 2.4 TSPulse：ZS 與 FT 都用了 Tuning 標籤

[TSPulse ICLR 2026 論文 Appendix A.11.3](https://proceedings.iclr.cc/paper_files/paper/2026/file/6572721b15834cb37599abec23b5784f-Paper-Conference.pdf) 描述得非常明確：

> “In both workflows, models are allowed to use the tuning data (with labels) for hyperparameter optimization.”

具體步驟：

1. 在 64、96、128 三種 aggregation window 中選出 96。
2. 對每個來源資料集，在 Tuning 上評估四種 scoring mechanism。
3. 依來源選擇最佳 head。
4. 將同一選擇同時用於 ZS 與 FT。

原文：

> “Now, for each dataset, we choose the best scoring mechanism for that dataset.”

> “This is performed only once with the zero-shot workflow of TSPulse, and the selection is utilized in both zero-shot and fine-tuned workflows of TSPulse.”

主庫亦有直接證據：[tutorials/TSPulse.py L34–68、99–112](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/tutorials/TSPulse.py#L34-L112) 會從 Tuning 結果建立來源對應模式表。

#### FT 更新哪些資料？

[TSPulse.py L113–227](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/TSPulse.py#L113-L227)：

- 每檔使用自己的前綴。
- 遮罩重建，不傳異常標籤。
- 一般情況前綴切 80/20 training/validation。
- 少於 3,000 點時不切 validation，最多 5 epochs。
- 少於模型 context length 或有效訓練窗太少則跳過 FT。
- 預設可以更新 backbone。

[模型配置](https://huggingface.co/ibm-granite/granite-timeseries-tspulse-r1/blob/main/config.json) 的 context length 為 512。

我另外核對提交 CSV，發現：

- U 有 **76 檔** `tr<512`，FT 和 ZS 的 VUS-PR 差異均小於 0.00001。
- M 有 **23 檔** 同樣如此。

所以 FT 欄位包含部分實際未更新權重的檔案。

#### FT 的實際提升

| 方法 | ZS | FT | 差值 |
|---|---:|---:|---:|
| TSPulse U | .480138 | .551588 | **+.07145** |
| TSPulse M | .360997 | .386577 | +.02558 |
| MOMENT U | .379038 | .385707 | +.00667 |

這些實驗支持**無標籤目標前綴適應有時有效**。並未直接測量以公開真實異常標籤監督 N6 的效益。

另外，ICLR 論文 Figure 4 的 TSPulse U FT 為 .52，而提交 CSV 為 .551588；[PR47](https://github.com/TheDatumOrg/TSB-AD/pull/47#issuecomment-3660657529) 指定 Python 3.12.9、Granite-TSFM v0.3.2 及 triangulation。差距的完整原因未核實。

---

## 三、Leaderboard 規則

### 3.1 提交方式與驗證

[主 README L187](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/README.md#L187)：

> “We will test and evaluate the algorithm and include it in our leaderboard.”

[benchmark_exp/README.md L15–42](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/README.md#L15-L42) 要求：

- 每個時間點有一個連續異常分數。
- 分數越高越異常。
- 輸出與輸入序列等長。
- 提供單一 self-contained script 或直接整合進主庫，優先接受後者。
- 向 `main` 開 PR。
- 提交評估結果。

其 Step 5：

> “Verify with `Run_Detector_U.py`/`Run_Detector_M.py` and submit your evaluation results … once verified we will add it to the Leaderboard.”

維護者有實際重跑紀錄。[PR71 維護者回覆](https://github.com/TheDatumOrg/TSB-AD/pull/71#issuecomment-6282216763)：

> “We ran the provided API on the TSB-AD evaluation lists.”

該例還進行了：

- 仿射轉換 `1.37*x + 2.5`。
- 標準差 1% 的 Gaussian noise。
- 比較擾動前後的排名與 VUS-PR。

因擾動下表現異常，維護者當時未接受該方法。

**結論：作者先交結果，維護者會驗證，且有獨立重跑及擾動測試的實例。** 未找到每一列都必定完整重跑、每次程式更新都重新產生成績的保證。

固定版本中沒有獨立 `CONTRIBUTING.md`，主要規則集中在上述 README 與 runner。

### 3.2 Tuning 可以用標籤嗎？

**可以用於超參數選擇。**

[TSB-AD NeurIPS 2024 原論文](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf) §4.1.1：

> “the Eval set, designated for evaluation, and the Tuning set, used for optimizing hyperparameters.”

§5.1：

> “The top-performing model on the tuning set is then selected as the proxy of this detection algorithm for further evaluation.”

官方 [HP_Tuning_U.py L32–77](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/HP_Tuning_U.py#L32-L77) 亦會讀取 Tuning 標籤，計算每個參數組合的指標。

[維護者 Issue #35](https://github.com/TheDatumOrg/TSB-AD/issues/35#issuecomment-2810312379)：

> “These hyperparameters were tuned on the TSB-AD-U-Tuning set to obtain a globally optimal configuration.”

因此我們不使用 Tuning 的約束，明顯比一般榜單方法更嚴格。

### 3.3 可否直接拿標籤訓練模型？

正式提交介面列出兩類：

| 介面 | 官方定義 |
|---|---|
| `Unsupervised` | “fits and scores the same series” |
| `Semisupervised` | “fits on the (anomaly-free) train prefix, scores the test series” |

來源：[benchmark_exp README L15–21](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/README.md#L15-L21)。

原論文 §2.2 確實定義 supervised：

> “supervised, which requires labeled normal and anomalous instances.”

但現有提交介面沒有 supervised runner。

[Run_Detector_U.py L45–87](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/Run_Detector_U.py#L45-L87) 與 [M runner](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/benchmark_exp/Run_Detector_M.py#L45-L87) 均將 `Label` 分離：

```python
data = df.iloc[:, 0:-1].values.astype(float)
label = df['Label'].astype(int).to_numpy()
data_train = data[:int(train_index), :]

output = run_Semisupervise_AD(
    args.AD_Name, data_train, data, **Optimal_Det_HP
)
```

評估標籤在 detector 輸出後才用於 `get_metrics`。

| 使用方式 | 判讀 |
|---|---|
| Tuning 標籤選超參數 | 有明確依據 |
| Tuning 標籤選各來源 scoring head | 有已收錄先例 |
| 每個 Eva 檔無標籤前綴 FT | 有明確依據 |
| 合成異常標籤預訓練 | 有多個已收錄先例 |
| 外部公開真實標註資料預訓練 | 未查到全面禁止，也沒有明確適格性保證 |
| 直接拿 Tuning 標籤學神經網路權重 | 未明確授權，超出已明定的 HPO 用法 |
| Eva 標籤訓練、選參、定標 | 破壞留出評估，不應採用 |

特別需要區分的是：Tuning 上從四個 scoring heads 選一個，與用其逐點標籤反向傳播訓練 N6，監督程度有實質差異。

### 3.4 `train prefix` 的來源與潛在標籤資訊

[維護者 Issue #6](https://github.com/TheDatumOrg/TSB-AD/issues/6#issuecomment-2550137783)：

> “the entire time series is used as test data, and the initial portion of the time series—assumed to be normal or containing a minimal number of anomalies—serves as the training data for semi-supervised methodologies.”

其前綴選法：

> “we use the smaller value between the index of the first anomaly and the initial 25% of the time series as the training set”

最低 500 點。

[Issue #39](https://github.com/TheDatumOrg/TSB-AD/issues/39#issuecomment-2864876922) 明確確認存在前綴包含異常的情形。

依固定檔名清單計算 `1st<tr`：

- U Eva：34 檔。
- M Eva：20 檔。

Anlu 論文實際按標註計算，則報 U 的 35 個前綴含異常。兩者統計口徑不同。

**重要：即使沒有把 `Label` 向量交給模型，`tr` 邊界本身仍可能帶有標註衍生資訊。** 對我們的嚴格 protocol，建議繼續避免依賴 `tr`。

### 3.5 是否允許逐資料集超參數？

官方整合說明要求：

> “the single best config used by `Run_Detector_U/M.py` (required)”

搜尋網格則是 optional。

因此原始 benchmark 以全域最優設定為主。不過：

- TSPulse 有明確使用逐來源 Tuning 決策的先例。
- MAFT 作者程式有完整 23 來源參數表。

較合理的解讀是：已有逐來源固定選擇策略被採用，但沒有證據表示可以任意依 Eva 表現回頭決定每個來源的策略。

### 3.6 Online 的確切定義

[榜表 HTML L184–188](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/docs/static/leaderboard/TSB-AD-updated.html#L184-L188)：

> “Online means a method can score a stream: scores already given do not change when later points arrive, apart from a delay of at most one window.”

這個定義允許一整個視窗延遲。

另有幾個值得注意的實作落差：

| 方法 | 榜單 Online | 程式查核 |
|---|---|---|
| Anlu | ✓ | [L146–151](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/Anlu.py#L146-L151) 使用完整 query 的 mean/std；榜註約 9,000 點延遲 |
| Time-RCD | ✓ | [L68–72](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/Time_RCD.py#L68-L72) 先對完整資料標準化 |
| TSPulse | ✓ | [L242–245](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/models/TSPulse.py#L242-L245) 使用完整 score 的最大值正規化 |
| MOMENT | ✓ | [dataset.py L160–176](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/TSB_AD/utils/dataset.py#L160-L176) 使用完整資料 mean/std，並置中滑窗 |

Anlu [官方模型卡](https://huggingface.co/thu-sail-lab/Anlu) 更明確寫道：

> “it is not a causal streaming detector.”

TSPulse 的全檔最大值正規化不改變同檔內的排序，但可能改變已輸出的分數。

所以榜上的 Online 勾選不足以證明嚴格因果。我們應將雙向 N2 與榜單一般配置比較，forward-only N2 另列為更嚴格的部署條件。

### 3.7 預訓練資料與 benchmark 重疊

未找到明確的統一禁止同源資料、強制逐檔去重或授權重疊的規則。

但原論文 Appendix D.3 明確研究了污染風險：

> “Identifying time series that a foundation model has not encountered during pretraining is challenging due to the extensive coverage of publicly available time series in their pretraining data and sometimes ambiguous data source usage.”

其 Figure 15：

| 方法 | TSB-AD-U | MOMENT 專用留出子集 |
|---|---:|---:|
| MOMENT ZS | .38 | .12 |
| MOMENT FT | .39 | .14 |
| KShapeAD | .40 | .32 |

這是值得重視的警訊，但不同子集難度亦可能影響差距。

[Time-RCD 論文 Appendix D.3](https://arxiv.org/html/2509.21190v5) 指出 MOMENT 的 Time Series Pile 包含：

- IOPS
- MGAB
- NAB
- YAHOO
- MSL
- SMAP
- SMD

[MOMENT 原論文](https://arxiv.org/html/2402.03885v1) 表示其預訓練只使用自己劃定的 train splits。

因此可以確認來源重疊風險；無法確認哪些特定 Eva 片段曾被預訓練。

### 3.8 ZS 與 FT 是否有獨立類別？

[榜表 Filter L191–237](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/docs/static/leaderboard/TSB-AD-updated.html#L191-L237) 列出：

- Category：Statistical、Neural Network、Foundation Model、Hybrid、Undisclosed。
- Pretrained。
- Open Weights。
- Online。
- Code。
- Track：U、M 或兩者。

**沒有正式的 ZS、FT 或 supervised 獨立排行榜。**

原論文 Appendix D.3 對 MOMENT 的 FT 定義：

> “fine-tuning uses the initial segments of the time series as training data”

因此 FT 是方法設定上的說明，與榜單的 Category、Pretrained 旗標分開。

---

## 四、Tuning 與 Eva 是否來自同一批資料來源？

直接比對固定版本的：

- [TSB-AD-U-Tuning.csv](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/Datasets/File_List/TSB-AD-U-Tuning.csv)
- [TSB-AD-U-Eva.csv](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/Datasets/File_List/TSB-AD-U-Eva.csv)

結果：

| 項目 | Tuning | Eva |
|---|---:|---:|
| 檔案數 | 48 | 350 |
| 來源資料集數 | 19 | 23 |
| 完整檔名交集 | 0 | 0 |
| 共同來源 | 19 | 19 |

**Tuning 的全部 19 個來源都出現在 Eva。**

| 來源 | Tuning | Eva |
|---|---:|---:|
| UCR | 6 | 70 |
| YAHOO | 5 | 30 |
| NAB | 5 | 23 |
| WSD | 5 | 20 |
| SMD | 5 | 33 |
| IOPS | 2 | 15 |
| SMAP | 2 | 17 |
| MSL | 2 | 7 |
| MITDB | 1 | 7 |
| SVDB | 2 | 18 |
| MGAB | 1 | 8 |
| SED | 1 | 2 |
| Exathlon | 2 | 30 |

只有 CATSv2、Daphnet、Power、SWaT 各一檔僅見於 Eva。

M 的 [Tuning](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/Datasets/File_List/TSB-AD-M-Tuning.csv) 與 [Eva](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05/Datasets/File_List/TSB-AD-M-Eva.csv) 則是 20/180 檔，完整檔名交集 0，共同來源 11 個，Eva 共 17 個來源。

完整檔名不相交，仍不能排除相同原始記錄被重切、跨 U/M 投影或重複觀測。

因此以 Tuning 標籤訓練 N6，應認定為**同域監督學習**。

---

## 五、若用公開標註資料訓練 N6，可以與榜單比較嗎？

**可以在相同 Eva 350 檔和 VUS-PR 下報告數值，但必須單獨揭露監督來源。** 若使用與 Eva 來源、記錄及片段隔離的公開標註資料，先完成 N6 訓練再凍結，測試僅輸入觀測值，可描述為「外部監督預訓練、目標零適應」，介面走 `Unsupervise_AD_Pool`，申報 `Pretrained=Yes`；凍結 ViT 加神經融合可提報 Foundation Model，另混入統計偵測分支時可考慮 Hybrid，最終分類由維護者判定。若直接以 U-Tuning 異常標籤學 N6 權重，應標示為「TSB-AD 同域監督」，其用途超出已明定的超參數搜尋，不能假定與現有 FT 同條件或必獲收錄。這兩種版本都違反目前 synthetic-only 主線限制。

是否值得做，還取決於現有五路分數是否已保留漏報事件的辨識資訊。若五路都沒有產生有用訊號，單純增加 N6 的監督量仍有上限。

---

## 六、從官方 CSV 看各方法的互補性

下列是公開提交結果按來源計算的平均值，沒有執行任何 detector。

| Dataset | N2 | VETime | Anlu | Time-RCD | TSPulse FT | MAFT | TopoVoid |
|---|---:|---:|---:|---:|---:|---:|---:|
| MGAB | .006 | .036 | .014 | .049 | .005 | .049 | .183 |
| MITDB | .172 | .343 | .622 | .327 | .274 | .342 | .474 |
| WSD | .183 | .700 | .295 | .249 | .488 | .527 | .746 |
| SED | .243 | .328 | .540 | .524 | .054 | .812 | .908 |
| SVDB | .284 | .429 | .563 | .208 | .556 | .268 | .709 |
| IOPS | .359 | .545 | .491 | .458 | .424 | .526 | .596 |
| UCR | .414 | .359 | .392 | .363 | .360 | .356 | .667 |
| SMAP | .980 | .687 | .568 | .453 | .792 | .513 | .955 |
| Exathlon | .985 | .934 | .937 | .889 | .870 | .969 | .947 |

幾項值得研究的現象：

- VETime 整體與 N2 接近，但在 WSD 差距非常大，表示兩種影像呈現及評分方式可能有不同強項。
- Anlu 在 MITDB、SVDB 表現突出，與 reference-conditioned detection 在節律訊號上的潛力一致。
- UCR 有 70 檔，占總分 20%。N2 在該來源已高於 VETime、Anlu、Time-RCD、TSPulse FT、MAFT。
- MGAB 對多數方法都困難。
- SMAP、Exathlon 是現有 N2 的明顯優勢。

這些結果僅供描述及理解機制。依 synthetic-only 規則，不應用它們決定資料集路由、融合權重或 HP；來源均值也無法證明不同方法在同一異常事件上互補。

---

## 七、最值得移植的五項構想

以下排名以實作成本、能否補足短事件偵測、及 synthetic-only 相容性為依據。GB10 成本為工程估算，未進行硬體實測。

### 1. Time-RCD／VETime 的高解析度逐點分支

**最高優先。**

借用時序模型的逐點分類能力，新增一條原始 1D 分支：

- 原始訊號。
- 一階差分。
- 短窗殘差。
- 多尺度 temporal convolution。
- 輸出逐點異常 logit，交由 N6 融合。

合成資料涵蓋短脈衝、缺拍、局部形狀破壞、正常尖峰及情境相關異常。

| 項目 | 判斷 |
|---|---|
| Synthetic-only | 完全相容 |
| 整合方式 | 保留 frozen ViT，增加分支 |
| GB10 成本 | 約 0.1–1M 參數的輕量頭，無額外 ViT 前向 |
| 主要風險 | 合成異常過於簡單，容易把正常高頻活動誤判成異常 |

這項構想直接針對短事件完全漏報的瓶頸。

### 2. VETime 的 patch 位移與局部新穎度評分

使用既有 frozen ViT patch embeddings：

1. 在固定上下文窗內計算最近特徵距離。
2. 排除時間相鄰 patch。
3. 增加半個 patch 位移的第二組視窗。
4. 使用合成資料決定固定的融合尺度。

| 項目 | 判斷 |
|---|---|
| Synthetic-only | 相容；避免照搬全檔排名校準 |
| 整合方式 | 增加 score stream |
| GB10 成本 | 單相位可快取既有 token；雙相位最多約 2× ViT 前向 |
| 主要風險 | 重複異常可能互為近鄰，多相位中位數可能壓低短峰 |

因果版應限制候選來自歷史資料。

### 3. Anlu 式反事實合成訓練

建立成對合成情境：

- 局部形狀相似。
- 正常背景規則不同。
- 相同事件在不同背景下具有相反標籤。

在 N6 加入過去固定視窗的摘要，以零初始化門控控制其貢獻。

| 項目 | 判斷 |
|---|---|
| Synthetic-only | 完全相容，不使用官方 `tr` |
| 整合方式 | 改造 N6 輸入及訓練資料 |
| GB10 成本 | 可快取 ViT 特徵；主要增加合成資料量及輕量 adapter 訓練 |
| 主要風險 | 若僅剩五路分數且無背景資訊，反事實關係可能無法辨認 |

### 4. VETime 的 RGB 強度折圖與時間對齊

新增另一種 renderer：

- R：原始值。
- G：趨勢。
- B：殘差。
- 依週期或固定幾何折疊。
- 保留 patch 到一維時間座標的映射。

| 項目 | 判斷 |
|---|---|
| Synthetic-only | 相容，折法及尺度只用合成資料決定 |
| 整合方式 | 替換 renderer 做消融，或與原折線圖並行 |
| GB10 成本 | 單路替換約原成本；雙路約 2× ViT |
| 主要風險 | 非週期序列易折錯；縮圖可能消除短異常訊號 |

建議保留原始時間解析度分支，避免過度依賴縮圖後的局部資訊。

### 5. SRSA 多尺度 Softplus 讀出

在 N6 特徵層建立 1、2、4 倍尺度：

1. 多尺度池化。
2. 分別產生 logits。
3. 對齊回原時間點。
4. Softplus 後平均，並保留全解析度路徑。

| 項目 | 判斷 |
|---|---|
| Synthetic-only | 相容 |
| 整合方式 | 現有 N6 增加多尺度讀出 |
| GB10 成本 | 約 1.75× 小頭位置數，ViT 成本不變 |
| 主要風險 | 粗尺度壓低短峰；置中插值會造成未來資訊滲入 |

因果版應將已完成的區塊對齊至末點，並明確記錄延遲。

---

## 八、尚無法驗證的事項

1. **TopoVoid、VERITY、MAFT** 三個 binary 的完整內部機制、訓練履歷與資料隔離。
2. TopoVoid 所稱 non-eval 語料的實際清單及標註方式。
3. MAFT 的 23 組來源設定如何選出，以及正式榜單使用哪條重現路徑。
4. VETime 榜單特有的四位移、近鄰讀出及 U/M checkpoint 選擇紀錄。
5. MOMENT 等預訓練語料與 Eva 的逐片段重疊程度。
6. TSPulse 論文 U FT .52 與提交 .5516 的完整差異原因。
7. 所有方法在相同 GB10 硬體上的實際時間。
8. 維護者是否逐列完整重跑，以及公開標註監督模型的正式適格性。

**最終建議：** 主線先保留 frozen ViT 與 synthetic-only，優先加入高時間解析度的 1D 異常訊號，再測試反事實監督和多相位特徵評分。將 ≤60 點事件命中率、固定警報預算下的誤報量與 VUS-PR 一起評估。公開標註 N6 可以作為獨立研究對照，但目前榜單的 FT 證據不足以支持直接改變主線研究限制。
