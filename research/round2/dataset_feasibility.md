# Round 2：資料集可行性

本輪**未下載**任何資料。
**關鍵判斷**：R2-1、R2-2 都在改跨通道機制。依 MixBench-TS 的量測，標準資料集（ETT、Electricity、Weather、Traffic 等）的滯後耦合很弱，CI 模型在 10/10 個標準資料集上勝出。所以標準資料集**無法單獨證明**跨通道改良有效，只能當作「沒有傷害」的檢查。主要證據必須來自已量測、確實有耦合的資料。

## 1. 主要驗證資料：MixBench-TS 的耦合資料集

MixBench-TS（arXiv 2609.32656，Table 4–5）列出 10 個真實資料集。其中 MI_lag > 50% 的 7 個稱為 **MixBench-TS-Core**，CD gain 都 ≥ +1.1%。

| 資料集 | 通道數 | 長度 | 取樣 | 領域 | MI_lag / CD gain（MixBench Table 5） | 上游來源（依 MixBench 說明） | 取得方式 |
|---|---|---|---|---|---|---|---|
| Bavaria-Donau | 11 | 31,250 | 15 分 | 水文 | 78% / +11.1% | CausalRivers（Stein et al., 2025） | https://github.com/CausalRivers/causalrivers（repo 存在，未標授權） |
| Bavaria-Iller | 4 | 59,502 | 15 分 | 水文 | 67% / +3.4% | CausalRivers | 同上 |
| Current-Velocity | 6 | 174,425 | 20 分 | 海洋（27 個部署） | 83% / +3.1% | TIME benchmark（Qiao et al., 2026） | 待確認（本輪未查 TIME 的官方連結） |
| CzeLan | 11 | 19,934 | 30 分 | 環境 | 82% / +3.0% | TFB | TFB / DUET README 提供的前處理資料（Google Drive） |
| ZafNoo | 11 | 19,225 | 30 分 | 環境 | 57% / +1.8% | TFB | 同上 |
| AirQuality | 132 | 35,064 | 1 小時 | 環境 | 54% / +1.5% | Beijing Multi-Site Air Quality（UCI，doi 10.24432/C5RK5G） | UCI |
| 其餘 4 個（AQShunyi、WaterQuality-Darwin、Wearable、HouseholdPower） | 6–24 | — | — | — | 見 MixBench Table 13（本輪未抄錄） | TFB、TIME、Baigutanova et al. 2025、UCI household power | 部分待確認 |

可行性要點：
- **CzeLan、ZafNoo、AQShunyi 已在 DUET 官方 repo 的 TFB 腳本中**，例如 `scripts/multivariate_forecast/AQShunyi_script/DUET.sh`。可以直接以原作者設定重現 DUET 的結果，這是 R2-1 最便宜的起點。
- **CausalRivers 有真實的河川上下游因果圖**。可以直接檢查模型學到的通道遮罩是否對應真實物理連接，不需要自建合成資料。這是 R2-1 機制驗證的關鍵。
- 多數耦合資料集的通道數在 4–24 之間，訓練成本低，CPU 可行，但較慢。
- MixBench 的匿名 repo 載有各資料集的取得指引，本輪未開啟。正式實驗前需確認它是否仍可存取，以及資料切分方式。

## 2. 「沒有傷害」檢查用的標準資料集

| 資料集 | 來源 | 用途 |
|---|---|---|
| ETTh1 / ETTm1 | https://github.com/zhouhaoyi/ETDataset | 弱耦合情境下，改良不應變差 |
| Weather | THUML Time-Series-Library 的資料（TFB 也收錄） | 同上 |
| Electricity（321 通道） | 同上 | R2-2：作者在此設 K=20–30，用來檢查高維下的預算分配 |

## 3. 資料是否真能驗證研究問題

| 候選 | 需要的資料性質 | 是否具備 |
|---|---|---|
| R2-1 | 「頻譜形狀相似」與「真正耦合」不一致的通道組；以及有外部真值的耦合結構 | **具備**：CausalRivers 有真值圖；MixBench 有逐對的滯後 MI |
| R2-2 | 不同變量的耦合程度不同（有些變量沒有有用來源） | 部分具備：MixBench 的逐對 MI 可量化異質性；需在 S0 先統計各目標變量的有效來源數分佈 |

## 4. 不採用
- 自建大型合成資料：不作為主要證據。必要時只用 MixBench 已公開的合成耦合產生器做單元測試。
- TSB-AD：只與備選 R2-4（AxonAD）有關，本輪不主推。
