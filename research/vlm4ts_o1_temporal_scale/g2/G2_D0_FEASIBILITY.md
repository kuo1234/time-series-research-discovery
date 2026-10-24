# G2-D0：label-free、budgeted coarse-to-fine 的可行性審查（只用 CPU）

**狀態：`G2_D0_REFRAME`；Reviewer 判為 `G2_D0_REFRAME_ACCEPTED`（6386081219）。** 用語更正：文中的樂觀 hybrid 一律稱為 optimistic full-memory counterfactual，「取回 65%／88%」**不是保證能取回的比例**。§6 的 P0 草案已被 [G2_P0_MEMORY_FIDELITY_PROTOCOL.md](G2_P0_MEMORY_FIDELITY_PROTOCOL.md) 取代：原草案同時改了 memory、覆蓋、stitch 與校準四個變數，而且「約 1,000 次編碼」低估了成本。

原狀態：**`G2_D0_REFRAME`**（判定說明見 §6）。本次回應 #20 Reviewer 6385871268。

- **0 模型 forward、0 下載、0 訓練、0 付費 API。**
- 腳本 [g2_d0_feasibility.py](g2_d0_feasibility.py) 在 kuo 上以 CPU 讀取**既有的私有分數**：
  - Phase R 的 w240 分數；
  - G1 的 w28 全 memory 分數（pilot、confirm、NAB）。
- 標籤只在離線評估時讀取，候選產生規則只使用分數。
- 輸出只有彙總結果，見 [results_d0/](results_d0/)。
- A3 的 100 條與 NAB 的 11 條**都是探索集**，本檔所有數字都不是 confirm。

![coverage–cost](results_d0/g2d0_coverage_cost.png)

**圖說**：
- (a) A3（n = 100）：只依 w240 粗分數挑 K 個不重疊的 w28 窗時，異常點的覆蓋率。比較對象是同 K 的 random（20 個 seed 平均）與 evenly spaced 選法。
- (b) **樂觀 hybrid AUPRC**：在被選窗內把 w240 分數換成 w28 全 memory 分數，以被選點的 mean/std 做 moment matching，其他地方保留 w240。這個做法**假設局部 refine 的 memory 與整條序列的 w28 相同**，但實際上做不到（見 §2）。
- (c) NAB（Art n = 6、AdEx n = 5）：同樣的 hybrid 相對 w240 的 AUPRC 變化。
- 圖中的點劃線（K = 25）是「coarse 用 2 pass、memory 取 m = K 個窗」時 ≤ 2× 預算的位置。

## 1. 候選觸發是否有訊號？（有，在 A3）

| A3（每條序列有 237 個 w28 窗） | K = 4 | K = 10 | K = 25 |
|---|---:|---:|---:|
| 占用時間 | 6.7% | 16.7% | 41.7% |
| 異常點覆蓋：coarse top（R1 raw） | 0.254 | **0.531** | 0.832 |
| 異常點覆蓋：coarse top（R2 EWMA） | 0.278 | 0.540 | 0.845 |
| 異常點覆蓋：random 同 K | 0.064 | 0.165 | 0.423 |
| 異常點覆蓋：uniform 同 K | 0.070 | 0.157 | 0.402 |
| 樂觀 hybrid AUPRC：R1（w240 = 0.0665，全 w28 = 0.3059） | 0.161 | 0.223 | 0.278 |
| 取回 w28 增益的比例：R1 | 39% | **65%** | 88% |
| 取回 w28 增益的比例：random | 4% | 12% | 34% |

- A3 的事件幾乎都是單點，所以 event-hit 與點覆蓋幾乎相同。
- **NAB 長事件要把 event-hit 和 interval coverage 分開看**，不能「碰到 1 點就算找到整個事件」：
  - Art，K = 10：R1 的 event-hit 是 0.667，但 interval coverage 只有 0.208。
  - AdEx，K = 10：event-hit 0.727，interval coverage 0.483。
- **NAB 上 refine 反而傷害**：hybrid 的 AUPRC 隨 K 單調下降。K = 25 時，Art −0.056、AdEx −0.125。coarse top 選法的傷害**比 random 更大**，因為它把 w28 精準地放到事件上，而 w28 在長事件上本來就比較差。

## 2. 成本方程（以實際 forward 次數計；A3 每條序列：A 有 25 窗，B 有 237 窗）

| 成分 | 原版 2 pass | 有快取時的下界 |
|---|---|---|
| (iii) coarse 全長 w240 | 2·nA = 50 | nA = 25 |
| (i) fine reference memory（**原版 w28 定義**：整條序列所有 28 點窗的 per-position median） | nB = 237 | 237 |
| (i') fine memory（**新定義**：label-free 均勻抽 m 窗） | m | m |
| (ii) candidate fine inference | K | K；若候選屬於 memory 集合且有快取則為 0 |
| (iv) 合併、對齊、校準 | 0 次編碼（CPU：moment matching 與 align） | 0 |
| **預算上限：≤ 2 × w240 基準（以 2 pass 計 = 100）** | **50 + m + K ≤ 100，即 m + K ≤ 50** | 25 + m + K ≤ 100，前提是快取 parity 先過關 |

- **原版 w28 的 memory 本身（237）就超出預算**。所以任何 ≤ 2× 的局部 refine **一定要換掉 memory 的定義**，例如改成子抽樣。G1 的 +0.245 是在完整 memory 下量到的，**不能假設它會無損轉移到局部 refine**。~~圖 (b) 只是上界~~ 圖 (b) 只是 **optimistic full-memory counterfactual／探索性參考**，**不是數學上界**：改變 memory 或融合方式後，實際結果可能高於也可能低於它（Reviewer 6386081219）。
- D0 **無法**在 CPU 上檢驗子抽樣 memory 的 parity，因為 G1 沒有保存 embedding。這是 G2 的第一個 GPU 問題，見 §6 的 P0。
- 若只做「整條序列」的二選一（全短窗或全長窗），≤ 2× 時跑短窗的序列比例上限是 (100 − 50) / (474 − 50) = **11.8%**（selector 成本視為 0）。
- **STOP 條件**（G2 若進入 pilot）：
  1. m + K > 2·nA − coarse 成本；
  2. 子抽樣 memory 的 parity 不過關（§6 P0）；
  3. 在探索集上，coarse-top hybrid 的實際 AUPRC 取回不到 random 同預算的兩倍增益；
  4. NAB guardrail（macro ΔM1 < −0.02）在相同預算下沒有被避免。

## 3. 朴素策略與 per-series selector（[selectors](results_d0/g2d0_selectors.csv)）

| 群組 | fixed w240 | fixed w28 | ACF find_length → 選 28 的比例 | ACF selector 的 M1（成本倍數） | oracle 上界（用了標籤，不可部署） |
|---|---:|---:|---|---:|---:|
| A3（100） | 0.0665 | 0.3059 | 94% | 0.2931（8.97×） | 0.3068（9.23×） |
| NAB Art（6） | 0.2619 | 0.1635 | 17% | 0.2159（2.33×） | 0.2619（1.0×） |
| NAB AdEx（5） | 0.3751 | 0.2117 | **80%** | 0.2344（7.88×） | 0.3813（2.77×） |

- ACF（TSB-AD 式的 find_length）抓到的是**週期**：A3 與 AdEx 的中位數都是 24（每小時取樣、以日為週期），Art 是 288。
- 在 AdEx 上，ACF 選了 28，結果反而傷害；而且 ACF 本身的成本就接近 9 倍。
- 這表示「依週期選窗」與「依事件尺度選窗」是兩回事，與 [先例審查](../o1_prior_art_window_scale.md) 的分辨點 (ii) 一致。但這只是 11 條 NAB 序列上的描述，**不足以**說事件持續時間就是唯一原因。
- AutoPeriod、SuSS、MWF 沒有在 D0 實作，列為 G2 的 must-beat。依 Ermshaus 的比較，它們同樣是以週期或變異為依據，預期有同樣的問題，但**未檢驗**。

**探索性相關**（[feature correlation](results_d0/g2d0_feature_correlation.csv)，Spearman，與 ΔM1(B−A) 的相關）：
- A3：coarse 峰寬中位數 ρ = 0.43。
- NAB：超過 mean + 2std 的時間占比 ρ = −0.74（n = 11）。
- 兩者方向不一致，**沒有一個 label-free 特徵能單獨預測何時該 refine**。

## 4. 評估洩漏的規劃

- A3 的 100 條與 NAB 的 11 條已經用於 G1 與本次探索，只能當 G2 的**探索集**。在這些資料上選出的參數（K、m、合併規則）**不得**再在同一份資料上當作 confirm。
- **G2 confirm 的候選，事先保留**：
  - **Yahoo A4**：100 條，835 個事件；與 A3 同一個 Hugging Face 官方 release、同一份授權，但從未讀取；授權用途需 owner 再確認。
  - 長事件方面：NAB AWS、Traf、Tweets 等尚未讀取的子集。
- 候選閾值不得由標籤調整；任何用到標籤的 oracle 都只是不可部署的上界。

## 5. 文獻重疊與最多一個機制假設

**已有的部分**（[先例審查](../o1_prior_art_window_scale.md)）：
- cascade／coarse-to-fine：CARE（2608.01885，PARTIAL）、Lu & Zhang（Sci Rep 2026，ADJACENT）；
- 多長度掃描並重用結果：MERLIN／MADRID；
- VLM4TS 自己的 Stage 2 就是 coarse → zoom（用 VLM）；
- 子抽樣或 coreset memory：PatchCore 的 coreset。

「top-k 粗分數挑區域，再用 w28 重跑」本身**幾乎沒有方法貢獻**。

**唯一提出的機制假設 H**（可在 GPU pilot 驗證）：在 frozen ViT 的 cross-patch transductive memory 中，fine 尺度的 reference memory 可以改用「**粗尺度判定為正常的區域**」中均勻抽出的 m 個 w28 窗來建立（label-free）。這樣只需 m + K ≤ 2·nA 次編碼，就能保住 w28 在點異常上的大部分排序增益；粗尺度的分數同時提供「哪裡 refine」與「哪裡可當正常參照」兩種訊號。

**最強的反對理由**：
1. 用粗尺度的低分區當 memory 是 PatchCore／coreset 加上 self-training 式過濾的直接組合，新穎性可能只停在「移植到 ViT4TS 的時間尺度」。
2. D0 顯示 refine 在長事件上**一定**傷害，H 沒有處理何時**不該** refine，而目前也沒有任何 label-free 特徵能可靠預測（§3）。
3. G1 的增益是否來自 memory 的「乾淨度」（短窗讓每窗的事件密度從 1.55 降到 0.18）還沒有被隔離。若真是如此，H 的子抽樣 memory 可能會失去增益的主要來源。
4. 不得因為「在 ViT4TS 上尚未找到」就宣稱新穎。

## 6. 結論：`G2_D0_REFRAME`

- **可行的部分**：粗分數能把 refine 預算集中到點異常上（K = 10 時覆蓋率是 random 的 3.2 倍）。在 memory parity 的**樂觀假設**下，K = 10–25 可取回 65–88% 的 w28 增益，並且符合 ≤ 2× 預算的上限。
- **不可行或未解的部分**：
  1. 原版 w28 的 memory 成本（237）本身就超出預算，子抽樣 memory 的 parity 無法在 CPU 上驗證；
  2. NAB 長事件上 refine 會傷害，而且沒有 label-free 的保護規則；
  3. 方法新穎性弱。
- **建議改寫的研究問題**：先不設計完整的 G2 方法，改回答一個可證偽的前置問題。
  - **P0：子抽樣 memory 的 parity**。在 A3 探索集的 pilot 序列上，m ∈ {12, 25} 個 label-free 均勻抽樣（或抽自粗尺度低分區，即 H）的 w28 窗所建的 memory，在 coarse top-K 窗內打出的分數，與完整 memory 的 w28 分數有多一致（逐窗 Spearman，以及 hybrid AUPRC 取回比例）。
  - 每條序列 m + K ≤ 50 次編碼，20 條約 1,000 次編碼。
  - 這需要另外寫協定、先封存，並由 owner 授權。
- **P0 失敗**（例如 hybrid 取回比例不到 ~~樂觀上界~~ optimistic counterfactual 的一半）→ 局部 refine 路線 **STOP**。O1 的貢獻收斂為已驗證的實證與評估結論：
  - Phase R 的精確重現；
  - E1 的計數膨脹；
  - w28 在 A3 PASS、在 NAB FAIL；
  - ACF 依週期選窗會選錯尺度。
- **P0 成功** → 再設計包含「不 refine」保護規則的 G2，並在 A4 加上未讀取的 NAB 子集上做預先封存的 confirm。
