# G2-FC pilot 協定：focus+context 渲染的局部細看（封存，等待 owner 授權）

**狀態：`G2FC_SEALED_AWAITING_OWNER`（2026-10-25）。**

- 本檔與 [g2_fc_harness.py](g2_fc_harness.py)、無 forward 的預檢證據（[results_fc_preflight/](results_fc_preflight/)）一起封存。
- 本檔**不授權**任何 forward；GPU 執行需 owner 另行在對話中授權。
- 不授權：A4、新 NAB 子集、擴充序列或重跑。PR #21 維持 Draft。
- 本方向由 owner 在對話中同意進入設計，是作者獨立提出的。它**偏離** Reviewer 6392013821 的「何時不細看／gate」框架，理由見 §1.3。

## 1. 動機

### 1.1 已驗收的事實

- G1／G1N：w28 在 A3 上 ΔM1 +0.245，在 NAB 上 Art −0.098、AdEx −0.163。
- P1：w240 的 coarse 分數不會把長事件表現成長的高分區，width gate 從未觸發；取代式細看即使用隨機窗也會傷害 NAB。

### 1.2 新的探索性診斷（事後、未預登記，不改任何已記錄判定）

證據檔：[evidence_diag/](evidence_diag/)。

- **NAB 傷害不是標籤粒度造成的假象。**
  - 用 segment-matched 事件 AUC（事件內最大分數，對比同長度非事件片段的最大分數；與標籤寬度無關）衡量，w28 仍較差：Art 0.667→0.596（1/6 條序列較好），AdEx 0.872→0.838（2/5）。
  - 只標中心點、或在各種膨脹寬度下比較，結論相同。
- **A3 增益大部分是定位，小部分是偵測。** 事件落在前 1% 片段的比例：

  | 容差 k | w240 | w28 |
  |---|---|---|
  | 0 | 0.13 | 0.54 |
  | 15 | 0.46 | 0.77 |
  | 30 | 0.68 | 0.79 |
  | 60 | 0.81 | 0.88 |

- **渲染方式**：upstream 對整條序列去趨勢並 min-max 後，每張圖都固定 `ylim=(0,1)`。因此 w240 與 w28 影像的差別**只在水平方向**：每點占多少像素，以及看得到多少點。

### 1.3 推理與我對 Reviewer 框架的分歧

- 畫布固定 240 px、時間軸均勻對應時，「每點像素數 × 可見點數 = 240」。選窗長、gate、per-series 選擇器都只是在這條曲線上挑一個點。
- P1 與 D0 顯示，不看標籤的 coarse 訊號（峰寬、週期）無法告訴我們該挑哪一點。所以「何時不細看」需要的資訊並不在 coarse 分數裡，繼續設計 gate 不會有結果。
- **focus+context（非均勻時間軸）是唯一不在這條曲線上的做法**：細看視圖可以同時有高解析的焦點與約 240 點的脈絡，使 gate 變得不必要。
- 論文本身把這個兩難稱為 resolution–context dilemma，解法是第二階段的 VLM；本 pilot 是在第一階段的凍結 ViT 內處理它。
- focus+context 在人類時間序列視覺化中早已存在（Furnas 的 fisheye、SignalLens、periphery plots）。我做了兩次搜尋，沒有找到它被用作凍結 ViT 異常偵測輸入的工作，但這**不是**新穎性的證明，仍需完整的先行技術檢查。

## 2. 假設

**H-FC**：在相同候選窗與相同 sparse memory 下，focus+context 視圖會：
1. 保留 w28 細看在 A3 點異常上的大部分定位增益；
2. 因為帶有脈絡，不出現 w28 細看在 NAB 長事件上的傷害；
3. 在 NAB 上優於一般 w28 細看。

**最強反論（作者自己寫）**：
1. ViT4TS 是逐 patch 找 memory 最近鄰。若 CLIP 中間層 token 主要是局部特徵，焦點區的 patch 看不到兩側脈絡，那 FC 與 PL 在 NAB 上不會有差別（N2 失敗）。
2. 焦點區每點約 4.3 px，只有 w28（8.6 px）的一半，A3 的定位增益可能大幅縮水（A 失敗）。
3. 壓縮的脈絡區是很密的折線，可能偏離 CLIP 熟悉的分布，干擾整張圖的 token。
4. NAB 只有 11 條、17 個事件，且已在 G1N／D0／P1 中看過；A3 的 20 條 pilot 序列也在 G1／P0 中用過。PASS 只代表值得設計 confirm。
5. 焦點比例（120／240 px）與脈絡長度（左右各 106 點）是依幾何預先固定的，沒有調參空間，但也可能不是好的選擇。

## 3. 設計（全部固定，不得調整）

### 3.1 資料

| 集合 | 序列 | 備註 |
|---|---|---|
| Yahoo A3 | 20 條 G1 pilot 序列（TS 2,4,5,13,23,29,31,39,42,47,50,53,59,61,63,66,71,73,88,89） | 含 P0 的 5 條 |
| NAB Art | 6 條 | 與 G1N 相同 |
| NAB AdEx | 5 條 | 與 G1N 相同 |

全部是**探索集**。A4 與未讀 NAB 子集不碰。

### 3.2 候選與 memory

- **候選**：K=10，依 coarse s_A 的 w28 窗內最大值排序，greedy 取不重疊窗（與 P0／P1 的 R1 相同）。
- **memory**：m=12 個位置，從排除候選窗 ±3 之後的窗中均勻抽樣，seed 20261024，只抽一次。
- **配對設計**：兩種視圖使用**同一組**候選與 memory 位置，因此兩臂之間沒有 memory 抽樣的差異。

### 3.3 兩種細看視圖

所有視圖都使用 upstream 的繪圖設定：`('-', 1, '*', 0.1, 'black', ylim (0,1))`，240×240 px，dpi 100。

- **PL（plain w28）**：點 [7k, 7k+28) 均勻鋪滿 240 px，與 upstream 完全相同。
- **FC（focus+context）**：
  - 渲染點 [7k−106, 7k+28+106)，在序列邊界處截斷。
  - 左側脈絡對應 px [0,60)，焦點 28 點對應 px [60,180]（約 4.3 px／點），右側脈絡對應 px (180,240]；`xlim` 固定為 (0,240)。
  - 序列邊界處脈絡點數較少時，該側壓縮程度較低；沒有脈絡點時留白。

### 3.4 評分

- 編碼器、patch 比對、multi-scale 聚合、map 轉成欄向量，全部沿用已封存的 P0 函式（import `g2_p0_harness.py`，SHA 會檢查）。
- 每個候選窗的 28 個點，從欄向量上對應的欄位內插取值：PL 為欄 i·239/27，FC 為欄 (60 + i·120/27)·239/240。

### 3.5 合併與比較臂

- **合併規則**：取代式。在所有被細看點的聯集上，把細分數的平均數與標準差對齊 coarse（P0／P1 規則）。
- **比較臂**：
  - C：只用 coarse。
  - PL：一般 w28 細看。
  - FC：focus+context 細看。
  - PL_MAX、FC_MAX：只加不減的合併，**僅作描述**。

### 3.6 指標

- M1：raw point AUPRC。
- M2：EWMA 後的 AUPRC。
- 事件 AUC：A3 以單點計（k=0），NAB 以完整標籤窗計。
- A3 前 1% 比例：A3 事件中事件 AUC ≥ 0.99 的比例，用來衡量精確定位。
- Orion unweighted TP／FP／FN，α ∈ {0.1, 0.01, 0.001}。
- 窗層級診斷：與事件重疊的候選窗中，「細看後分數 − coarse」在事件點上的平均。

## 4. 判定（預登記）

- **A（A3 定位）**：設 Δ_PL = 前1%(PL) − 前1%(C)。要求 Δ_PL > 0，且前1%(FC) − 前1%(C) ≥ 0.5 × Δ_PL。
- **N1（NAB 非劣性）**：在 NAB 11 條序列上，macro M1(FC) − M1(C) ≥ −0.02，且 17 個事件的平均事件 AUC(FC) − 平均事件 AUC(C) ≥ −0.02。
- **N2（脈絡有用）**：在 NAB 上，macro M1(FC) > macro M1(PL)。

| 判定 | 條件 | 處置 |
|---|---|---|
| **`FC_PILOT_PASS`** | A、N1、N2 全部成立 | 只代表值得設計 confirm：完整先行技術檢查，加上 A4 與未讀 NAB 的預登記 confirm（owner 確認 A4 使用權後另行授權）。不宣稱新穎性或部署可行性。 |
| **`FC_PILOT_STOP`** | 其餘情況 | 停掉方法線，碩論收斂為評估與機制面的實證。不調焦點比例、脈絡長度、K、m 或合併規則，也不換指標。 |
| **`FC_TECH_BLOCKED`** | 任何技術檢查失敗 | 見 §5 |

- 任何一條序列的 PL 渲染與 upstream 影像有差異（逐窗、在編碼之前檢查）、checkpoint SHA 不符、P0 harness SHA 不符、出現非有限分數、超出預算或超時，都立即停止，不 fallback、不重跑。

## 5. 成本與上限

- 每條序列 2 種視圖 × (K + m) = 44 次編碼，31 條共 **1,364 次**。硬上限 2,000 次、1 h，每條序列開始前都會檢查。
- 部署成本與 sparse cascade 相同：cache 下為 nA + m + K，A3 上為 1.88× w240。FC 每張圖畫 240 個點，渲染的 CPU 成本較 PL 稍高，但編碼次數相同。
- **執行方式（授權後）**：在 kuo 上 stage `g2_fc_harness.py` 與 `g2_p0_harness.py`，核對 SHA，啟用 `$HOME/vlm4ts_phase_r/venv`，執行 `timeout 1h python g2_fc_harness.py run $HOME/vlm4ts_phase_r <空的 OUT>`，不設 `FC_MOCK`。

## 6. 封存前的無 forward 證據（[results_fc_preflight/](results_fc_preflight/)）

- `prepare`（CPU）：31 條序列 × 22 個窗，PL renderer 與 G1 存下的 upstream 影像 **max|Δ| = 0.0**。FC 幾何檢查全數通過：x 座標嚴格遞增、焦點恰好落在 px 60–180、可見 240 點、序列起點處左側留白。
- 範例圖只用公開的 NAB `art_daily_jumpsup`，候選窗 177：`example_plain.png` 與 `example_fc.png`。依授權條款，從不渲染 Yahoo 資料作為公開檔案。
- MockCLIP 端到端 smoke：1,364 次編碼、30.7 s，判定為 `MOCK_SMOKE_ONLY:FC_PILOT_STOP`。這只證明流程可以跑完，**不是證據**。
