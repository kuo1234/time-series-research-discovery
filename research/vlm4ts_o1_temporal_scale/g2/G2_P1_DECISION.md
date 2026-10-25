# G2-P1 決策文件：何時值得局部細看、何時不該細看

**狀態：v0 預登記（在 CPU 預檢跑真實資料之前封存）。** 依據 Reviewer 6392013821：G2-P0 已驗收為 `P0_APPROX_VIABLE`，G2-P1 只做設計與 CPU 探索，不做 GPU。

- 本階段**不授權**：GPU、VLM、下載、A4、新 NAB 子集。PR #21 維持 Draft。
- 已做的唯一實際執行：在 kuo 上以 1 條序列（A3 TS1）跑 smoke，只輸出形狀與計數（T=1680、nA=25、nB=237、分數有限、gate 全數通過），**沒有計算任何指標**。
- §5 的結果會在本檔封存並推送之後才產生；§1–§4 之後不再修改（若有修正，以附錄形式追加）。

## 0. 對 Reviewer 6392013821 的逐項回應（我的判斷）

| Reviewer 要求 | 我的判斷 |
|---|---|
| H 降級為未支持 | **同意。** 這也是我在 P0 結果中的判讀。 |
| F 的唯一細編碼下界是 237，不是 247；必須同時報 no-cache、cache-matched 與實測成本 | **同意，並更正我的措辭。** P0 結果文件 §5 的「memory 可壓縮約 20 倍而無損」是概念性計數，不能當成系統加速比。更正後的成本帳見 §3：在 cache 對 cache 的公平比較下，A3 上 UX12 cascade 是 **1.88×**（不是 1.44×），m=25 是 **2.40×，已超出 ≤2×**。 |
| UX12 不比 U12 好，兩者都保留 | **同意。** 兩者都只是 sparse-memory baseline，「排除候選窗」不是新意。 |
| 若想不出可區分的機制，就建議 REFRAME/STOP | **同意。** 我只提一個假設（§1），並預先寫下它失敗時的處置（§2.4）。 |
| CPU 預檢只能用 full-memory 反事實，不能取代 sparse-memory 的 NAB GPU 驗證 | **同意。** 我另外補一點：sparse memory 在 NAB 上可能比在 A3 上更差（長事件約占序列 10%，12 窗 memory 平均約有 1.2 窗落在事件內）。所以就算預檢 PASS，也只能算必要條件。 |
| 研究重點轉向「何時細看、何時不細看」 | **同意。** 這也是本文件的主軸。 |

另外補充一個 Reviewer 沒有提到的事實：D0 已經算過 per-series 的 coarse 峰寬特徵。它在 A3 上與 dM1 呈**正**相關（ρ=0.433，n=100），在 NAB 上近似無關（ρ=−0.091，n=11）。因此「峰越寬越不該細看」若做成 **per-series** gate，已被這批探索資料否定。§1 的 gate 改在 **per-candidate** 層級、以 coarse 窗長為門檻；但它與 D0 的觀察使用同一批資料，這是已知的 selection 風險（§2.5）。

## 1. 唯一的機制假設：context starvation

**假設 H-CS**：
- 現象：w28 在 NAB 長事件上造成傷害（G1N：Art ΔM1 −0.098，AdEx −0.163），在 A3 點異常上獲益。
- 主因假設：28 點細窗若完全落在長事件內部，就看不到正常背景。它的分數接近 memory 中位數，於是以「取代」合併時，會把 coarse 已有的高分證據抹掉。
- 點異常則完整落在 28 點窗內，細窗能把 coarse 的寬峰收窄（sharpen）。

**由 H-CS 導出的單一 gate（G-W，在細編碼之前決定，不看標籤）**：
- thr = mean(s_A) + 2·std(s_A)。這沿用 D0 既有定義，不是為本 gate 調出來的。
- 對候選窗 c（span 為 [7c, 7c+28)），L_c = 所有與 span 相交的「s_A > thr 的最大連續段」中最長者的長度；若 span 內沒有高於 thr 的點，L_c = 0。
- **L_c ≤ 240（一個 coarse 窗長）才細看**；否則保留 coarse 分數、不 refine。門檻 240 來自 coarse 窗的幾何，不調參。
- 候選仍取 K=10：依 coarse 窗內最大值排序、greedy 取不重疊窗，只從通過 gate 的窗中挑（refill，保持同編碼預算）。

**可證偽的預測**：
1. NAB 上 always-refine 傷害的主要來源，是完全落在事件內部的候選窗。這些窗以 matched 細分數減去 coarse 分數，平均應為負。
2. G-W 能把 NAB 傷害壓到非劣性邊際內，同時保留 A3 大部分增益。

**與既有方法的區分**：
- cascade 以分數**大小**挑候選，正好會把長事件內的高分窗送去細看，也就是傷害的來源；G-W 依據的是 coarse 證據的**時間寬度**。
- coreset／sparse memory 只處理 memory。
- random-K 不看分數。
- ACF 選的是週期，不是事件尺度（D0 已示範）。

**最強反論（我自己寫）**：
1. **G-W 可能只是資料集身分的代理。** 在這批資料上，它可能只是把「A3 點異常」與「NAB 長事件」分開，並沒有在資料集內部做出決策。對策：報告各資料集被 gate 掉的候選比例；若 A3 幾乎全通過、NAB 幾乎全不通過，就應視為 per-dataset 開關，不是機制。
2. **先行技術。** 「依響應寬度或正規化響應選尺度」是 scale-space 自動尺度選擇（Lindeberg）與 MERLIN／MADRID 選 discord 長度的老概念。即使 PASS，新穎性也只限於「在 ViT4TS 預算 cascade 中，用 coarse 證據寬度決定不細看」，偏工程。
3. 用的是 **full-memory 反事實**；sparse memory 的細分數分布可能不同。
4. **NAB 只有 11 條**（Art 6、AdEx 5），而且已在 G1N 與 D0 中看過；任何規則都可能過擬合。
5. thr 用 mean+2std，對分數分布偏斜的序列可能不穩。

## 2. CPU 預檢設計（預登記）

腳本：[g2_p1_cpu_precheck.py](g2_p1_cpu_precheck.py)，與本檔一起封存。只讀 kuo 上既有的 Phase R w240 分數（A）與 G1 full-memory w28 分數（B），不做任何 forward。

### 2.1 資料

Yahoo A3（100 條）、NAB Art（6 條）、NAB AdEx（5 條）。全部是**探索集**，已被 G1／D0 使用過。

### 2.2 比較臂（K=10；合併規則固定為 D0／P0 的 moment matching：在所有被細看點的聯集上，把 s_B 對齊 s_A 的平均數與標準差）

| 臂 | 定義 | 角色 |
|---|---|---|
| A | 只用 coarse | never-refine |
| B | fixed w28 full-memory | 參考（成本約 9.5×） |
| ALWAYS | top-K、取代合併 | cascade baseline |
| **GATE** | 只在通過 G-W 的窗中取 top-K（refill）、取代合併 | **唯一提案** |
| GATE_DROP | ALWAYS 的 top-K 中移除被 gate 掉的窗，不 refill | 次要 |
| MAXFUSE | top-K、只加不減：h = max(s_A, matched s_B) | 融合規則競爭者 |
| RANDK | 隨機 K 個不重疊窗、取代合併，20 seeds | random-K 競爭者 |

fixed w240／w28 的成本與 ACF 選擇器沿用 D0 結果（`results_d0/g2d0_selectors.csv`），不重算。

### 2.3 指標（全部報告）

- M1：raw point AUPRC。
- M2：EWMA 後的 AUPRC（upstream `compute_detection_intervals`，span = 1%T）。
- 固定 α ∈ {0.1, 0.01, 0.001} 的 Orion unweighted TP／FP／FN／F1。
- event-hit（事件至少有一點被偵測區間覆蓋）與 interval coverage（事件點中被偵測區間覆蓋的比例），分開報告。
- 每條序列實際被細看的窗數。
- 機制診斷：對 ALWAYS 的每個與事件重疊的候選窗，依「完全在事件內部（inside）」或「跨邊界（boundary）」分類，計算其事件點上的 mean(matched s_B − s_A)，並記錄它是否被 G-W gate 掉。標籤只用於離線評估。

### 2.4 判定（預登記，以 macro M1／M2 為準）

- **A3 保留**：GATE 的 ΔM1(對 A) ≥ 0.8 × ALWAYS 的 ΔM1。
- **NAB 安全**：Art 與 AdEx **各自**滿足 ΔM1 ≥ −0.02 且 ΔM2 ≥ −0.02（邊際沿用 G1N 的 MARGIN = −0.02）。
- **不被支配**：若 MAXFUSE 或 RANDK 也同時滿足上面兩條，且 A3 ΔM1 ≥ GATE，則 GATE 被支配（「換合併規則就夠了」或「不需要分數」）。
- **`P1C_GATE_PASS`** = GATE 同時滿足保留與安全，且不被支配。否則為 **`P1C_GATE_FAIL`**。
- 處置：
  - **PASS** → `PROCEED_DESIGN`：提出一個最小 GPU pilot（§4），仍需 Reviewer 審查與 owner 另行授權。
  - **FAIL** → 本方法線建議 `REFRAME`。不追加 gate 變體、不調 240 或 thr、不換指標；碩論收斂為評估與機制面的實證。
  - Orion 計數、event-hit／coverage 與機制診斷只作描述，不進判定，但若與 M1／M2 方向衝突，會在 §5 明寫。

### 2.5 已知的 selection 風險

- 三個資料集都在 D0 中被看過彙總統計，包括 per-series 峰寬與 always-refine 的 M1。G-W 的設計因此**不是盲設計**，PASS 也只是「探索集上的必要條件」，不是 confirm。
- 真正的 confirm 保留給未讀的 Yahoo A4（點異常）與未讀 NAB 子集（AWS／Traf／Tweets；長事件），使用權須由 owner 另行核對。confirm 時 G-W 的 240 與 thr 定義必須凍結不變，判定只算一次。

## 3. 成本帳（數學；每條序列）

記號：nA = coarse 窗數，nB = w28 窗數，m = memory 窗數，K = 候選數。

- 「no-cache」= upstream 的 2-pass 實作：每個窗先為 memory 編碼一次，再為評分編碼一次。
- 「cache」= 同一份 embedding 同時供 memory 與評分使用（P0 已證明技術上可行）。

| 方法 | no-cache 編碼 | cache 編碼 |
|---|---|---|
| fixed w240 | 2nA | nA |
| fixed w28 | 2nB | nB |
| full-memory F hybrid | 2nA + nB | nA + nB |
| sparse cascade（UX，候選與 memory 不重疊） | 2nA + m + K | nA + m + K |
| GATE（同 K，refill） | 同 sparse cascade | 同 sparse cascade |

相對 fixed w240 的倍數（典型長度：A3 nA=25、nB=237；Art nA=64、nB=573；AdEx 平均 nA=23.2、nB=224.2）：

| 方法 | A3 no-cache | A3 cache | Art cache | AdEx cache |
|---|---|---|---|---|
| fixed w28 | 9.48 | 9.48 | 8.95 | 9.66 |
| F hybrid | 5.74 | 10.48 | 9.95 | 10.66 |
| cascade m=12、K=10 | 1.44 | **1.88** | 1.34 | 1.95 |
| cascade m=25、K=10 | 1.70 | **2.40** | 1.55 | 2.51 |

- 以 cache 對 cache 的公平比較，只有 m=12 能留在 ≤2× 之內，而且在 A3／AdEx 上接近上限。m=25 不符合預算。
- **單次編碼 FLOPs（解析估算）**：ViT-B-16-plus-240 有 226 個 token、寬 896、12 層、MLP 3584，約 27.4 GMAC，即約 **54.8 GFLOP／次編碼**；patch 比對另計。
  - patch 比對成本與 m 成正比：每個候選、每個尺度約 225 × (225·m) × D 次乘加。
  - full memory（m = nB）時，比對成本可能與編碼同一量級，因此 sparse memory 的節省不只來自編碼。這一點尚未實測。
- **實測 wall time（既有紀錄，GB10，含模型載入）**：
  - Phase R：6,000 次編碼約 800 s。
  - G2-P0：1,185 次編碼加 8 臂評分，共 214.8 s。
  - 沒有逐項拆解，也沒有 memory／FLOPs 實測。本階段不跑 VLM，所以只能列為下一個 GPU pilot 必須量測的項目。

## 4. 若 PASS：最小 GPU pilot 提議（不授權，僅供審查）

- **目的**：在 sparse memory（U12 與 UX12）下複驗 G-W，重點是 NAB 長事件。
- **資料**：NAB Art／AdEx 11 條，加上 A3 其餘 15 條 pilot 序列；全部仍是探索集。
- **編碼估算**：每條 K + m × draws = 10 + 12×5 = 70，26 條約 1,820 次編碼；上限 2,000，約 6 分鐘。
- **必須量測**：逐項 wall time（編碼、比對）與 GPU 記憶體峰值。
- **之後**：才設計 A4 加未讀 NAB 的 confirm（另行授權）。

## 5. 結果

（待 §1–§4 封存推送後執行 CPU 預檢，結果以追加方式寫在此處。）
