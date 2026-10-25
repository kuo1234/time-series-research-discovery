# G2-P1 決策文件：何時值得局部細看、何時不該細看

**狀態：v1。結果已追加於 §5：`P1C_GATE_FAIL` → 建議 `REFRAME`。v0 預登記（§0–§4）封存於 ce02cc3，在 CPU 預檢跑真實資料之前推送。** 依據 Reviewer 6392013821：G2-P0 已驗收為 `P0_APPROX_VIABLE`，G2-P1 只做設計與 CPU 探索，不做 GPU。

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

**判定：`P1C_GATE_FAIL` → 依 §2.4 建議本方法線 `REFRAME`。**

- 預登記在 ce02cc3 封存推送之後才執行（腳本 SHA-256 `f1030c84…0592`，執行前已 `sha256sum -c`）。
- 執行環境：kuo，CPU-only，無 forward，rc=0。
- 輸出（僅衍生量）：[results_p1/](results_p1/)，包括 `g2p1_summary.json`、`g2p1_series_arm.csv`、`g2p1_gate_stats.csv`、`g2p1_mechanism.csv`。

### 5.1 主結果（macro；B 為 full-memory w28 參考；RANDK 為 20 seeds 平均）

| 資料集 | 臂 | M1 | ΔM1 | M2 | ΔM2 | Orion α=0.1 TP／FP／FN | F1 | event-hit | coverage |
|---|---|---|---|---|---|---|---|---|---|
| A3 | A | 0.0665 | – | 0.0819 | – | 463／106／476 | 0.614 | 0.493 | 0.495 |
| A3 | ALWAYS = GATE | 0.2230 | +0.1565 | 0.1178 | +0.0359 | 549／360／390 | 0.594 | 0.585 | 0.586 |
| A3 | MAXFUSE | 0.1924 | +0.1259 | 0.1337 | +0.0518 | 523／190／416 | 0.633 | 0.557 | 0.557 |
| A3 | RANDK | 0.0962 | +0.0297 | 0.0884 | +0.0065 | 495.7／163.2／443.4 | 0.620 | 0.528 | 0.530 |
| Art | A | 0.2619 | – | 0.2907 | – | 5／56／1 | 0.149 | 0.833 | 0.229 |
| Art | ALWAYS = GATE | 0.2394 | −0.0225 | 0.2743 | −0.0164 | 4／58／2 | 0.118 | 0.667 | 0.218 |
| Art | MAXFUSE | 0.2636 | +0.0017 | 0.2860 | −0.0047 | 4／55／2 | 0.123 | 0.667 | 0.224 |
| Art | RANDK | 0.2492 | −0.0127 | 0.2860 | −0.0047 | 4.95／59.55／1.05 | 0.140 | 0.825 | 0.226 |
| AdEx | A | 0.3751 | – | 0.3691 | – | 8／21／3 | 0.400 | 0.727 | 0.396 |
| AdEx | ALWAYS = GATE | 0.3139 | −0.0612 | 0.3299 | −0.0392 | 8／22／3 | 0.390 | 0.727 | 0.347 |
| AdEx | MAXFUSE | 0.3513 | −0.0238 | 0.3704 | +0.0013 | 8／25／3 | 0.364 | 0.727 | 0.400 |
| AdEx | RANDK | 0.3432 | −0.0319 | 0.3570 | −0.0121 | 8.25／23.65／2.75 | 0.385 | 0.750 | 0.375 |

GATE_DROP 與 ALWAYS 完全相同。預登記判準的結果：

- GATE：A3 保留成立，NAB 安全不成立（Art ΔM1 −0.0225、AdEx ΔM1 −0.0612 與 ΔM2 −0.0392，皆低於 −0.02）。
- 沒有任何臂同時通過兩條判準，所以不存在「被支配」的情況。

### 5.2 為什麼失敗：gate 從未觸發（設計錯誤，照實記錄）

- 所有資料集都是 100% 的窗通過 G-W，ALWAYS 的候選沒有任何一個被 gate 掉。
- 每條序列 coarse 高分段（s_A > mean+2std）的最長長度：

  | 資料集 | 最小 | 中位數 | 最大 |
  |---|---|---|---|
  | A3 | 10 | 36.5 | 97 |
  | Art | 0 | 26 | 169 |
  | AdEx | 30 | 30 | 37 |

  沒有任何一段接近 240。
- 換句話說，**w240 的 coarse 分數並不會把長事件表現成一段長的高分區**：高於 mean+2std 的只有零星的尖峰。G-W 的操作化因此是空的，這個預檢**沒有真正測到 H-CS 所提的 gate**。
- 這是我封存前沒有先查 D0 峰寬數值大小造成的設計錯誤。依 §2.4，不事後改 240 或 thr，也不追加 gate 變體。

### 5.3 機制診斷（描述性；標籤只用於離線評估）

- 與事件重疊的 ALWAYS 候選中，完全落在事件內部的窗只有 Art 18 個、AdEx 7 個。它們事件點上的 mean(matched s_B − s_A)：Art −0.002（61% 為負）、AdEx −0.004（71% 為負）。方向符合 H-CS 的預測 1，但這裡沒有報告分數尺度，無法判斷量級是否有意義。
- **RANDK 在 NAB 也造成傷害**（Art ΔM1 −0.013、AdEx −0.032）。隨機窗大多不在事件內，所以「在事件內抹掉 coarse 證據」不可能是 NAB 傷害的唯一來源。以取代方式把細分數換進任何區域，本身就可能擾動排序。這削弱了 H-CS 作為主要機制的地位。
- 逐序列看，傷害集中在少數序列：ALWAYS 在 AdEx exchange-3_cpm 為 −0.172、exchange-2_cpm 為 −0.076；在 Art jumpsup 為 −0.067、increase_spike_density 為 −0.060。n=11，不足以做進一步歸因。

### 5.4 事後觀察（未預登記，不能用來改判定）

- **MAXFUSE（只加不減）最接近通過**：
  - A3 保留 0.804 倍（門檻 0.8）。
  - Art 的 ΔM1／ΔM2 為 +0.002／−0.005。
  - AdEx ΔM2 +0.001，但 ΔM1 −0.0238，比邊際多了 0.004。
  - A3 Orion α=0.1 的 FP 從 ALWAYS 的 360 降到 190，F1 0.633 高於 A 的 0.614。
- 這是**事後**發現，又剛好落在邊界附近，**不得**據此宣稱可行。
- 我的判斷：即使日後重新預登記，「多尺度取 max 融合」是標準做法（must-beat 清單中的 uniform all-scale fusion 一類），新穎性很弱。我**不建議**把它當主線，只列為 Reviewer／owner 可以否決的選項。

### 5.5 結論與建議：`REFRAME`

1. **方法線**（預算內局部細看加上 no-refine gate）停在設計階段。**不提出 GPU pilot**，§4 作廢。
   - 「何時不該細看」在這批資料上沒有找到不看標籤、又能在資料集內部運作的訊號：coarse 寬度 gate 不會觸發，per-series 峰寬在 A3 的方向也相反（D0）。
   - 剩下的只有「coarse top-K 加隨機 sparse memory」，這屬於工程移植與成本改善。依 Reviewer 的提醒，應坦承新穎性不足。
2. **碩論建議收斂為評估與機制面的實證**（各點都有已驗收的紀錄）：
   - Phase R 的精確重現（9/9 格，差距 ≤ 0.0005）。
   - E1／E1b：計數膨脹與論文表格的整數一致性。
   - G1：w28 在 A3 PASS（ΔM1 +0.245），但在 NAB FAIL（Art −0.098、AdEx −0.163）。最佳尺度取決於事件尺度，而 repo 計數的 F1 會掩蓋傷害。
   - D0：ACF 選到的是週期，不是事件尺度。
   - P0：在 5 條 A3 上，m=12 的 sparse reference 與 full reference 的局部 hybrid 效果接近；受評窗的自我包含影響可忽略。
   - P1：ViT4TS 的 w240 coarse 分數不會把長事件表現成長的高分區；取代式局部細看即使用隨機窗也會傷害長事件資料集。
3. A4 與未讀 NAB 子集**繼續保留不讀**。若 Reviewer 判定仍要追方法線，必須重新提出可區分的機制並重新預登記，不能沿用本次的事後觀察。


## 勘誤（2026-10-25，依 Reviewer 6392613184）

- §3 成本表中「full-memory F hybrid」的 no-cache 編碼數應為 **2nA + nB + K**：memory 需編碼 nB 次，K 個候選另需評分編碼。A3 上為 297，倍數 **5.94×**，原表誤列為 287／5.74×。cache 欄（nA + nB = 262，10.48×）不變。
- 本勘誤不影響 P1 的判定。完整的成本與範圍更正見 [O1_REAUDIT_FINDINGS.md](../O1_REAUDIT_FINDINGS.md) §D。
