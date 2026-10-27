# O1 反向稽核結果（CPU-only，無模型 forward）

依據 Reviewer 6392613184 的 `O1_REAUDIT_CPU_ONLY`。本稽核沒有做任何模型 forward、VLM、下載，也沒有碰 A4 或新的 NAB 子集。

- **腳本**：[g2/o1_reaudit_cpu.py](g2/o1_reaudit_cpu.py)，在執行前提交於 cc8324b。
- **amendment 1**（9397b80）：第一次執行只在最後寫 JSON 時失敗（tuple 鍵），修正後另存 C(ii)、C(iii) 兩張表，分析內容不變。SHA-256 `90063f01…bc2e`，執行前已核對。
- **輸出**：[g2/results_reaudit/](g2/results_reaudit/)，只含衍生量。
- **讀取的資料**：原論文 arXiv 2506.06836v2（AAAI 2026 版）正文與附錄；上游 0be0fc5（Phase R 使用）與 HEAD 8ab8c16 的程式碼；kuo 上的 Phase R w240 分數、G1 w28 分數、P0 的真實 CLIP embedding cache（5 條）、FC 執行的衍生 CSV。
- **我對 Reviewer 稽核意見的整體判斷**：A 的批評成立，而且是本題最大的研究債；但稽核顯示它主要影響**對外宣稱的範圍**，不推翻內部受控比較。B 項的疑慮已驗證為影響很小。C 項不是設定矛盾，而是兩種分數構造不同。D 項的 +K 漏算確實是錯誤。各項分級見 §E。

## A. `W28_APPENDIX_REPRO_GAP`：論文 0.906 vs 我們 0.663

### A.1 論文的原文設定

附錄（第 15 頁）的寫法是「default patch configuration (window size 224)」對比「smaller patch size (window size 28)」，A3 的 Max-F1 從 0.614 升到 0.906；Figure 8 是 A3 TS2 的分數圖。

### A.2 逐軸比對（論文宣稱 vs G1 實際執行 vs HEAD 預設）

| 軸 | 論文文字 | 0be0fc5（Phase R／G1 實際用） | HEAD 8ab8c16 預設 | 判斷 |
|---|---|---|---|---|
| 主實驗 window／canvas | 224×224，stride 56 | 240 點／240 px，stride 60 | window 240、image 224，step ratio 4 | 論文文字 ≠ 能重現 Table 1 的程式碼（**VERIFIED**：Phase R 以 240 設定逐格重現 0.614 等 9 格） |
| 主實驗編碼器 | OpenCLIP ViT-B/16、LAION-400M | ViT-B-16-plus-240、laion400m_e31 | ViT-B-16（HEAD 程式碼預設） | 同上，屬論文文件不一致 |
| 附錄 w28 的 canvas／stride／編碼器 | **未說明** | G1：28 點拉伸到 240 px、stride 7、同一個編碼器 | 未知 | **UNREPRODUCIBLE_UNSPECIFIED** |
| 「patch size」一詞 | 與 window size 混用 | window size（點數） | window_size 參數 | 文件用語不一致 |
| y 軸 | 所有影像用相同 y 範圍 | 全序列去趨勢＋min-max，ylim (0,1) | — | 一致 |
| EWMA | span 未明示 | span = max(1, ⌊0.01T⌋) | 相同 | 一致 |
| α | {0.1, 0.01, 0.001}，取最大 | 相同 | 相同 | 一致 |
| F1 公式（附錄） | TP = 與任一真實區間重疊的**偵測區間數** | repo：每個偵測區間按重疊的真實區間數累加 TP | repo（同左） | **VERIFIED 不一致**：論文寫出的公式在我們的 w240 分數上給出 0.553，不是 Table 1 的 0.614；只有 repo 計法能重現 0.614 |
| 跨序列彙總 | Table 1：pooled 計數（先前已驗證 132 格中 0 格不符） | pooled | **逐序列取最大 α 的 F1，再對序列平均**（`aggregate_results.py`） | 附錄若是用 HEAD 產生的，就與 Table 1 用了不同的尺 |

### A.3 用既有分數算出的評估器矩陣（A3 100 條；A = w240，B = w28）

| 評估方式 | A（w240） | B（w28） |
|---|---|---|
| E1 pooled repo 計數，3 個 α 取最大（Table 1 的方法） | **0.6141** | **0.6633** |
| E2 pooled，論文附錄的公式 | 0.5530 | 0.6352 |
| E3 pooled Orion unweighted | 0.6141 | 0.6633 |
| E4 HEAD 計法：逐序列取最大 α 的 F1，再平均 | 0.6390 | **0.7865** |
| E5 逐序列取最大 α 的 Orion F1，再平均 | 0.6390 | 0.7865 |
| E6a 43 點 α 網格上的 oracle 最大觀測值：pooled（**不是上界**） | 0.6660 | 0.7095 |
| E6b 43 點 α 網格上的 oracle 最大觀測值：逐序列取最大，再平均（**不是上界**） | 0.7931 | 0.8523 |

（pilot 20 條與 confirm 80 條的分項見 `o1_reaudit_summary.json`，結論相同。）

### A.4 判讀

1. **目前已測的評估組合都達不到 0.906，但根因未確定。**
   - 論文明定 α ∈ {0.10, 0.01, 0.001}（附錄評估一節），在這個集合下，我們的 w28 數值是確定的：pooled 0.663，HEAD 逐序列計法 0.787。
   - §A.6 的精確掃描進一步顯示：在 α ≤ 0.5 的整族閾值、三種計數定義、pooled 或逐序列 oracle、有無 EWMA 的所有組合下，最大值是 0.862，仍低於 0.906。
   - 這**不是**「任何評估方式都不可能達到 0.906」的定理。其他後處理（不同 EWMA span、padding、point-adjust、sliding threshold、median/MAD）與其他評估器都不在檢驗範圍內。因此「落差來自分數生成設定」只是最可能的解釋之一，列為 UNVERIFIED。
2. **評估方式最多能解釋約一半。** 若附錄 w28 是用 HEAD 的「逐序列取最大 α 再平均」計算，卻與 Table 1 以 pooled 算出的 0.614 並列比較，那在我們的分數上，這個尺的差異就能把 0.663 拉到 0.787（+0.124）。但這只是可能性：論文沒有說明附錄用哪一種彙總方式，所以列為 UNVERIFIED。
3. **論文內部至少有兩處文件不一致**：正文寫的設定（224／56／ViT-B/16）與實際能重現數字的程式碼（240／60／B-16-plus-240）不同；附錄寫出的 F1 公式也重現不了 Table 1。
4. **範圍更正**：Phase R 只重現了 **w240 基準**（9/9 格），**沒有**重現附錄的短窗結果。G1 的 w28 是在同一套 0be0fc5 設定下、對附錄文字的一種合理解讀，不能當作作者高效能短窗的替身。G1 內部的受控比較（同設定下 w28 vs w240 的 raw AUPRC）不受影響。
5. 依指示，**沒有**事後調整 α 或標籤去逼近 0.906。E6 與 §A.6 只用來界定「已測範圍內」的最大值。

### A.5 給原作者的精簡技術提問（草稿，是否寄出由 owner 決定）

> In the appendix "Choice of Patch Size" (A3 Max-F1 0.614 → 0.906 with window size 28), could you clarify: (1) the canvas size and stride used for window 28 (e.g., 28 points stretched to 224/240 px, stride 7?); (2) the backbone/checkpoint (ViT-B-16 OpenAI vs ViT-B-16-plus-240 LAION-400M); (3) whether F1-max was pooled over all A3 series per threshold (as in Table 1) or computed per series (max over α) and then averaged, as in `aggregate_results.py` at 8ab8c16; and (4) the TP definition: the appendix formula counts detections, whereas `window_wise_metrics` counts (detection, truth) overlaps. With the paper-era code (0be0fc5) we reproduce all nine Table 1 ViT4TS cells within 0.0005, but window 28 (28 points stretched to 240 px, stride 7) gives 0.663 pooled over the three stated α values, 0.787 with per-series max over those α values, and at most 0.845 even with per-series oracle thresholds over all α ≤ 0.1.

### A.6 精確閾值掃描（修正 1，依 Reviewer 6392766608）

- **方法**：腳本 [g2/o1_reaudit_exact_sweep.py](g2/o1_reaudit_exact_sweep.py)，在 ace239c 提交後執行，amendment 1 為 078651c，amendment 2 為 0d32203。
  - upstream 的全域閾值是 `s > mean(s) + z·std(s)`（s 為 EWMA 後分數，std 取 ddof=0）；任何 α 都對應到某個 z，而 z 可以是任意實數。
  - 對單一序列而言，偵測集合只會在 s 的相異值處改變。所以在每個相異值之間的中點各評估一次（加上低於最小值、等於最大值兩點），就涵蓋了任何 α 能產生的所有偵測集合。
  - pooled 的情況（所有序列共用一個 α），取各序列 z 斷點的聯集，在每個區段各評估一次。
  - 平均每條序列評估約 1,670–1,680 個閾值。
- **驗證**：在三個 α 上，100 條序列 × 2 臂的 repo TP、論文公式 TP、FP、FN，與 upstream 函式的計數完全一致（0 筆不符）；event TP 與 Orion 的計數也一致（0 筆不符）。
- **邊界修正（amendment 2，0d32203，依 6392875851）**：pooled 查表原本用 `searchsorted(side='left')`。判定規則是嚴格的 `s > τ`，當評估點恰好等於某個斷點時（例如手動加入的 z_min），應改用 `side='right'`。
  - toy 測試 s=[0,1,2]、事件在 index 1：在 z=0 時，`right` 與直接套用 `s > μ+zσ` 的結果一致，舊的 `left` 則不一致。z=Φ⁻¹(0.9)、−0.5、1.0 皆一致。
  - 真實資料：100 條 × 2 臂 × 有無 EWMA，在 z=0 與 z=Φ⁻¹(0.9) 兩點比較查表結果與直接計算，0 筆不符。
  - sd=0 時直接停止（A3 上未發生）。
  - **修正前後的極值完全一致**：108 個項目（子集 × 臂 × 後處理 × 閾值範圍 × 計數定義）的 pooled 與逐序列最大值都沒有變化，pooled 最大值出現的位置也相同。下表數值不變。
- **結果**（A3 100 條；三種計數定義中取最高者；各子族內皆為精確最大值）：

| 閾值範圍 | 後處理 | w240 pooled／逐序列 oracle | w28 pooled／逐序列 oracle |
|---|---|---|---|
| 論文明定的 3 個 α | EWMA | 0.614／0.639 | 0.663／0.787 |
| 任意 α ≤ 0.1 | EWMA | 0.615／0.653 | 0.714／0.845 |
| 任意 α ≤ 0.5 | EWMA | 0.669／0.806 | 0.714／0.862 |
| 任意 α ≤ 0.5 | 不做 EWMA | 0.638／0.784 | 0.751／0.843 |
| 不限 α | 任一 | **1.000／1.000（退化）** | **1.000／1.000（退化）** |

- **新發現：不限 α 時，unweighted contextual F1 會退化。** 當閾值低於所有分數（α 接近 1），整條序列只剩一個偵測區間，它覆蓋所有真實事件：TP = 事件數，FP = FN = 0，F1 = 1。這對**任何**分數都成立，w240 也一樣。
  - 因此，不限制閾值範圍的「F1-max」沒有意義；論文把 α 固定為三個值是必要的，比較也只能在這個限制下進行。
  - 這屬於評估器本身的性質（**VERIFIED**），與 E1／E1b 的計數膨脹同類。
- **可以嚴格陳述的範圍**：在 α ≤ 0.5 的閾值族、三種計數定義、pooled 或逐序列 oracle、有無 EWMA 的組合下，我們的 w28 分數最多到 0.862，達不到 0.906。超出這個範圍則**未檢驗**。

## B. `PL_SCORE_MAPPING_PARITY`：P0 與 FC 的 PL 分數對應方式

用 P0 留下的真實 CLIP embedding cache（TS2／4／5／13／23），候選與 memory 位置完全照 FC harness 的規則，零 forward。

- **FC 執行可以重現**：從 P0 cache 重算 FC harness 的 PL（sparse12、cols 對應），5 條序列的 M1 與 FC 執行結果的最大差異為 **3.3e-7**。這同時表示 P0 cache 的編碼與 FC 執行時重新渲染、重新編碼的結果一致。
- **兩種對應方式並不等價，但差異很小**：

  | memory | max\|cols − P0 local\| | Spearman | 覆蓋點數（span 內／外） |
  |---|---|---|---|
  | sparse12 | 0.0074–0.0160 | 0.975–0.993 | 280／0 |
  | full237 | 0.0066–0.0148 | 0.966–0.991 | 280／0 |

  差異來自 P0 的 local stitch 使用全域畫布比例 (L−1)/(cov−1)，與 60/7 略有差距，後段窗口最多偏移約 6 px（約 0.7 點），再加上欄位之間的雙線性內插。
- **對 M1 的影響**（5 條平均）：sparse12 為 cols 0.2931 vs P0 local 0.2800；full237 為 0.2722 vs 0.2767。差距 ≤ 0.013，遠小於 FC 與 PL 之間的 0.17。
- **結論**：FC 協定內 PL 與 FC 的配對比較成立（兩臂用同一種對應方式）。P0 與 FC 之間的跨協定數字比較，需註明對應方式不同。

## C. `POSTPROCESSING_DIAGNOSTIC`：M1／M2 不一致與 EWMA

### C(i) 5 條序列的因子拆解（memory × 分數對應方式；取代式合併）

| memory | 對應方式 | M1 | M2 |
|---|---|---|---|
| — | coarse（C） | 0.0849 | 0.0836 |
| full237 | G1 全窗縫合（每點平均 4 個重疊窗） | 0.2629 | **0.1062** |
| full237 | P0 local（只縫合候選窗） | 0.2767 | 0.0627 |
| full237 | FC cols | 0.2722 | 0.0663 |
| sparse12 | P0 local | 0.2800 | 0.0649 |
| sparse12 | FC cols | 0.2931 | 0.0679 |

**M2 的落差來自「全窗多重覆蓋聚合」與「局部 sparse 插入」兩種構造的組合差異，座標對應只占其中一小部分；memory 大小幾乎沒有影響。**

- `G1global` 是先把 237 個重疊窗完整縫合（每點平均 4 個窗），再取出 K 個區域；`P0local` 與 `FCcols` 則只用 K 個孤立窗的 patch map 縫合或抽點。兩者同時改變了 (a) 4 窗重疊聚合、(b) 空間到時間的對應、(c) 局部 sparse 插入與 moment matching 的交互作用。
- 只比較座標對應時（相同的 K、memory、候選 map），P0local 與 FCcols 的 M2 是 0.0627 vs 0.0663，差距很小。它們與 G1global（0.1062）之間的落差，不能單獨歸因於座標對應。
- 若要拆開因果，必須固定候選與對應方式，只切換重疊聚合；這不在本次範圍內，也不需要新的模型 forward。
- 實務上的結論不變：raw M1 提高，不保證 EWMA 加閾值的警示路徑也會改善，兩者必須分開評估。M1 則三種構造接近。

### C(ii) 同樣本核對（A3 的 20 條 pilot）

| 構造 | M1 | M2 |
|---|---|---|
| C（coarse） | 0.0722 | 0.0835 |
| FC 執行中的 PL（sparse、cols、只細看 K=10 窗） | 0.2268 | 0.0733 |
| ALWAYS（full memory、G1 全窗縫合後只取 K=10 窗） | 0.2076 | 0.1105 |
| B（w28 全窗，即 G1 臂） | 0.2891 | 0.1289 |

FC 執行中「PL 的 M2 低於 coarse」，與 G1「w28 的 M2 高於 w240」**不是同設定下的矛盾**。這兩者是不同的分數構造：局部細看把單窗、未經重疊平均的細分數嵌進 coarse 分數中，經 EWMA 後的效果比全窗縫合差。

### C(iii) EWMA 對 w28 銳利峰的抵銷（A3 100 條，k=0）

| 臂 | 分數 | 事件 AUC | 事件落在前 1% 的比例 |
|---|---|---|---|
| A（w240） | raw | 0.8495 | 0.1289 |
| A | EWMA | 0.8325 | 0.1267 |
| B（w28） | raw | 0.9810 | **0.5421** |
| B | EWMA | 0.9453 | **0.2354** |

**EWMA（span 16）把 w28 落在前 1% 的比例砍掉一半以上**，w240 則幾乎不受影響。這解釋了 G1 中 raw ΔM1 +0.245 與 EWMA ΔM2 +0.064 的落差：w28 的優勢大多在銳利的單點峰，而上游固定的平滑會把它抹掉。實際的警示路徑（EWMA → 閾值）因此看不到大部分的 raw 增益，α=0.1 下的 FP 還從 81 增加到 514（G1 confirm）。這是描述性結果；平滑 span 的最佳化不在本稽核範圍內，也不應事後調整。

## D. `COST_AND_SCOPE_CORRECTIONS`

### D.1 成本更正（以唯一編碼影像數計；A3 典型 nA=25、nB=237、m=12、K=10）

| 方法 | no-cache（2-pass，不重用 embedding） | 倍數 vs 2nA=50 | cache（同一份 embedding 供 memory 與評分） | 倍數 vs nA=25 |
|---|---|---|---|---|
| fixed w240 | 2nA = 50 | 1.00 | nA = 25 | 1.00 |
| fixed w28 | 2nB = 474 | 9.48 | nB = 237 | 9.48 |
| full-memory F hybrid | **2nA + nB + K = 297**（P1 表誤列為 287） | **5.94**（P1 誤列 5.74） | nA + nB = 262 | 10.48 |
| sparse cascade（m=12，K=10） | 2nA + m + K = 72 | 1.44 | nA + m + K = 47 | 1.88 |

- P1 §3 的 F hybrid no-cache 漏算了 K 張候選影像的評分編碼。這是 **VERIFIED_BUG**（文件數字錯誤），已在 G2_P1_DECISION.md 加註勘誤。
- P0 的 1,185 次與 FC 的 1,364 次是**實驗診斷用量**（多臂、多 draw），不是部署用量。
- patch 比對成本與 m 成正比，且尚未實測；P0 的「memory 約 20×」不等於系統加速 20×（已有勘誤）。

### D.2 範圍更正

1. **Transductive／offline**：ViT4TS 的 memory 取自受測序列本身的所有窗口（P0／FC 的 sparse memory 也是從同一序列抽樣）。本題所有結論都屬於離線、transductive 情境，不涵蓋串流部署。
2. **Stage 2 未測**：#20 只實測 ViT4TS Stage 1。VLM4TS 的 Stage 2（VLM 以長時域脈絡驗證）因成本被刻意排除。Stage 1 方案停止，不代表整個 VLM4TS 或視覺問答路線沒有研究空間。
3. **因果未隔離**：w28 增益中「水平解析度」「拉伸」「脈絡長度」「每窗事件密度」「memory 組成」的貢獻仍未拆開。G1-C 因幾何失效而排除；FC 只否定了單一一種 focus+context 幾何（焦點 120 px、左右各 106 點脈絡、取代式合併）。
4. **P1 的範圍**：G-W 的操作化失敗，是因為 coarse 高分段最長只有 169 點，從未達到 240。這不代表 coarse 分數在任何方法下都不帶事件長度的訊號。
5. **A3 與 NAB 的差異不能歸因於單一因素**：兩者同時在資料來源、異常占比、序列長度、週期、標籤粒度與事件長度上不同，不能斷言最佳尺度只由事件長度決定。我先前的部分說法（例如「最佳尺度取決於事件尺度」）應改為「與資料集特性相關，因果未隔離」。
6. **P0 的代表性**：n=5，增益過半來自 TS5；sparse memory 只是可作為低成本 baseline 的實用觀察，不是普遍無損壓縮。
7. **資料隔離**：G1 的 80 條 confirm 只對固定 w28 的比較有效；之後 G2 用 A3／NAB 做的任何探索都不是獨立 confirm。A4 與未讀 NAB 仍未碰。

## E. 分級總表

| # | 問題 | 分級 | 依據 |
|---|---|---|---|
| 1 | 附錄 w28 0.906 未被重現（我們 pooled 0.663） | **UNVERIFIED**（原因）／**UNREPRODUCIBLE_UNSPECIFIED**（設定） | §A.3、§A.6：論文明定的 3 個 α 下為 0.663／0.787；α ≤ 0.5 的精確掃描最大 0.862；其他後處理與評估器未檢驗；附錄 w28 設定未公開 |
| 2 | 論文正文設定（224／56／ViT-B/16）≠ 能重現數字的程式碼（240／60／B-16-plus-240） | **VERIFIED**（論文文件不一致） | Phase R 9/9 格 |
| 3 | 論文附錄的 F1 公式重現不了 Table 1 | **VERIFIED**（論文文件不一致） | §A.3 E2：0.553 vs 0.614 |
| 4 | HEAD 的彙總方式是逐序列以標籤挑 α | **VERIFIED**（程式碼事實）；它是否被用於附錄：UNVERIFIED | `aggregate_results.py` |
| 5 | 先前文件把 Phase R 寫成重現 ViT4TS，未限定只有 w240 | **DOCUMENTATION_ONLY** | 本檔 §A.4 第 4 點；banner 已更正 |
| 6 | P0 與 FC 的 PL 分數對應方式不等價 | **MISSING_CONTROL → 已補**；影響小 | §B：FC 執行可重現至 3.3e-7；M1 差 ≤ 0.013 |
| 7 | FC 中 PL 的 M2 低於 coarse，與 G1 的 M2 矛盾？ | **VERIFIED**：不是矛盾，是兩種分數構造（全窗重疊聚合 vs 局部 sparse 插入）不同；座標對應只占一小部分 | §C(i)(ii) |
| 8 | EWMA 抵銷 w28 的單點峰優勢 | **VERIFIED**（描述性） | §C(iii) |
| 9 | F hybrid no-cache 成本漏算 +K | **VERIFIED_BUG**（文件） | §D.1；P1 已加勘誤 |
| 10 | Transductive、Stage 2 未測、因果未隔離、P1／FC 的範圍 | **DOCUMENTATION_ONLY** | §D.2 |
| 11 | PR 現況寫「G2-P0 以外均未授權」，與 G2-FC 已授權矛盾 | **DOCUMENTATION_ONLY**，已修正 | PR #21／Issue #20／README 的 banner |
| 12 | 不限 α 時 unweighted contextual F1 退化為 1（單一全覆蓋偵測區間） | **VERIFIED**（評估器性質） | §A.6 |

### 至多一個最小 GPU 判別實驗（僅提議，不執行）

- **問題**：附錄的 0.906 是否來自 HEAD 8ab8c16 的設定（ViT-B-16、224 px canvas、window 28、stride 7）加上 HEAD 的逐序列 aggregator？
- **為什麼 CPU 無法判斷**：§A.6 顯示在已測的評估範圍內，我們的 0be0fc5 分數到不了 0.906；分數生成這一變因（編碼器、canvas）只能靠重新 forward 檢驗。
- **Reviewer 6392766608 已決定不授權此實驗**：它同時改變 checkpoint、canvas、模型與評分設定，而且只用 20 條已探索過的序列，結果不論高低都無法定位因果。我同意，改採向作者詢問（§A.5）。是否寄信由 owner 決定，我不代寄。
- **最小設計**：
  - 在 HEAD 8ab8c16 的未修改程式碼上，只把 window_size 設為 28，跑 A3 的 20 條 pilot 序列（不碰 A4）。
  - 同時用 E1（pooled）與 E4（HEAD aggregator）評分，並與 G1 B 在同 20 條上的 E1 0.632／E4 0.728 對照。
  - 預估約 4,700–9,500 次編碼，上限 10,000，GPU 約 20 分鐘。
- **判讀**：若 HEAD 設定在 E4 下接近 0.9，落差就主要來自設定與彙總方式（屬論文的可重現性問題）；若仍遠低於 0.9，則 0.906 在公開程式碼下無法重現，應發信詢問作者（§A.5）。
- **我的判斷**：這個實驗只對「論文可重現性」這個評估型貢獻有價值，對方法線沒有幫助。是否值得做，由 owner 決定。

## F. 我與 Reviewer 意見的差異

- **同意**：A 是最大的研究債；Stage 2、transductive、因果未隔離都應明確標注範圍；+K 漏算確實是錯誤；不應事後調 α 去逼近 0.906。
- **補充**：Reviewer 認為 0.906 的落差可能影響下游 G2 的解讀。稽核顯示，就 G1／G2 內部的受控比較而言，它不改變結論；它限制的是「我們的 w28 就是作者的 w28」這個外推。G2 的所有判定都是同設定下的配對比較，判定維持有效。
- **補充**：論文本身至少有兩處可驗證的文件不一致，HEAD 的 aggregator 也是逐序列用標籤挑閾值。這些是具體、可重現的評估型發現，與 E1／E1b 的計數膨脹屬於同一類，可能是評估型貢獻中最有力的部分。
- **保留**：Reviewer 要求先釐清這些問題，再決定是否收尾 #20。我同意不關閉 issue，但目前所有 CPU 能檢驗的部分都已檢驗完畢；剩下的只有 §E 的 GPU 判別實驗，以及向作者詢問。


## 修訂紀錄

**r1（2026-10-25，依 Reviewer 6392766608 `TWO_CLAIM_FIXES_REQUIRED`）**：
1. **修正 1：43 點 α 網格不是上界。**
   - §A.3：E6a／E6b 改名為「43 點 α 網格上的 oracle 最大觀測值（不是上界）」。
   - §A.4 第 1 點：由「換用任何評估器都到不了／已經是上界／不可能只是評估方式」改為「目前已測的組合都達不到，根因未確定」。
   - §A.4 第 5 點、§A.5 提問草稿（0.852 改為「3 個 α 下 0.663／0.787，α ≤ 0.1 精確 oracle 最多 0.845」）、§E 第 1 列、GPU 一節的「§A 已證明」都已同步修正。
   - 新增 §A.6 精確閾值掃描，含驗證與「不限 α 時 F1 退化為 1」的新發現，§E 新增第 12 列。
   - `o1_reaudit_cpu.py` docstring 中「LABEL-ORACLE upper bounds」的用語，以本節為準。
2. **修正 2：M2 歸因。** §C(i) 由「M2 主要由分數對應方式決定」改為「全窗多重覆蓋聚合與局部 sparse 插入的組合差異，座標對應只占一小部分」，§E 第 7 列同步修正。
3. **GPU**：記錄 Reviewer 不授權 HEAD w28 pilot 的決定。

**r2（2026-10-25，依 Reviewer 6392875851 `MINOR_EXACTNESS_FIX`）**：
1. 精確掃描的平手邊界改為 `side='right'`，加入有鑑別力的 toy 測試與真實資料的嚴格比較 parity，並處理 sd=0（§A.6）。極值修正前後一致。
2. `o1_reaudit_cpu.py` 的 docstring 改為「finite 43-alpha grid oracle maxima (not mathematical bounds)」。
3. PR #21、Issue #20 的現況 banner 改為不含 commit hash 的寫法。README、PR、Issue 都沒有把 α ≤ 0.5 的結果寫成任意後處理的上界。
