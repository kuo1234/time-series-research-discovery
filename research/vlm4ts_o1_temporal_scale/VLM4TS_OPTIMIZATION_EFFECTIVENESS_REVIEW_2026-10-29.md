# VLM4TS 既有優化「是否真的有效」收斂審查（2026-10-29）

- **任務來源**：PR #37 owner task（comment 6489643447）；Reviewer 更正（comment 6489532008）。
- **審查基準**：PR #37 HEAD `4c3d7d809c534e9fc30c58db9c4dc54f7884fc52`。`main` 端以 `bf848e8` 為合併基點；O1、G1、G2、H3–H5、S1、S2、GX 的結果 commit（如 `81dec70`、`af9a263`、`fc435fa`、`006824f`、`737866c`）都已確認在 `main` 上。
- **本文件的性質**：只檢驗既有結果，不提出新實驗，也不指定新主線。所有原報告、勘誤與失敗結果都不修改。
- **路徑**：以下路徑都相對於 `research/vlm4ts_o1_temporal_scale/`。

## 0. 這次做了什麼、沒做什麼

**已做（只用 CPU，唯讀）**
1. 逐份閱讀各切片的協定、結果、勘誤與審查修正文件（清單見 §7）。
2. 從**已提交**的逐序列 CSV 重算 macro 平均、逐序列正負數，以及 FIXED／ORIG 在不同後處理路徑下的差值。腳本附在附錄 A，只讀 CSV，不碰模型、原始序列或任何新標籤。
3. 從 `baseline_audit/results/paper_f1_max.csv` 讀取論文式 F1-max。這個 CSV 是既有的唯讀重算結果，涵蓋 repo、附錄、Orion 三種計數。
4. 檢查 repo 中是否有任何 Stage 2（VLM）的呼叫或結果：`research/` 底下沒有任何 `openai`、`responses.create`、`gpt-4o` 或 VLM 執行紀錄。

**未做**
- 沒有任何 GPU、ViT 或 VLM forward，沒有重跑 benchmark，也沒有讀取新資料或新標籤。
- 沒有重算 bootstrap CI。文中的 CI 一律引自原報告；我只重算了點估計與正負數。
- 沒有重算 PH-DUP 的去重結果，因為逐序列 CSV 不含檔案 SHA；數字引自 `e_enc/E_ENC_RESULT.md` 的補充 1。
- 沒有核對 kuo 上的私有檔案。

**重算與原報告的一致性**：重算的點估計全部吻合原報告，差距都在四捨五入範圍內。唯一的差異是 E-CONFIRM 的 A4 逐序列計數：CSV 的值四捨五入到 5 位小數，以此重算得 79 正、19 負、2 平；原報告寫 80 正、19 負。這不影響任何判定。

**本文的用語**
- **ORIG**：上游 0be0fc5 的 ViT4TS Stage 1。
- **FIXED**：只把 `isin(idx+1)` 改成 `isin(idx)`。
- **PONLY**：只用 Patch 分支。
- **causal**：上游的單側 EWMA，span = ⌊0.01T⌋，也就是原系統最終告警路徑使用的平滑。
- **ZP**：雙向 EWMA，屬於離線後處理。
- **LC**：延遲補償的單側 EWMA。
- **raw AP**：未平滑分數的點級 AP。
- **「完整 Stage 1」**：raw 分數 → causal EWMA → μ+zσ 門檻 → 區間。這個區間就是 Stage 2 的輸入。

---

## 1. 一頁總表

| 類別 | 項目 | 依據（最關鍵的一個數字） |
|---|---|---|
| **值得保留在正確的 Stage 1 基準中** | 論文時期設定的精確重現（0be0fc5 + B1/B2/B6 中性修補） | 11 組中 10 組的 F1-max 差距 ≤ 0.0005；A4 為 0.442 vs 論文 0.565，不符 |
| | `idx` 修正，只作為**分數層**的修復 | A4 raw AP +0.021 [0.011, 0.031]（預登記）；NAB 為 −0.0009 |
| | 評估標準 | Orion 每事件計數、exact pooled oracle、「CI 含 0 ≠ 等價」、SHA 去重 |
| | 快取中位數 | 純工程修正，輸出逐位元相同；EQUIV max\|Δ\| = 0.0 |
| **只是診斷工具或候選，不是方法** | G1 的 w28（點異常資料上的尺度條件） | A3 raw +0.245，但 NAB 為 −0.098／−0.163，成本 9.48× |
| | PONLY（分支角色的消融） | A4 raw AP 比 FIXED 高 +0.020；NABU 比 FIXED 低 −0.054 |
| | ZP／LC（平滑交互作用的探針） | A4：FIXED+ZP 0.0735，ORIG+causal 0.0535 |
| | E-ENC 的編碼器替換對照組 | Z 上 FIXED − PIX +0.140 [0.042, 0.282] |
| | SYN-1 的合成產生器、GX 的 matched／mismatched 檢查、S2 的精確 oracle、H4 的平均觀察 | 都沒有品質判定，或只是 label-aware 的上界 |
| **已被負證據排除的具體策略** | 全面固定改用 w28 | G1N_GUARDRAIL_FAIL |
| | G2：FC focus+context 與 P1 寬度 gate | FC_PILOT_STOP、P1C_GATE_FAIL |
| | S1 的 C1–C3 | S1_NO_NOVEL_METHOD |
| | S2 的五個 label-blind median 規則 | S2_NOT_IDENTIFIABLE_STOP |
| | H3 的 m12 經驗尾校準設計 | H3_DESIGN_STOP |
| | H4 的 MEAN 合併法 | METHOD_SCREEN_FAIL |
| | H5 的 runner 設定 | H5_NO_INCREMENT |
| | 週期性 gating 假說 | H-PER CONTRADICTED |
| | 已測的 rank-max 融合 | X 上 V 0.362 < FIXED 0.459 |

**以上每一項，Stage 2 端到端都是 `NOT_ASSESSED_END_TO_END`。**

---

## 2. 效益證據矩陣

**證據等級的用法**
- **confirmed**：預登記，而且在未讀的資料上只用一次。
- **exploratory**：在已讀資料上，或屬於事後分析。
- **prelabel**：在讀取標籤之前就停止。
- **label-free**：只量測分數本身，沒有 GT。
- **untested**：沒有測過。

| 切片／變更 | 相同的 baseline | 資料與樣本 | 改善指標與效應量 | 是否控制成本 | 反例或失敗結果 | 證據等級 | Stage 1 最終品質 | Stage 2 最終品質 | 方法創新性 | 研究定位 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Phase R／原論文重現** | 論文 Table 1（ViT4TS） | A3 100 條、Art 6、AdEx 5（Phase R）；AWS、Traffic、Tweets（稽核）；A1、A2、MSL、SMAP（E-EXPAND）；A4 | 11 組中 10 組差距 ≤ 0.0005；A4 為 0.442 vs 0.565 | 不適用 | A4 不符：論文寫的 change-point 標準化，在 0be0fc5 與 HEAD 都沒有實作（未驗證是否為原因）；論文正文的設定（224／56、ViT-B/16）重現不出 Table 1 | confirmed（重現） | 這是基準本身 | NOT_ASSESSED（Stage 2 無法逐位元重現：GPT-4o、無 seed） | 無（屬重現） | RETAIN_AS_CORRECTED_BASELINE＋NOT_ASSESSED_END_TO_END |
| **G1：w240 → w28** | 同一 0be0fc5，只改窗長 | A3 確認集 80 條（預登記）；NAB Art 6、AdEx 5（guardrail） | A3 raw ΔM1 **+0.2451** [0.2229, 0.2656]，77/80 為正；M2（causal EWMA）+0.0641 [0.048, 0.083]；α=0.1 時 F1 0.623→0.672 | **否**：編碼次數 9.48×；α=0.1 時 FP 81→514 | NAB：Art ΔM1 −0.0984（0/6）、AdEx −0.1633（1/5）。Art 的 repo F1 看似 +0.12，但 Orion 計數不變。G2 的尺度選擇全部失敗（D0 REFRAME、P1 gate 不觸發、FC STOP）。在同一批 A3 pilot20 上，w28 FIXED raw AP 0.472，低於 \|diff\| 0.484 與 Chronos-Bolt 0.548 | A3：confirmed；NAB 與 FIXED 之後的部分：exploratory | A3：causal 路徑仍有 +0.064，pooled F1 上升但 FP 增加約 6 倍；NAB 變差 | NOT_ASSESSED | 低：論文附錄本來就有 w28 | RETAIN_AS_EVIDENCE（點異常資料上的局部尺度效應）＋NOT_ACCEPTED_AS_METHOD（固定 w28 不具一般性）＋NOT_ASSESSED_END_TO_END |
| **H3** | — | A3 5 條的 cache 盤點 | 沒有品質指標 | 不適用 | 缺少可識別的 selection-matched null；1% 尾部所需的獨立單位不足 | prelabel／design | NOT_ASSESSED | NOT_ASSESSED | NOVELTY_PENDING | NOT_ACCEPTED_AS_METHOD（只針對這個設計） |
| **H4**（MEAN vs OWNER 合併） | 同一 P5 support、同一 M12 memory 的 OWNER 合併 | A3 TS2/4/5/13/23（已反覆探索） | fine-U raw AP **+0.055355**（4/5 為正）；完整長度 raw AP +0.018 | 有：兩者都是 47 張影像（1.88×） | EWMA AP −0.0238；pooled F1 0.366 vs 0.429；FP 10 vs 7，超過上限 9。P5 配置丟掉 S10 能觀察到的 10/28 個事件 | exploratory，n=5 | 完整後處理後變差 | NOT_ASSESSED | 低（H4_LOW_NOVELTY） | NOT_ACCEPTED_AS_METHOD；平均有助 fine-U 排序只作為 RETAIN_AS_EVIDENCE（弱） |
| **H5** | 封存的 runner 內各 arm | A3 同樣 5 條 | 沒有品質指標：1 次驗證動作、0 個 pair-VERIFIED 元件 | 有：80 次付費 scorer 呼叫／序列，0 次新編碼 | 判定為 `H5_NO_INCREMENT`（全域增量條件不成立） | prelabel | **NOT_ASSESSED**：AP、F1、FP 都沒有計算；不能解讀成品質下降 | NOT_ASSESSED | 未定 | NOT_ACCEPTED_AS_METHOD（這個 runner 設定沒有通過它自己的契約）；這不是品質判定 |
| **S1**（合併與後處理） | REP+E16，也就是現行做法 | A3 pilot20、NAB 11 條，都用 CF 分數（w28 full memory）；真實 sparse 只有 A3 5 條 | C1–C3 全部 FAIL。最強的 naive 做法 REP+E7 在 A3、α=0.01 時 F1 0.566 vs 0.523 | 只有 SP 部分是同預算 | REP+E7 讓 NAB F1 從 0.545 降到 0.370，FP 從 7 升到 27；α=0.1 時 0.505 < 0.608 | exploratory | 在 A3 與 NAB 之間互相取捨，沒有共同改善 | NOT_ASSESSED | 無（REP+E7 只是調參） | NOT_ACCEPTED_AS_METHOD |
| **S2**（選擇性細看） | 全細看與不細看，再加上隨機子集 | 同 S1 | 五個規則在 A3 與 NAB 都沒有勝過隨機 ≥ 0.02。exact pooled oracle：A3 +0.095、NAB +0.080（全部來自 AdEx，+1 TP、−2 FP）、Art 0 | 不適用 | oracle 使用標籤，不可部署 | exploratory（oracle 屬 label-aware） | 沒有可部署的改善 | NOT_ASSESSED | 無 | NOT_ACCEPTED_AS_METHOD（只針對這五個規則）；oracle 只是 RETAIN_AS_EVIDENCE，代表這個動作空間內的上界 |
| **GX**（幾何與參照記憶） | canonical FULL／FULL | 3 條序列 × 4 個 query | 只有分數的 MAD 與 rank。例如 PAD／FULL 0.141 vs PAD／PAD 0.007 | 不適用 | 上游從不出現 mismatched 的情況，所以這只是操控檢查；PAD／PAD 的 Spearman 為 0.8／0.0／0.8，排序並不穩定 | label-free | NOT_ASSESSED；在 FIXED 下也是 NOT_ASSESSED | NOT_ASSESSED | 無 | 只是診斷工具；「參照一致性」為 RETAIN_AS_UNTESTED_HYPOTHESIS |
| **E-ALIGN／E-CONFIRM**（`idx` 修正） | ORIG，同一次 encoder pass、同一 memory | A3 100 條與 w28 pilot20（exploratory）；**A4 100 條＋NABU 33 條（預登記，一次性）**；X、P（描述） | **raw AP**：A4 +0.0210 [0.0110, 0.0313]；NABU −0.0009；A3 +0.050；X 上 AP +0.044 [0.004, 0.124]、VUS-PR +0.017 [−0.002, 0.061]。**causal 路徑（上游最終）**：A4 0.0535→0.0335（−0.0199，只有 22/100 為正）；A3 0.0819→0.0500（95/100 下降）；NABU 0.411→0.406。**論文式 F1-max（repo 計數）**：A3 0.614→0.593、A4 0.442→0.450、7 組平均 0.547→0.547 | 有：成本相同 | 在原始最終路徑上 AP 反而下降。FIXED+ZP 的 A4 為 0.0735（相對 ORIG+causal +0.020），但它是**兩個變更合在一起**，而且 ZP 是離線、非因果的；ORIG+ZP 的 A4 只有 0.0362 | raw：confirmed（只限 A4）；causal 與 ZP：A4 為描述，其餘為 exploratory | **分數層變好；完整 Stage 1 的告警路徑沒有變好**。A4 Orion F1（α=0.01，causal）0.288→0.291 | NOT_ASSESSED | 無：這是 bug 修復 | RETAIN_AS_CORRECTED_BASELINE（分數層）＋ZP 為 RETAIN_AS_EVIDENCE（交互作用）＋NOT_ASSESSED_END_TO_END |
| **PONLY**（去除 L/M） | ORIG 與 FIXED | 同上，再加上 X、P | A4 raw AP 0.0685→0.0885（比 FIXED 高 +0.020）；A3 w28 pilot20 0.559；X 的 POINT 分層 0.359 vs 0.343、SHORT 0.370 vs 0.360（描述） | 編碼次數相同；省掉 L/M 聚合，但沒有量測時間 | NABU AP 0.370→0.316、VUS-PR 0.393→0.343；X LONG 0.335 vs 0.442；X 全體 VUS-PR 0.394 < 0.459；在 A4 上仍遠低於 Chronos-Bolt（0.341 vs 0.739） | exploratory（PONLY 在 E-CONFIRM 只是描述 arm） | 點異常上局部變好，長事件上變差 | NOT_ASSESSED | 無（消融） | RETAIN_AS_EVIDENCE（分支角色）；可以保留為消融 arm，但**不建議**當作某類資料的低成本 baseline（理由見 §3） |
| **E-EXPAND／baseline 稽核** | 10 個非視覺基線，同 split、同指標 | P 247 條、X 188 條（12 族） | X：FIXED 0.459 vs SubPCA 0.334（描述）；Q1_NONE；PH1 +0.139 [−0.093, 0.370]；7 組論文式 F1：Chronos 0.596 vs ORIG 0.547 | 有記錄成本；PH1 有控制時間範圍 | FIXED 只在 4/12 族最好；高於所有 10 個基線的序列只有 35.6%；點異常資料由 TSFM 主導 | Q1：confirmed（陰性）；其餘為描述 | 沒有確認勝過強基線 | NOT_ASSESSED（論文的 VLM4TS 數字不能與本專案的 Stage 1 混為同一個實驗） | 無（屬評估） | RETAIN_AS_EVIDENCE（`SIMPLE_BASELINE_COVERAGE_GAP` 與重現結果）；不推定作者的動機 |
| **E-ENC／PH-DUP** | 同一條管線，只替換編碼器（PIX、RVIT、RAWV），另加 SubPCA | Z 84 條（去重後 70 條） | C1 FIXED − PIX **+0.140** [0.042, 0.282]（預登記）；去重後 +0.180 [0.066, 0.290]（事後） | 不適用 | C2 +0.012 [−0.104, 0.190]、C3 −0.028 [−0.149, 0.121]；Z 上 SubPCA 0.692 > FIXED 0.664 | C1：confirmed；去重為 exploratory | 沒有改變 Stage 1 | NOT_ASSESSED | 無：這是原方法既有元件的價值 | RETAIN_AS_EVIDENCE（預訓練特徵有用）；**不代表我們做出了更好的偵測器** |
| **EA-1／SYN-1** | SubPCA、PIX（合成資料） | EA-1：258 條真實序列（探索）；SYN-1：640 條加 40 條 CLEAN（預登記） | H-PER：−0.144 [−0.183, −0.108]，CONTRADICTED；H-PST：+0.162 [0.111, 0.211]，PARTIAL | 不適用 | memory b 被正規化混淆；CLEAN 的尾部率是用同一條序列自我校準的，不是 FPR | SYN-1：confirmed，只限此合成家族；EA-1：exploratory | 沒有改變 Stage 1 | NOT_ASSESSED | 無：這是假說否證與機制描述 | RETAIN_AS_EVIDENCE（形態與背景依賴）；週期性 gate 為 NOT_ACCEPTED |

---

## 3. 逐項四角度結論

以下四個角度依序是：
- **(1) 相對 ORIG**：相同資料、相同協定下有沒有改善。
- **(2) 相對強而公平的簡單基線**：同 split、同指標下有沒有領先。
- **(3) 方法貢獻**：屬於哪一類貢獻。
- **(4) Stage 2**：完整 VLM4TS 端到端的結果。

**Phase R／重現**
1. 這就是 ORIG 本身，相當於量尺校正。
2. 論文沒有比較 |diff|、MP、Sub-PCA、POLY、IForest、Chronos。在論文自己的 F1 規則下，事後挑出的最佳簡單基線在全部 7 組都超過論文報告的最佳已發表基線，並在 5 組超過 ViT4TS。事後挑最大值偏向基線；Chronos 單一方法的 7 組平均是 0.596，ORIG 是 0.547。
3. 貢獻屬於重現與評估，不是方法。
4. 本專案沒有執行過 Stage 2。

**G1：w28**
1. A3 有改善，而且經過預登記確認。NAB 變差。成本沒有控制（9.48×）。
2. 在同一批 A3 pilot20 上，w28 FIXED 的 raw AP（0.472）仍低於 Chronos-Bolt（0.548），也略低於 |diff|（0.484）。這些都是已讀資料，只作描述。
3. 新增量很低，論文附錄本來就有 w28；G2 的 label-free 尺度選擇也沒有成功。
4. NOT_ASSESSED。論文附錄的 w28 只報告 Stage 1。

**H3／H4／H5**
1. H3 與 H5 沒有品質數字。H4 只有 fine-U 排序上的局部增益，經過完整後處理之後變差。
2. 三者都沒有做基線比較。
3. 三者都沒有通過自己的方法契約。
4. NOT_ASSESSED。此外，三者都是在 ORIG（含 D1 偏移）上進行，**在 FIXED 下都沒有評估**。

**S1／S2**
1. 沒有找到在 A3 與 NAB 上同時改善的合併、後處理或選擇規則。
2. 唯一的「改善」是 naive 的 span 7（REP+E7），而且只在 A3、α=0.01 下成立。
3. 沒有新方法。S2 的 +0.080 是使用標籤的上界，不可部署。
4. NOT_ASSESSED。

**GX**
1. 只量測分數的敏感度，沒有任何 GT 指標。
2. 沒有做基線比較。
3. 只是一致性控制，不是方法。
4. NOT_ASSESSED。

**E-ALIGN／E-CONFIRM（`idx` 修正）**
1. 分數層（raw AP）在 A4 上依規則確認為正，但幅度小：+0.021，CI 下界 0.011 低於 0.02 門檻。NAB 中性。**在原系統的 causal-EWMA 告警路徑上，同一個修正在 A4 讓 AP 下降 0.020（只有 22/100 為正），A3 也下降。論文式 F1-max 在 A3 從 0.614 降到 0.593，A4 從 0.442 升到 0.450。** 只有改用 ZP（第二個、離線的變更）之後，平滑路徑才變好，而且這部分在 A4 上只是描述。
2. 在 A4 上，FIXED 的 VUS-PR 是 0.268，Chronos-Bolt 是 0.739、|diff| 是 0.689。在 NABU 上，POLY 0.418 vs FIXED 0.393，CI 含 0，優劣未定。
3. 屬於 bug 修復，不是新方法。
4. NOT_ASSESSED。Stage 2 吃的是門檻後的區間（§4），所以分數層的增益要先轉成區間的變化，才可能影響 Stage 2。

**PONLY**
1. 點異常資料上局部變好：A4 比 FIXED +0.020、比 ORIG +0.041。長事件資料上變差：NABU −0.054，X LONG −0.107。
2. 在點異常資料上仍遠落後 TSFM 與 |diff|：A4 VUS-PR 0.341 vs 0.739／0.689。也就是說，PONLY 局部成立的那類資料，剛好就是簡單基線最強的地方。
3. 屬於消融，不是方法。
4. NOT_ASSESSED。

**E-EXPAND／稽核**
1. 在 X 上，FIXED 相對 ORIG 的 VUS-PR 為 +0.017，CI 含 0。
2. Q1_NONE；在平滑對照（PH1）下 CI 也含 0。
3. 屬於評估研究。
4. NOT_ASSESSED。

**E-ENC／PH-DUP**
1. 不涉及相對 ORIG 的改動。
2. 相對 SubPCA 未定：C3 −0.028，CI 含 0。
3. 確認的是**原方法既有** CLIP 特徵的價值，不是我們新增的東西。
4. NOT_ASSESSED。

**EA-1／SYN-1**
1. 沒有對 ORIG 做任何改動。
2. 在合成資料上，SubPCA 在 LEVEL（0.686 vs 0.483）與 RAMP（0.450 vs 0.277）勝過 FIXED，FIXED 在 SPIKE 與 VARB 勝出；但 PIX 在 VARB 上是 0.992。
3. 這是假說否證與機制描述。
4. NOT_ASSESSED。

---

## 4. Stage 2（VLM4TS）的介面與目前狀態

來源：`vlm4ts_mechanism_audit.md` §A7 與 §2.2，依 0be0fc5／HEAD 的程式碼行號整理；論文數字取自 `baseline_audit/BASELINE_AUDIT_AND_DATA_EXPANSION.md` §2。

**輸入**
- 整條序列畫成一張圖：1200×342 px、dpi 100，x 軸附刻度（`vlm4ts.py:211-216`）。
- Stage 1 在每個 α 下的**候選區間索引**寫進 prompt。這些區間來自 causal EWMA → μ+zσ → 區間（`vlm4ts.py:297-338`）。

**輸出**：VLM 可以保留、刪除或新增區間。

**呼叫方式**
- `client.responses.create`，沒有設定 temperature、seed，也沒有重試。
- 每條訊號在每個 α 各呼叫一次，所以 F1-max 等於 3 次隨機呼叫中的最大值。
- 論文說「信心 = 1 的區間會丟棄」，程式碼裡沒有這個過濾。
- HEAD 在 Stage 1 為空集合時不呼叫 VLM。

**對 Stage 1 的依賴**：Stage 2 依賴的是**門檻後的區間**，不是 raw 分數的排序。所以只提升 raw AP、但沒有改變 causal 路徑區間的變更，原則上傳不到 Stage 2。`idx` 修正在 causal 路徑上，A4 的 Orion F1 幾乎不變（0.288→0.291），論文式 F1 在 A3 甚至下降，所以沒有理由預設它會讓 Stage 2 變好。

**理論上可修復與不可修復的錯誤**
- 以下是根據設計的推論，PROVISIONAL，沒有實驗支持。
- 可能修復：全序列尺度上看得見的誤報（刪除），以及漏報的長事件（新增）。
- 很可能無法修復：A3／A4 的單點事件在 1200 px 寬的圖上只約 0.7 px，Stage 1 對它們的定位誤差與漏報，VLM 很可能看不出來。

**論文自己的證據**：Stage 2 在 A3（0.614→0.497）與 A4（0.565→0.474）的所有 α 下都比 Stage 1 差；33 格中有 9 格 VLM4TS < ViT4TS。

**本專案的狀態**：任何 Stage 1 變更經過 Stage 2 之後的品質，都**沒有實驗**，一律記為 `NOT_ASSESSED_END_TO_END`。

---

## 5. 對 owner 指定問題的直接回答

**Q1. 我們先前是否曾誤把 raw AP 的提升，等同於原有 causal-EWMA 最終結果的提升？**

**有，部分如此。** 數據本身一直都有記錄：E-ALIGN §3 寫了 M2 下降，E-CONFIRM 也有 causal 欄。但下列三處的定調用的都是 raw 指標，而且都沒有並列 causal 路徑的退步：
- 預登記的主判定 `REPAIR_CONFIRMED` 與 G1 的 `G1_CONFIRM_PASS`，都以 raw M1 為準。
- PR #37 的標題是「L/M 索引 bug 修復（A4 依規則確認）」，現況表也只列 raw ΔM1。
- 之後的 E-EXPAND、E-ENC、SYN-1 都把 FIXED 的 raw VUS-PR 當作「ViT4TS」。

更正後的結論是：
- **`idx` 修正讓分數層變好；它沒有讓原系統 causal-EWMA 告警路徑的 AP 變好。** A4 −0.020（22/100 為正），A3 −0.032。
- 論文式 F1 在 A3 從 0.614 降到 0.593，A4 從 0.442 升到 0.450。
- 平滑路徑上的正增益，只出現在「FIXED＋ZP」這個雙變更組合：A4 0.0735 vs 0.0535，屬描述。而且 ZP 是離線後處理。
- 此後應把「FIXED」與後處理的選擇（causal、LC、ZP）**並列報告**，不能單獨稱 FIXED 為「修正後的 ViT4TS 最終結果」。

**Q2. G1 的 w28 與 Patch-only 有沒有局部成功、值得保留的價值？**

**有局部成功，應該保留為證據與消融條件，但都不是方法。**
- **w28**：在 A3 點異常上經過預登記確認（raw +0.245，causal 路徑 +0.064），而且修正 `idx` 之後，pilot20 上的差距從 0.217 擴大到 0.388（探索）。它的代價有三：成本 9.48×、FP 大增、在 NAB 長事件上變差。它可以保留為「事件尺度依賴」的實證條件。
- **PONLY**：在點異常上的局部優勢，在 A4 上有複製（比 FIXED +0.020，描述）；在長事件上一致變差。它可以保留為「L/M 分支對長事件有用、對點定位有害」的消融證據。
- 兩者在局部成立的那類資料上，都**沒有**勝過同 split 的簡單強基線（Chronos-Bolt、|diff|）。所以「保留為某類資料的低成本 baseline」這個用途，在現有資料上沒有支持：那類資料的最低成本強基線是 |diff|。

**Q3. E-ENC 的 CLIP 增量與 SYN-1 的背景與形態差異，能否支持一個已完成的「優化」？**

**不能。**
- **E-ENC** 證明的是原方法已有的 CLIP 預訓練特徵，在同一管線中比原始像素好（+0.140，預登記）。這是對**既有元件**的價值確認，不是我們做的改動，而且它在 Z 上沒有被證明勝過 SubPCA（C3 −0.028，CI 含 0）。
- **SYN-1** 否證了週期性假說，並描述了依形態而定的勝負。它沒有提出、也沒有測試任何新的偵測規則。

要算是「已完成的優化」，至少還缺五件事：
1. 一個事先定義、label-free 的具體變更；
2. 在**未讀**的真實資料上，相對 FIXED 與最強簡單基線的預登記增益；
3. 匹配的成本；
4. 獨立確認；
5. Stage 2 的端到端評估。

目前五項全部沒有完成。另外，TSB-AD-U 已經沒有乾淨的確認集。

**Q4. 我們目前有沒有完成一項在多資料、匹配成本、獨立確認、完整 VLM4TS 兩階段上都成立的改良？**

**沒有。** 唯一經過獨立確認的變更是 `idx` 修正，但它只滿足其中一部分：
- **成本**：匹配。
- **獨立確認**：只有 A4，而且只在 raw 分數層，效應 +0.021。
- **多資料**：NAB 中性；X 的 VUS-PR CI 含 0。
- **原系統最終路徑**：AP 反而下降。
- **Stage 2**：從未評估。

其餘的正面結果，不是成本不匹配（w28）、不是 label-aware 的上界（S2 oracle），就是對原方法既有元件的確認（E-ENC），或只是在已讀資料上的探索與描述。

---

## 6. 三段結論

**(一) 應保留在正確的 Stage 1 基準中的項目**

這些都屬於底線，不能當作新貢獻：
- 論文時期設定的精確重現（10/11 組）。
- `idx` 修正（分數層），但必須和後處理的選擇並列報告。
- 評估標準：Orion 每事件計數；pooled F1 的 exact oracle（Dinkelbach）；以 null 平均為中心的置換 p 值；SHA 去重；「CI 含 0 不等於等價」。
- 輸出逐位元相同的快取中位數。

**原系統的 causal-EWMA 最終路徑，必須和 FIXED 同時列出。** 因為在這條路徑上，FIXED 並沒有比 ORIG 好。

**(二) 只是診斷工具或候選的項目**

這些只能作為證據或消融 arm，不能寫成優化：
- w28，代表事件尺度依賴；
- PONLY，代表分支角色；
- ZP／LC，代表平滑交互作用，ZP 只適用於離線；
- E-ENC 的編碼器替換 arm；
- SYN-1 的合成干預產生器；
- GX 的 matched／mismatched 檢查；
- S2 的 exact oracle（label-aware 上界）；
- H4 的「平均有助 fine-U 排序」（n=5，弱）。

**(三) 已被負證據排除的具體策略**

以下排除只針對已測的具體設定，不等於整個研究領域失敗：
- 全面固定 w28；
- G2 的 FC focus+context 與 P1 寬度 gate；
- S1 的 C1–C3；
- S2 的五個 label-blind median 規則；
- H3 的 m12 逐序列經驗尾校準設計；
- H4 的 MEAN 合併法（方法篩選失敗）；
- H5 的 runner 設定（prelabel 無增量）；
- 以週期性為依據的 gating（H-PER CONTRADICTED）；
- 已測的 rank-max 融合（X 上 V 0.362 < FIXED 0.459）。

此外，SYN-1 的 memory b **不能**拿來支持或否定 normal-only memory，因為它的成因無法識別。

**依 owner 指示，本文件到此為止，不指定下一項實驗或主線。**

---

## 7. 來源索引（路徑皆相對於 `research/vlm4ts_o1_temporal_scale/`）

| 切片 | 主要文件 | 結果檔 | commit（協定／結果） |
|---|---|---|---|
| Phase R | `PHASE_R_PROTOCOL.md`、`results/phase_r/PHASE_R_RESULT.md` | `results/phase_r/phase_r_per_alpha.csv` | `e28a53e` |
| G1 | `g1/G1_CONFIRM_PROTOCOL.md`、`g1/results_confirm/G1_CONFIRM_RESULT.md`、`g1/results_nab/G1_NAB_RESULT.md` | `g1/results_confirm/g1_confirm_per_series.csv`、`g1/results_nab/g1_nab_per_series.csv` | `f1cb20a`／`81dec70`；`2d4fd8f`／`ae2024b` |
| G2 | `g2/G2_D0_FEASIBILITY.md`、`g2/G2_P0_RESULT.md`、`g2/G2_P1_DECISION.md`、`g2/G2_FC_RESULT.md` | `g2/results_*` | `ce02cc3`（P1 預登記）等 |
| H3 | `h3/H3_INVENTORY_PROTOCOL.md`、`h3/O1_H3_DESIGN_NOTE.md` | `h3/inventory.json`（`INVENTORY_PASS_NULL_UNVERIFIED`） | `9351c07` |
| H4 | `h4/H4_CPU_PROTOCOL.md`、`h4/H4_CPU_ATTEMPT2_RESULT.md` | `h4/results_cpu_pilot_attempt2/h4_aggregate.json` | `9212fc9`（封存） |
| H5 | `h5/H5_NUMERICS_RECOVERY_PROTOCOL.md`、`h5/H5_RECOVERY_CPU_RESULT.md` | `h5/results_cpu_recovery/` | `8df7f11`／`737866c` |
| S1 | `s1_score_to_alert/S1_PROTOCOL.md`、`s1_score_to_alert/S1_RESULT.md`（含勘誤） | `s1_score_to_alert/results/` | `47b269d`／`af9a263` |
| S2 | `s2_candidate_discriminability/S2_RESULT.md`、`s2_candidate_discriminability/S2_REVIEW_AMENDMENT.md` | `s2_candidate_discriminability/amendment/results/s2_amend_summary.json` | `19055d1`／`2f0f6aa`；`fc435fa` |
| GX | `gx_geometry/GX_P2_PILOT_RESULT.md`、`gx_geometry/GX_P2_MATCHED_MEMORY_SUMMARY.md` | `gx_geometry/runtime_adapter/evidence/PILOT_ATTEMPT01/result.json`、`paired_analysis.json` | `4736165`／`006824f`；`ae516ff` |
| E-ALIGN | `e_align/E_ALIGN_PROTOCOL.md`、`e_align/E_ALIGN_AMENDMENT_1.md`、`e_align/E_ALIGN_RESULT.md` | `e_align/results/e_align_per_series.csv`、`e_align/results/e_align_posthoc_zp_per_series.csv` | `b027a0d`、`78f5eaf`、`b657f13` |
| E-CONFIRM | `e_confirm/E_CONFIRM_PROTOCOL.md`、`e_confirm/E_CONFIRM_RESULT.md`（勘誤 C1–C4） | `e_confirm/results/ec_per_series.csv`、`e_confirm/results/ec_summary.json` | `3c1903d`／`4a70127` |
| baseline 稽核 | `baseline_audit/BASELINE_AUDIT_AND_DATA_EXPANSION.md` | `baseline_audit/results/paper_f1_max.csv` | `7f6bf27` |
| E-EXPAND | `e_expand/E_EXPAND_PROTOCOL.md`、Amendment 1–3、`e_expand/E_EXPAND_RESULT.md` | `e_expand/results/ex_per_series.csv`、`e_expand/results/posthoc_ph1/` | `4eaf84c`／`ec4b483`；PH1 `d522a1f` |
| E-ENC／PH-DUP | `e_enc/E_ENC_PROTOCOL.md`、`e_enc/E_ENC_RESULT.md`、`e_enc/posthoc_dup/PH_DUP_DECLARATION.md` | `e_enc/results/ee_per_series.csv`、`e_enc/posthoc_dup/ph_dup_summary.json` | `ea03edb`／`bfa1401`；`0a1264b`／`833568d` |
| EA-1／SYN-1 | `ea1_error_analysis/EA1_RESULT.md`（勘誤 E1–E3）、`syn1/SYN1_PROTOCOL.md`、`syn1/SYN1_RESULT.md` | `syn1/results/syn1_per_series.csv`、`syn1/results/syn1_summary.json` | `c14da75`／`c5e8b23`；`b4a7e56`／`4c3d7d8` |
| Stage 2 介面 | `vlm4ts_mechanism_audit.md` §A7、§2.2 | — | — |

---

## 附錄 A：唯讀重算的腳本與輸出

在 PR #37 HEAD `4c3d7d8` 的樹上執行：`python3 recompute_37.py research/vlm4ts_o1_temporal_scale`。只讀上表列出的 CSV。

<details><summary>腳本</summary>

```python
# Read-only recomputation of macro means from committed per-series CSVs (PR #37 HEAD 4c3d7d8). No model, no labels beyond committed derived metrics.
import pandas as pd, numpy as np, sys
B=sys.argv[1]
r=lambda x: round(float(x),4)
g=pd.read_csv(f'{B}/g1/results_confirm/g1_confirm_per_series.csv')
print('G1 n',len(g),'M1A',r(g.M1_A.mean()),'M1B',r(g.M1_B.mean()),'dM1',r(g.dM1.mean()),'pos',(g.dM1>0).sum(),'dM2',r(g.dM2.mean()))
a=pd.read_csv(f'{B}/e_align/results/e_align_per_series.csv')
for s,d in a.groupby('set'):
    print('EALIGN',s,len(d),{c:r(d[c].mean()) for c in ['M1_ORIG','M1_FIXED','M1_PONLY','M2_ORIG','M2_FIXED']},'FIX>ORIG',(d.M1_FIXED>d.M1_ORIG).sum())
z=pd.read_csv(f'{B}/e_align/results/e_align_posthoc_zp_per_series.csv')
for s,d in z.groupby('set'):
    print('EALIGN-ZP',s,{c:r(d[c].mean()) for c in d.columns[2:]})
e=pd.read_csv(f'{B}/e_confirm/results/ec_per_series.csv')
cols=['AP|ORIG|raw','AP|FIXED|raw','AP|PONLY|raw','AP|ORIG|causal','AP|FIXED|causal','AP|ORIG|ZP','AP|FIXED|ZP','AP|ORIG|LC','AP|FIXED|LC','AP|PONLY|causal','AP|PONLY|ZP','VUS|ORIG|raw','VUS|FIXED|raw','VUS|PONLY|raw','VUS|DIFF|raw','VUS|MP|raw','VUS|SubPCA|raw','VUS|POLY|raw','VUS|CHRONOS|raw']
cols=[c for c in cols if c in e.columns]
for gname in ['A4','NABU']:
    d=e[(e.group==gname)&(e.events>0)]
    print('ECONF',gname,len(d),{c:r(d[c].mean()) for c in cols})
    print('   dAPraw FIX-ORIG',r((d['AP|FIXED|raw']-d['AP|ORIG|raw']).mean()),'pos',((d['AP|FIXED|raw']-d['AP|ORIG|raw'])>0).sum(),'neg',((d['AP|FIXED|raw']-d['AP|ORIG|raw'])<0).sum(),
          '| PONLY-FIX',r((d['AP|PONLY|raw']-d['AP|FIXED|raw']).mean()),'| FIXcausal-ORIGcausal',r((d['AP|FIXED|causal']-d['AP|ORIG|causal']).mean()),'pos',((d['AP|FIXED|causal']-d['AP|ORIG|causal'])>0).sum())
print('ec cols',[c for c in e.columns if 'POLY' in c or 'CHRONOS' in c][:8])
x=pd.read_csv(f'{B}/e_expand/results/ex_per_series.csv')
for gname,d in x.groupby('group'):
    m={k:r(d['VUS|'+k].mean()) for k in ['ORIG','FIXED','PONLY','SubPCA','MP','POLY','CHRONOS','TIMESFM','FUSE_N','FUSE_V'] if 'VUS|'+k in d}
    print('EXP',gname,len(d),m,'dAP FIX-ORIG',r((d['AP|FIXED']-d['AP|ORIG']).mean()))
X=x[x.group=='X']; base=['DIFF','ROLLMAD','STL','MP','POLY','SubPCA','IForest','ARIMA','CHRONOS','TIMESFM']
fam=X.groupby('family')[[f'VUS|{k}' for k in ['FIXED']+base]].mean(); best=fam.idxmax(axis=1).str.replace('VUS|','',regex=False)
print('EXP X family best',best.to_dict())
print('EXP X share FIXED>all10',r((X['VUS|FIXED'].values[:,None]>X[[f'VUS|{k}' for k in base]].values).all(1).mean()))
ee=pd.read_csv(f'{B}/e_enc/results/ee_per_series.csv')
for gname,d in ee.groupby('group'):
    print('EENC',gname,len(d),{k:r(d['VUS|'+k].mean()) for k in ['FIXED','PIX','RVIT','RAWV','SubPCA']},'FIX-PIX',r((d['VUS|FIXED']-d['VUS|PIX']).mean()),'FIX-SubPCA',r((d['VUS|FIXED']-d['VUS|SubPCA']).mean()))
s=pd.read_csv(f'{B}/syn1/results/syn1_per_series.csv'); s=s[s.cond!='CLEAN']
s['d1']=s['VUS|FIXED_a']-s['VUS|SubPCA']; s['d2']=s['VUS|FIXED_a']-s['VUS|PIX_a']
c=s.groupby(['cell','seed'])[['d1','d2']].mean().groupby('cell').mean()
print('SYN1 n',len(s),c.round(4).to_dict())
print('SYN1 contrasts PER_LOW',r(c.d1['SEASLOW']-c.d1['PERSLOW']),'PST_PERS',r(c.d1['PERSLOW']-c.d1['PERSHIGH']))
print('SYN1 by type',s.groupby('type')[['VUS|FIXED_a','VUS|PIX_a','VUS|SubPCA']].mean().round(3).to_dict())
# A3 dev baselines vs ViT (descriptive; A3 is heavily explored)
P20=[2,4,5,13,23,29,31,39,42,47,50,53,59,61,63,66,71,73,88,89]
d=e[e.group=='A3']; print('A3 groups n',len(d))
p=d[d.series.isin([f'A3Benchmark-TS{i}' for i in P20])]
for nm,dd in [('A3all',d),('A3pilot20',p)]:
    print(nm,len(dd),{c:r(dd[c].mean()) for c in ['AP|FIXED|raw','AP|PONLY|raw','AP|DIFF|raw','AP|MP|raw','AP|CHRONOS|raw','AP|POLY|raw','AP|SubPCA|raw']})
d=e[e.group=='NABDEV']; print('NABDEV',len(d),{c:r(d[c].mean()) for c in ['AP|FIXED|raw','AP|DIFF|raw','AP|POLY|raw','AP|SubPCA|raw','AP|CHRONOS|raw']})
```
</details>

<details><summary>輸出（節錄，原樣）</summary>

```
G1 n 80 M1A 0.065 M1B 0.3101 dM1 0.2451 pos 77 dM2 0.0641
EALIGN A3P20_w28 20 {'M1_ORIG': 0.2891, 'M1_FIXED': 0.472, 'M1_PONLY': 0.5586, 'M2_ORIG': 0.1289, 'M2_FIXED': 0.0939} FIX>ORIG 20
EALIGN A3_w240 100 {'M1_ORIG': 0.0665, 'M1_FIXED': 0.1165, 'M1_PONLY': 0.1335, 'M2_ORIG': 0.0819, 'M2_FIXED': 0.05} FIX>ORIG 90
EALIGN NAB_w240 11 {'M1_ORIG': 0.3134, 'M1_FIXED': 0.3061, 'M1_PONLY': 0.2438, 'M2_ORIG': 0.3263, 'M2_FIXED': 0.3104} FIX>ORIG 6
EALIGN-ZP A3P20_w28 {'AP_EWMA_causal_ORIG': 0.1289, 'AP_ZP_ORIG': 0.1875, 'AP_EWMA_causal_FIXED': 0.0939, 'AP_ZP_FIXED': 0.2696, 'AP_EWMA_causal_PONLY': 0.092, 'AP_ZP_PONLY': 0.2848}
EALIGN-ZP A3_w240 {'AP_EWMA_causal_ORIG': 0.0819, 'AP_ZP_ORIG': 0.0516, 'AP_EWMA_causal_FIXED': 0.05, 'AP_ZP_FIXED': 0.1337, 'AP_EWMA_causal_PONLY': 0.0532, 'AP_ZP_PONLY': 0.1286}
EALIGN-ZP NAB_w240 {'AP_EWMA_causal_ORIG': 0.3263, 'AP_ZP_ORIG': 0.3452, 'AP_EWMA_causal_FIXED': 0.3104, 'AP_ZP_FIXED': 0.3391, 'AP_EWMA_causal_PONLY': 0.2796, 'AP_ZP_PONLY': 0.31}
ECONF A4 100 {'AP|ORIG|raw': 0.0475, 'AP|FIXED|raw': 0.0685, 'AP|PONLY|raw': 0.0885, 'AP|ORIG|causal': 0.0535, 'AP|FIXED|causal': 0.0335, 'AP|ORIG|ZP': 0.0362, 'AP|FIXED|ZP': 0.0735, 'AP|ORIG|LC': 0.0385, 'AP|FIXED|LC': 0.0478, 'AP|PONLY|causal': 0.0396, 'AP|PONLY|ZP': 0.0884, 'VUS|ORIG|raw': 0.2336, 'VUS|FIXED|raw': 0.2684, 'VUS|PONLY|raw': 0.3407, 'VUS|DIFF|raw': 0.689, 'VUS|MP|raw': 0.4576, 'VUS|SubPCA|raw': 0.0977, 'VUS|POLY|raw': 0.1684, 'VUS|CHRONOS|raw': 0.7391}
   dAPraw FIX-ORIG 0.021 pos 79 neg 19 | PONLY-FIX 0.02 | FIXcausal-ORIGcausal -0.0199 pos 22
ECONF NABU 33 {'AP|ORIG|raw': 0.3707, 'AP|FIXED|raw': 0.3699, 'AP|PONLY|raw': 0.3163, 'AP|ORIG|causal': 0.4111, 'AP|FIXED|causal': 0.4056, 'AP|ORIG|ZP': 0.4635, 'AP|FIXED|ZP': 0.4626, 'AP|ORIG|LC': 0.4329, 'AP|FIXED|LC': 0.4319, 'AP|PONLY|causal': 0.3652, 'AP|PONLY|ZP': 0.4318, 'VUS|ORIG|raw': 0.3935, 'VUS|FIXED|raw': 0.3934, 'VUS|PONLY|raw': 0.3426, 'VUS|DIFF|raw': 0.1509, 'VUS|MP|raw': 0.1493, 'VUS|SubPCA|raw': 0.3413, 'VUS|POLY|raw': 0.4175, 'VUS|CHRONOS|raw': 0.1642}
   dAPraw FIX-ORIG -0.0009 pos 13 neg 20 | PONLY-FIX -0.0536 | FIXcausal-ORIGcausal -0.0055 pos 9
ec cols ['AP|POLY|raw', 'VUS|POLY|raw', 'AP|CHRONOS|raw', 'VUS|CHRONOS|raw']
EXP DEV 100 {'ORIG': 0.3762, 'FIXED': 0.4404, 'PONLY': 0.4955, 'SubPCA': nan, 'MP': nan, 'POLY': nan, 'CHRONOS': nan, 'TIMESFM': nan, 'FUSE_N': nan, 'FUSE_V': nan} dAP FIX-ORIG 0.05
EXP P 247 {'ORIG': 0.6152, 'FIXED': 0.6656, 'PONLY': 0.659, 'SubPCA': 0.2992, 'MP': 0.3537, 'POLY': 0.3988, 'CHRONOS': 0.6496, 'TIMESFM': 0.6402, 'FUSE_N': 0.6997, 'FUSE_V': 0.7157} dAP FIX-ORIG 0.0634
EXP X 188 {'ORIG': 0.4418, 'FIXED': 0.4591, 'PONLY': 0.3945, 'SubPCA': 0.3344, 'MP': 0.2602, 'POLY': 0.2852, 'CHRONOS': 0.1942, 'TIMESFM': 0.1918, 'FUSE_N': 0.2825, 'FUSE_V': 0.362} dAP FIX-ORIG 0.0438
EXP X family best {'CATSv2': 'FIXED', 'IOPS': 'FIXED', 'MGAB': 'MP', 'OPPORTUNITY': 'SubPCA', 'Power': 'MP', 'SED': 'IForest', 'SMD': 'FIXED', 'SWaT': 'SubPCA', 'Stock': 'TIMESFM', 'TAO': 'ROLLMAD', 'UCR': 'MP', 'WSD': 'FIXED'}
EXP X share FIXED>all10 0.3564
EENC P 247 {'FIXED': 0.6656, 'PIX': 0.458, 'RVIT': 0.4581, 'RAWV': 0.5517, 'SubPCA': 0.2992} FIX-PIX 0.2076 FIX-SubPCA 0.3663
EENC X 188 {'FIXED': 0.4591, 'PIX': 0.2887, 'RVIT': 0.2886, 'RAWV': 0.2186, 'SubPCA': 0.3344} FIX-PIX 0.1704 FIX-SubPCA 0.1246
EENC Z 84 {'FIXED': 0.664, 'PIX': 0.5243, 'RVIT': 0.5316, 'RAWV': 0.3731, 'SubPCA': 0.692} FIX-PIX 0.1397 FIX-SubPCA -0.028
SYN1 n 640 {'d1': {'PERSHIGH': 0.0746, 'PERSLOW': 0.2368, 'SEASHIGH': 0.0735, 'SEASLOW': 0.0927}, 'd2': {'PERSHIGH': 0.151, 'PERSLOW': 0.1037, 'SEASHIGH': 0.1851, 'SEASLOW': 0.2463}}
SYN1 contrasts PER_LOW -0.1441 PST_PERS 0.1622
SYN1 by type {'VUS|FIXED_a': {'LEVEL': 0.483, 'RAMP': 0.277, 'SPIKE': 0.461, 'VARB': 0.906}, 'VUS|PIX_a': {'LEVEL': 0.069, 'RAMP': 0.056, 'SPIKE': 0.324, 'VARB': 0.992}, 'VUS|SubPCA': {'LEVEL': 0.686, 'RAMP': 0.45, 'SPIKE': 0.044, 'VARB': 0.471}}
A3 groups n 100
A3all 100 {'AP|FIXED|raw': 0.1165, 'AP|PONLY|raw': 0.1335, 'AP|DIFF|raw': 0.559, 'AP|MP|raw': 0.0806, 'AP|CHRONOS|raw': 0.5219, 'AP|POLY|raw': 0.0343, 'AP|SubPCA|raw': 0.0231}
A3pilot20 20 {'AP|FIXED|raw': 0.0837, 'AP|PONLY|raw': 0.1052, 'AP|DIFF|raw': 0.4843, 'AP|MP|raw': 0.0638, 'AP|CHRONOS|raw': 0.5482, 'AP|POLY|raw': 0.0334, 'AP|SubPCA|raw': 0.02}
NABDEV 11 {'AP|FIXED|raw': 0.3061, 'AP|DIFF|raw': 0.1204, 'AP|POLY|raw': 0.3798, 'AP|SubPCA|raw': 0.3134, 'AP|CHRONOS|raw': 0.132}
```
</details>
