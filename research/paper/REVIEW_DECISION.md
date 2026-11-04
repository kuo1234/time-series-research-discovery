# D5 — REVIEW_DECISION（Paper-P0，Issue #58）

> 基準：main d75623c；PR #55 head 0997d52；PR #57 head 75afb72。這份是**反方（devil's advocate）審查**：盡量找出把現有證據寫成論文時會出錯的推論。不包含新計算。

## 1. 推論風險（9 項）

| # | 風險 | 具體證據 | 嚴重度 | 對策 |
|---|---|---|---|---|
| IR1 | **Garden of forking paths**：OEWK 是在已讀 NAB／Yahoo 上經 MM-1 → MM-2 → MM-R → MM-D → RXF → P1 多輪探索後才選出的 | NAB 合計 +0.1040 是開發資料；P2 的 C\* 選擇規則依賴 P1 H1a | 中 | P2（9bf7cd7）在讀任何 UCR／WSD 標籤之前封存，所以 UCR 結論本身受保護。論文必須把 NAB 數字標為開發集，不可與 UCR 並列為「確認」 |
| IR2 | **基準太弱造成的效應膨脹**：UCR 的 +0.29 部分反映 M0 在 UCR 特別弱 | M0 0.1924 < MP 0.3951；OEWK 對 MP 只有 +0.0875（97.5% CI 含 0），Facility −0.0695 | 高 | 主表必須同時列 MP；主張寫「相對 ViT4TS 的改進」，不寫「達到 UCR 最佳」 |
| IR3 | **來源洩漏**：sequence-disjoint ≠ source-disjoint | tr 一致率 0.00877；cluster 數 = 序列數 | 高 | G-a 寫法。§3.2 的 SMD 方案只剩 ≤ 5 台 machine-disjoint 且屬同一 family，**不能**補這個缺口；跨來源確認需要新的獨立資料來源（R2 更正） |
| IR4 | **指標選擇**：VUS 與固定 α F1 方向不一致 | A3／A4：VUS 小正、F1 小輸；WSD：VUS 不確定、F1 0.395→0.602 | 中 | 兩者都報；預先宣告 VUS-PR 為主要指標（P2 已如此規定） |
| IR5 | **選擇性報告／多重比較**：約 50 個研究中只有少數為正 | D1 §2 的大量 `NEGATIVE_STOP` | 中 | 第 7 章完整報告負面結果；附錄放全部證據表；只把 P3 UCR 當確認性主張 |
| IR6 | **跨 family 因果歸因** | A3 vs SMD 排序相反，但 NAB Art 上 MP 遠勝視覺；κ 方向錯；H-PER 被否證 | 高 | 只寫描述（D3 I3） |
| IR7 | **SMD proxy 標籤與預篩** | `interpretation_label` 聯集、依標籤存在預篩、40／44 為同一來源 | 中 | 對 B6 `HARM` 影響小（同標籤下的配對比較）；但 SMD 絕對數字不可與文獻並列 |
| IR8 | **Stage 1 → Stage 2 不可轉移** | i38：raw AP +0.1828 但事件命中 −13 | 中 | 題目與摘要只主張 ViT4TS |
| IR9 | **彈性停止與授權路徑**：E-LAYER B0 兩次不足後才以 A1／A2 換資料；三個 E 研究由 owner 授權，不是 Reviewer PASS | A1 修正排除規則、A2 引入 SMD；B1 取消 Stage B | 低–中 | 方法章列出完整時序；B6 的結論是 harm，所以彈性停止不會讓結論偏向正面 |

## 2. 反方最強的三個論點與回應

1. **「這只是把 median 換成 k-NN，沒有方法貢獻。」**
   回應：同意不是新算子。owner 政策允許有出處的改造與組合。可寫的貢獻是 (a) 指出 ViT4TS 的 median-reference 在自建且含異常的記憶下是瓶頸；(b) 用封存協定在家族內確認；(c) 把增益拆成部件，並發現機制依 family 不同；(d) 給出失敗邊界（重複異常、點尖峰、WSD）。目前最可靠的定位是「已知方法的合理適配＋有對照的實證貢獻」；**不預先鎖定學術價值的上限**，若未來有更好的機制組合，仍可主張更具體的方法增量（依 Reviewer 5762959811 §3 修正；原句把上限寫死為「實證分析型」碩論）。
2. **「UCR 結果可能只是 discord 型資料對任何 NN 方法都有利。」**
   回應：部分成立（IR2）。反證是 NAB AWS／Tweets 上 M0 不弱，但 OEWK 仍贏（已讀資料，只能當弱證據）。唯一能真正回答的是在**非 discord 設計**、來源可追溯、**新的獨立 family** 上做確認；§3.2 的 SMD 方案受 ≤ 5 台 machine 與同一 family 的限制，目前不足以回答（R2 更正）。
3. **「WSD 沒贏、A3／A4 的 F1 輸，所以不是普遍改進。」**
   回應：同意，也不主張普遍改進。符合 owner 的「大贏小輸」政策：在所有 family 中，VUS 都沒有 CI 上界 < 0 的損失；F1 的損失 ≤ 0.023。

## 3. 決策

**判定：`REFRAME` → 以敘事 A 進入寫作（`GO_WITH_SCOPED_CLAIMS`）**

- **不是 NO-GO：** 有一個封存、CI 下界遠離 0 的確認結果（UCR +0.2901，97.5% CI [+0.2177, +0.3650]），以及完整的負面結果鏈可以支撐碩論。
- **不是無條件 GO：** 必須把主張從「改進 VLM4TS」重構為「ViT4TS Stage 1 記憶聚合的範圍內確認＋失敗分析」，並遵守 D2 的不可主張清單。

### 3.1 不做新模型、不做新實驗，能寫到哪裡
- 可以寫出完整的敘事 A 碩論（第 1–8 章），主結論的外部效度為「**UCR 家族內、序列不重疊**」。
- 第 7 章（E-CTX／E-LAYER／E-HYB）與附錄（Stage 2）可以直接由現有證據完成。
- 一定要承認的缺口：G-a（來源）、G-f（k）、G-e（成本）、G-g（Stage 2）。
- 寫作前還需要的 docs-only 工作：讀 MuSc §3 的聚合公式；核對 AP_med_self 與論文 all-pairs 是否嚴格等價；為主表整理逐 arm 成本表（全部可由已提交檔案完成）。

### 3.2 E-OEWK-SRC：**未成熟的條件性候選**（R2／R3 修正版；**不批准封存或執行**）

> **上限（先讀這一行）：** SMD 官方只有 **28 台 machine**（OmniAnomaly README），E-LAYER Stage B 已讀的 40 條 channel 來自其中 **23 台**（`resultsB/E_LAYER_B_APPENDIX.md`@0997d52）。真正 machine-disjoint 的分析集**最多只剩 5 台**：machine-2-2、3-1、3-11、3-7、3-9。依已提交的 `resultsB/b0v3_audit.json`（只讀 metadata 欄位 `orig`／`status`），這 5 台在 720 條 `NOT_SELECTED_QUOTA` 中共有 121 條 channel（27／21／22／29／22）。**720 條未選 channel 不等於 720 個獨立來源**；channel 數再多，cluster 數仍是 5。這些資料也仍屬**同一個 SMD family**：machine-disjoint ≠ unseen family。

**現況（Reviewer 5762959811 §2 R2、§4 Q2）：** E-OEWK-SRC 降級為留在 D2 的候選，**本 Paper-P0 不批准封存或執行**。只有在下列三項 metadata／設計審查都通過之後，才可能另提預註冊；在那之前不消耗任何保留的 SMD channel：

1. **來源／cluster 資格審查（label-blind、不渲染）：** 列出 5 台 machine 的可用 channel、非常數 channel、與已讀資料的內容去重。注意：B0 v3 已依「非常數且 `interpretation_label` ≥ 1 點」預篩全部 784 條 SMD channel（`elayer_b0_audit_v3.py` 第 3、88 行），所以 720 條在 channel 層級**已有 label-presence 選取**，雖然沒有讀過逐點標籤、沒有渲染、沒有評分，也沒有做內容去重（`exact_frac`＝`null`）。
2. **power／precision 可行性審查：** 以 5 個 cluster 做 cluster bootstrap，CI 的可信度與寬度必須先用已讀資料（例如 E-LAYER 的 23 台 machine 的 A0 分數變異）做 design arithmetic 估計。若 5 個 cluster 不足以支持「97.5% CI 下界 > 0」這類判定，就不能用它當確認性主張，最多是描述性的 transfer check。
3. **評估任務先定義（R3，見 D2 G-b 的統一定義）：** 先決定要主張哪一種任務，再談標籤。**D5 不指定**哪一種是「唯一主要確認」：
   - (T-M) **標準 SMD machine-level detection**：用 `test_label`；必須事先定義 38 個 channel → 1 條 machine score 的 label-free aggregation、cluster 單位（machine）與公平的 A0 comparator。
   - (T-C) **per-channel anomaly-attribution proxy**：用 `interpretation_label` 建構事先定義的 channel-level surrogate label；只能主張代理任務上的增量，必須揭露 selection-by-label-presence，不能升格為官方 SMD benchmark 結論。

**原判定名稱的處置：** 原 `OEWK_GAIN_CONFIRMED_SRC`／`OEWK_HARM_SRC` 撤回，不再作為本 PR 的計畫判定。若要做跨 family 的外部確認，需要新的獨立資料來源（例如 KPI／AIOps-2018 或 UCR 以外、來源可追溯的資料，需 owner 決定），而不是把 SMD channel 當成新 family。

<details>
<summary>過時（歷史紀錄）：§3.2 原文（HEAD 3239abe），保留逐字</summary>

### 3.2 單一最有資訊量的補強實驗（**只是設計，未授權、未執行**）

**E-OEWK-SRC：在來源可追溯、從未讀過的 SMD channel 上確認 OEWK vs M0**

| 項目 | 設計 |
|---|---|
| 問題 | UCR 的 OEWK 增益能否在**非 discord 設計、來源（machine）可追溯**的 family 上重現？這同時回答 IR2 與 IR3 |
| 資料 | B0 v3 保留的 720 條 `NOT_SELECTED_QUOTA` SMD channel（未經內容測試、渲染、評分）。先做一次不看標籤、不渲染的 CPU 資格稽核（可改寫自 PR #57 的 `ehyb_b0v4_audit.py`，原為 E-HYB 抽 50 條而寫，從未執行）：列出 machine 分布、非常數 channel、與 E-LAYER 40 條的內容去重。**主要分析集 = 不屬於 E-LAYER 已讀 23 台的 machine（machine-disjoint）**；全部 720 條為次要集 |
| 為什麼選它 | (1) OEWK 從未在 SMD 上評分過；(2) machine 是可追溯的來源單位，可以做真正的 cluster bootstrap；(3) SMD 不是 discord 設計；(4) 已在 B1 中為此保留 |
| arm | M0（= A0 = FIXED）vs OEWK（AP_k3_ovl，k=3、重疊排除規則與 P2 完全相同）；次要：AP_k1_ovl、AP_med_self、DIFF、MP、POLY（TSB-AD 預設） |
| 標籤 | 主要：channel 層級 `interpretation_label` 聯集（與 E-LAYER 相同 proxy）。預註冊敏感度：machine 層級 `test_label`。兩者都要在 seal 前固定。是否依「標籤存在」預篩也必須在 seal 時明定並揭露（G-b） |
| 指標與檢定 | VUS-PR（TSB-AD `generate_curve(..., 'opt', 250)[7]`）；**machine-cluster** bootstrap 10,000、97.5% CI；主判定：OEWK−M0 的 CI 下界 > 0 → `OEWK_GAIN_CONFIRMED_SRC`；CI 含 0 → `INCONCLUSIVE`；CI 上界 < 0 → `OEWK_HARM_SRC` |
| 預先宣告的預測 | 依 k 的事件數假說：若 SMD channel 的事件數中位數 ≥ 3，預測 k3 ≥ k1（WSD 型）；否則 k1 ≥ k3（UCR 型）。只作次要檢定 |
| 成本 | 只需 A0 token（ViT4TS final layer）＋CPU matching；不訓練、不調參、不呼叫 VLM |
| 無論結果都有資訊 | 確認 → 外部效度從「UCR 家族內」擴大到「跨來源」；不確定或有害 → 論文清楚寫出 OEWK 的適用邊界（與 WSD 一致），仍可寫 |
| 程序 | 協定封存 → Reviewer PASS → 一次性執行 → joint review；不得先看 SMD 上的 OEWK 分數 |

> 不選其他候選的理由：再做一次 E-HYB Stage B，預期只會確認已讀資料上的負面結果；UCR 的來源缺口無法在 UCR 內補救；再做一次 Stage 2 端到端需要付費 API 與大量序列，而且不是論文主軸。

</details>

## 4. 給 Reviewer 的問題

> **Reviewer 回覆（PR #59 review 5762959811）：** Q1 同意敘事 A（開始寫作的 GO）；Q2 E-OEWK-SRC 現在不值得 seal（見修正後 §3.2）；Q3 #59 修正 R1–R3 後可獨立合併，#55 先做補件複審，#57 先做 E-HYB 專項審查。以下保留原提問。

1. 是否同意 `REFRAME → GO_WITH_SCOPED_CLAIMS`（敘事 A）？
2. E-OEWK-SRC 是否值得封存？若是，主要標籤用 `interpretation_label` proxy 還是 `test_label`？
3. PR #55（E-LAYER，archival-ready）與 PR #57（E-HYB，尚未審查）的合併順序。
