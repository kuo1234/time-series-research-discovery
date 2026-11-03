# D5 — REVIEW_DECISION（Paper-P0，Issue #58）

> 基準：main d75623c；PR #55 head 0997d52；PR #57 head 75afb72。這份是**反方（devil's advocate）審查**：盡量找出把現有證據寫成論文時會出錯的推論。不包含新計算。

## 1. 推論風險（9 項）

| # | 風險 | 具體證據 | 嚴重度 | 對策 |
|---|---|---|---|---|
| IR1 | **Garden of forking paths**：OEWK 是在已讀 NAB／Yahoo 上經 MM-1 → MM-2 → MM-R → MM-D → RXF → P1 多輪探索後才選出的 | NAB 合計 +0.1040 是開發資料；P2 的 C\* 選擇規則依賴 P1 H1a | 中 | P2（9bf7cd7）在讀任何 UCR／WSD 標籤之前封存，所以 UCR 結論本身受保護。論文必須把 NAB 數字標為開發集，不可與 UCR 並列為「確認」 |
| IR2 | **基準太弱造成的效應膨脹**：UCR 的 +0.29 部分反映 M0 在 UCR 特別弱 | M0 0.1924 < MP 0.3951；OEWK 對 MP 只有 +0.0875（97.5% CI 含 0），Facility −0.0695 | 高 | 主表必須同時列 MP；主張寫「相對 ViT4TS 的改進」，不寫「達到 UCR 最佳」 |
| IR3 | **來源洩漏**：sequence-disjoint ≠ source-disjoint | tr 一致率 0.00877；cluster 數 = 序列數 | 高 | G-a 寫法；補做來源可追溯的確認（§3.2） |
| IR4 | **指標選擇**：VUS 與固定 α F1 方向不一致 | A3／A4：VUS 小正、F1 小輸；WSD：VUS 不確定、F1 0.395→0.602 | 中 | 兩者都報；預先宣告 VUS-PR 為主要指標（P2 已如此規定） |
| IR5 | **選擇性報告／多重比較**：約 50 個研究中只有少數為正 | D1 §2 的大量 `NEGATIVE_STOP` | 中 | 第 7 章完整報告負面結果；附錄放全部證據表；只把 P3 UCR 當確認性主張 |
| IR6 | **跨 family 因果歸因** | A3 vs SMD 排序相反，但 NAB Art 上 MP 遠勝視覺；κ 方向錯；H-PER 被否證 | 高 | 只寫描述（D3 I3） |
| IR7 | **SMD proxy 標籤與預篩** | `interpretation_label` 聯集、依標籤存在預篩、40／44 為同一來源 | 中 | 對 B6 `HARM` 影響小（同標籤下的配對比較）；但 SMD 絕對數字不可與文獻並列 |
| IR8 | **Stage 1 → Stage 2 不可轉移** | i38：raw AP +0.1828 但事件命中 −13 | 中 | 題目與摘要只主張 ViT4TS |
| IR9 | **彈性停止與授權路徑**：E-LAYER B0 兩次不足後才以 A1／A2 換資料；三個 E 研究由 owner 授權，不是 Reviewer PASS | A1 修正排除規則、A2 引入 SMD；B1 取消 Stage B | 低–中 | 方法章列出完整時序；B6 的結論是 harm，所以彈性停止不會讓結論偏向正面 |

## 2. 反方最強的三個論點與回應

1. **「這只是把 median 換成 k-NN，沒有方法貢獻。」**
   回應：同意不是新算子。owner 政策允許有出處的改造與組合。可寫的貢獻是 (a) 指出 ViT4TS 的 median-reference 在自建且含異常的記憶下是瓶頸；(b) 用封存協定在家族內確認；(c) 把增益拆成部件，並發現機制依 family 不同；(d) 給出失敗邊界（重複異常、點尖峰、WSD）。新穎性的天花板是「實證分析型」碩論，不是方法型論文。
2. **「UCR 結果可能只是 discord 型資料對任何 NN 方法都有利。」**
   回應：部分成立（IR2）。反證是 NAB AWS／Tweets 上 M0 不弱，但 OEWK 仍贏（已讀資料，只能當弱證據）。唯一能真正回答的是在**非 discord 設計**、來源可追溯的 family 上做確認（§3.2）。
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

## 4. 給 Reviewer 的問題

1. 是否同意 `REFRAME → GO_WITH_SCOPED_CLAIMS`（敘事 A）？
2. E-OEWK-SRC 是否值得封存？若是，主要標籤用 `interpretation_label` proxy 還是 `test_label`？
3. PR #55（E-LAYER，archival-ready）與 PR #57（E-HYB，尚未審查）的合併順序。
