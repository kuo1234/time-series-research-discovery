# D2 — CLAIM_EVIDENCE_GAPS（Paper-P0，Issue #58）

> 基準：main d75623c；PR #55 head 0997d52；PR #57 head 75afb72。數字與狀態對應 [D1 EVIDENCE_MAP](EVIDENCE_MAP.md)。Docs only，0 新計算。

## 0. 總原則（防止過度與不足兩種錯誤）

- **不可寫**「所有內部改動在新資料上都失敗」。反例：MM-3 UCR 的 OEWK−M0 +0.2901（97.5% CI [+0.2177, +0.3650]）是封存協定、當時未讀資料上的 `CONFIRMED_WITHIN_SCOPE`；E-CONFIRM 的 FIXED 在 A4 raw 分數層 +0.0210 [0.0110, 0.0313]；E-ENC 的 CLIP − PIX +0.140 [0.042, 0.282]。
- **不可寫**「融合已在新資料上確認失敗」。E-HYB Stage B 沒有執行（B1）；Stage A 的負面結果全部來自已讀資料。
- **不可寫**「WSD 上 OEWK 有害」。WSD 是 `INCONCLUSIVE`（+0.0203，97.5% CI [−0.0323, +0.0757]）。
- 失敗的只有 **B6（E-LAYER Stage B）** 一項是在 unread 資料上判定為 `HARM`：−0.0501 [−0.0889, −0.0124]。

## 1. 可以主張／不可以主張／還需要什麼

| # | 主張範圍 | 可以主張（證據） | 不可以主張 | 若要主張，需要什麼 |
|---|---|---|---|---|
| C1 | **OEWK 記憶聚合（核心）** | 在 P0 凍結、P2 封存的 UCR 82 條（sequence-disjoint within family）上，OEWK 相對 M0 的 VUS-PR +0.2901，97.5% CI [+0.2177, +0.3650]，73 好／6 差／3 平；每個 UCR domain 與每個 LODO 下界皆 >0 | source-disjoint 或跨 family 的泛化；增益來自「時間排除」（UCR S1 +0.0016）；k=3 是最佳 k；方法新穎性（MP exclusion zone、k-th NN、MuSc、VLM4TS all-pairs 都有先例） | 一個 **source-disjoint**（不同病人／機台／原始檔）的新 family 封存確認（見 D5 §3.2） |
| C2 | OEWK 在 NAB 的增益 | 已讀 NAB 44 條 +0.1040 [+0.0575, +0.1563]（`EXPLORATORY`） | 確認性結論（NAB 被大量探索） | 新的 unread NAB-like 資料 |
| C3 | OEWK 的機制 | 機制**依 family 不同**：UCR 在固定路徑 M0 → AP_med_self → AP_k3_self → OEWK 上的算術拆解為 +0.1235／+0.1650／+0.0016（**不是隔離的因果比例**；第一步同時改變原型形式與 self-matching set）；NAB 與 WSD 是時間排除（RXF F1 +0.0263；WSD S1 +0.0443） | 單一主要機制；「約 95% 來自時間排除」是不變比例（只是三臂的代數分解） | 在第三個確認 family 預先指定分解規則 |
| C4 | FIXED M0（idx 修正） | 程式事實；A4 raw ΔM1 +0.0210 [0.0110, 0.0313] `REPAIR_CONFIRMED` | 原系統告警路徑改善（A4 causal M2 −0.0199）；效應 ≥0.02（CI 下界 0.011） | Stage 2 端到端（見 G-g） |
| C5 | Context 效應（E-CTX-0） | 合成 w240：遠處 pixel-identical patch 的 token 被改變（0.0421 [0.0407, 0.0436] = 0.18·Ḡ），C0 = 0 ⇒ 來自 attention | 有害（E2 未達）；真實資料效果；解析度–脈絡兩難已被證實 | 真實資料的 E-CTX-1（未觸發，也未授權） |
| C6 | Mid-layer（E-LAYER） | B6 在 unread 資料上 `STAGE_B_HARM`；A0 是 unread 集上最好的 ViT4TS arm | B6 為改進；Stage A 訊號成立；SMD 標準 benchmark 結果 | — （已關閉） |
| C7 | 融合（E-HYB） | 已讀資料上沒有 label-free 融合在所有 group 非劣（`NO_NONINFERIOR_CANDIDATE`）；spike gate κ 方向錯 | 「融合在新資料上確認失敗」；「融合不可行」 | unread 的 Stage B（目前不建議，見 D5） |
| C8 | Vision vs numeric 排序依 family 改變 | 同 split 的描述：A3 \|diff\| 0.903 vs FIXED 0.440；A4 Chronos 0.7391 vs 0.2684；SMD（unread）A0 0.426 vs DIFF 0.165／MP 0.090；E-EXPAND 12 族中 FIXED 只在 4 族勝過所有非視覺基線 | 排序**因為**異常類型（point vs contextual）而改變 | 控制 family 的介入設計（見 G-d） |
| C9 | Stage 2 | 12 條已讀序列上，A3 Stage-1-only 的 pooled F1 不低於任何 Stage 2 變體；GPT-4o 在 NAB 上的刪除 14/14 為 FP | 端到端 VLM4TS 增益或損失的泛化；與論文 Table 1 的 GPT-4o 等價（模型為 relay `gpt-4o-2024-11-20`）；delete-only 的新穎性（2503.21833） | 足夠樣本的 Stage 2 端到端協定（見 G-g） |

## 2. Issue #58 指定的七個缺口

### G-a　UCR source-disjoint 缺口
- **事實：** `ucr_tr_match_rate` = 0.00877（2/228，遠低於門檻 0.9）⇒ `UNTRUSTED_FALLBACK_TO_CONTENT_CLUSTERS`（`p0_final.json`@c9b2448）。cluster 數 = 序列數（UCR 82 = 82），所以 cluster bootstrap 等同逐序列 bootstrap。
- **影響：** 只能稱 `SEQUENCE_DISJOINT_WITHIN_FAMILY_VALIDATION`。同一病人或機台、但內容不重疊的片段可能同時出現在已讀集與 P3 集。UCR 只有 3 個 domain（Medical 54／Facility 21／HumanActivity 7）。
- **論文寫法：**「在 UCR 家族內、與開發資料序列不重疊的 82 條上確認」；不寫「held-out dataset」或「unseen domain」。
- **補救：** UCR 本身無法補救，因為來源無法追溯。只能靠另一個來源可追溯的 family。

### G-b　SMD `interpretation_label` ≠ `test_label`
- **事實：** E-LAYER Stage B 的 SMD 標籤是 `interpretation_label` 的聯集（每個異常有貢獻的維度），用作 channel 層級的 **proxy**；OmniAnomaly 的偵測 GT 是 machine 層級的 `test_label`。SMD channel 依標籤**存在**預篩（≥1 標註點），所以選取不是 label-blind。
- **影響：** E-LAYER 的 SMD 數字（含 A0 0.426 vs DIFF 0.165）**不是標準 SMD benchmark 數字**，不能與文獻 SMD 數字並列；B6 `HARM` 是相對比較（同一 proxy 下 B6 vs A0），內部有效性較強。
- **評估範圍的統一定義（R3 更正，取代原「補救」句）：** 兩種標籤對應兩種不同任務，不可混用，也不在審查前指定哪一種是「唯一主要確認」：
  - (T-M) **標準 SMD machine-level detection**：GT 是 `test_label`（README：逐點是否異常，整台 machine 一條）。必須事先定義 38 個 channel → 1 條 machine score 的 label-free aggregation、以 machine 為 cluster、並給 A0 同樣的 aggregation 作公平 comparator。
  - (T-C) **per-channel anomaly-attribution proxy**：用 `interpretation_label`（README：每個異常有貢獻的維度清單）事先建構 channel-level surrogate label。只能主張代理任務上的增量，必須揭露 selection-by-label-presence，不能寫成官方 SMD benchmark 結論。E-LAYER Stage B 屬於這一類。
  - 不論哪一種，都以 machine 為 cluster。
  - <sub>原句（3239abe）：「若要再用 SMD：預先指定 test_label 與 interpretation_label 兩種標籤的敏感度，且以 machine 為 cluster。」</sub>

### G-c　E-HYB Stage B 跳過
- **事實：** Amendment B1 在 Stage A 之後、接觸任何 Stage B 資料之前取消 Stage B。原因：沒有 admissible candidate，且預註冊沒有規範這個分支。這是揭露的偏離。
- **影響：** 融合的 P1／P2 標籤從未在 unread 資料上檢定。「融合在新資料上失敗」**不成立**；可成立的是「在已讀資料上，所測的 label-free 融合規則沒有一個在每個 group 都非劣」。
- **得到的：** 720 條 SMD channel 沒有被渲染、評分或讀取逐點標籤（但已依 `interpretation_label` 存在預篩，見 D5 §3.2）。**720 條 channel ≠ 720 個獨立來源**：它們分屬 28 台 machine，其中不在 E-LAYER 已讀 23 台之內的只有 5 台；而且仍是 SMD 同一 family。所以它不是跨 family 確認的資料（R2 更正；原句：「720 條 SMD channel 保持未讀，可留給更有資訊量的確認（見 D5）。」）

### G-d　跨 family 因果歸因未識別
- **事實：** 「視覺在 contextual／regime 型序列較好、原始值方法在點尖峰較好」是**跨 family 的相關觀察**。family 同時改變了異常類型、序列長度、雜訊、異常密度、標註規則與來源（例：A3 是合成點異常；SMD 是伺服器指標＋proxy 標籤）。
- **反證／干擾：** 在 SYN-1 的合成介入中，H-PER（週期性解釋）`CONTRADICTED`；EA1 的族內相關只有 +0.19（全體 +0.45）。在 E-HYB 中，κ（尖峰度）方向與預期相反：A3 1.71 < SMD 7.79。
- **論文寫法：**「排序依資料族而變」（描述），不寫「因為異常類型」（因果）。

### G-e　GPU／matching 成本與公平性
- **事實：** UCR P3 的 GPU encode 466.7 s（不是端到端）；OEWK 等 arm 的 matching 4,870.7 s；峰值 29,187.7 MiB（不是 GB；P3_RESULT 的「29.2 GB」已勘誤）。成本政策（n_windows ≤ 4000）排除 1 條 Facility 序列（14,958 窗口）。all-pairs 記憶是 O(n²) 窗口對。
- **公平性：** 數值基線（DIFF／MP／POLY）為 CPU、TSB-AD 預設超參數、未調參；MP 不是 UCR 上最強的 discord 方法（不是 DAMP／MERLIN）。渲染時間與端到端成本 `NOT_ASSESSED`。
- **論文寫法：** 報告逐 arm 的成本表與排除規則；不主張速度或部署優勢；說明「OEWK 比 M0 貴」（M0 為 median-reference 的省記憶體版本，這正是論文選它的理由）。

### G-f　k1／k3 反轉
- **事實：** UCR k3−k1 −0.0328 [−0.0470, −0.0206]（k1 好，10／60）；WSD +0.0457 [+0.0273, +0.0670]（k3 好）；已讀 NAB −0.0036 [−0.0134, +0.0076]（無差）；P1 合成 R=1 時 k1 較好（−0.015）。
- **解讀（未檢定）：** 與「事件數假說」一致（UCR 每條恰 1 事件；WSD 事件數中位數 4），但沒有因果隔離。
- **影響：** k = 3 是事前固定的選擇，不是最佳化結果。目前**沒有不看標籤的 k 規則**（P51 R6）；不可事後改選 k1 報告 UCR 0.515。
- **論文寫法：** 主判定固定 k = 3（預封存，不事後改主方法）；但 UCR 上 k1 0.5153 **高於** k3 0.4826 這一點必須放進**方法主表**，不可只放附錄（Reviewer 5762959811 §3）；把「k 隨重複異常數而定」列為開放問題。

### G-g　Stage 1 ≠ Stage 2 端到端
- **事實：** 所有 OEWK／FIXED／E-LAYER／E-HYB 結果都是 **Stage 1 raw 分數的 VUS-PR**。i38 顯示 Stage 1 AP 改善不等於候選區間改善（A3 w28 causal：raw AP +0.1828，但命中 −13、F1 −0.0741）。Stage 2 的證據只有 12 條已讀序列，且模型是替代模型或 relay GPT-4o。
- **影響：** 論文標題與摘要只能主張 **ViT4TS（Stage 1）**，不能主張 VLM4TS 端到端。
- **論文寫法：**「我們改進並分析 VLM4TS 的視覺篩選階段（ViT4TS）」；Stage 2 作為限制與附錄的小型複核。

## 3. 其他必須揭露的限制

1. **指標方向不一致：** A3／A4 上 OEWK 的 VUS 為小正，但固定 α=0.01 的 F1 下降（A3 0.435→0.412、A4 0.291→0.282）；WSD 的 VUS 不確定，但 F1 大贏（0.395→0.602）。兩個指標都要報告。
2. **評估器：** 論文的 Table 1 只能用 repo pair-counting 重現；F1-max 是用測試標籤選 α（不可部署）。主要指標用 VUS-PR（TSB-AD），Orion F1 為次要。
3. **基準本身的缺陷：** Yahoo、NAB、NASA 屬於 Wu & Keogh（2009.13807）批評的資料集（triviality、run-to-failure）。
4. **owner 授權 ≠ Reviewer PASS：** E-CTX-0、E-LAYER、E-HYB 的執行由 owner 授權（seal → run → joint review），不是 Reviewer 事前 PASS。
5. **附錄 w28 0.906 未重現**（最大 0.862）；論文 A4 一格不符（0.442 vs 0.565）。

## 附加限制（2026-11-04，勘誤 E-a／E-b）

6. **讀出名稱與取層：** 上游列讀出是每欄最高 60 個 row 的平均（不是 0.25 分位數）；E-CTX 的時間分數描述用的是下四分位數，不能當作 ViT4TS 定位行為的證據。A0 token 是最後一個 block 經 `ln_post` 的未投影 token；E-LAYER 的 B6／B9 沒有經過 `ln_post`，所以層的比較混入正規化差異。見 [CORRECTIONS_Ea_Eb.md](CORRECTIONS_Ea_Eb.md)。
