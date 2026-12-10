# PREREG S7 第一階段：零樣本元件的巢狀組合（ViT4TS++ Phase 1）

寫於 2026-12-09，**早於任何 Stage 7 數字**。依據：`stage7/STAGE7_BRIEF.md`、`stage7/COMPONENT_CATALOG.md`。

**資訊狀態（揭露）**
- 主模型尚未收到任何 P5 開發結果。P5 的 D-A 會報告 TD-k3（與本預登記的 R1 相近），寫本文時沒有看過。
- 已知且影響本設計的既有結果：
  - S4_BENCH：官方 Eva 350 PCW_x30 .6508；全 DEV 組宏平均 .6282；
  - S4_ROBUST：SP-REF q10 在 MULTI k3 +.082，在 x30 只有 +.0084；
  - S4_WHY 的事件長度相關；
  - E12b 的 MP 互補缺口。

本階段只含**零樣本**元件。S7-A1 已取代此處「不需新 encode」的舊前提：Stage 7 必須用 S4_BENCH encoder 重新編碼完整入池序列。需要其他 encoder 的探針（T1、T6、T4）、監督式讀出層（H5）與操作點（H10），仍須在其結果出現之前另行登記。

## 1. 資料與評估契約
- **資料池**：S4_BENCH 的 `dev_core` 600 個 DEV logical IDs（UCR Archive 250＋TSB-AD-U 官方 Eva 350），扣除 `stage5/p5_training_lineage_exclusion_v1.csv` 中的序列（保持 EDB 轉移測試的血緣互斥）。來源組依 `stage4/data_manifests/groups_v1.csv`。
- **指標**：**官方 harness**（`stage4/harness/`；TSB-AD v1.5 `get_metrics`，whole-series，sliding window 依 `find_length_rank`）的 VUS-PR。mini-lab 不參與選擇（目錄 §0.1-3：兩者在 MULTI 的方向不同）。
- **彙總**：每條序列 → 組內平均 → **組等權**平均。官方慣例的序列等權只在 §5 的基準表中報告。
- **分層**（只用於守衛與報告）：
  - UCR＝UCR2021；
  - TSB-MULTI＝TSB-AD-U 中事件數 ≥ 2；
  - TSB-SINGLE＝事件數 = 1；
  - 事件數取自既有 manifest。
- **外折**：5 折，依來源組。fold = (int(sha256(group_id + "|S7|20261209")[:8], 16) mod 5) + 1。
- **bootstrap**：
  - 外折估計：組級 10,000 次，seed 202712100701；
  - 訓練折內的選擇判準：組級 1,000 次，seed 202712100702＋折號。

## 2. 基線與候選元件（皆改自官方 harness 的實作）
- **B0**：PCW_x30（S4_BENCH 的實作，數值必須與 S4_BENCH 逐序列表一致，見 §6）。

**槽位 R（參考側，最多選 1 個）**

| 代號 | 定義 |
|---|---|
| R1a | 擴大排除帶：合法參考改為起點相差 ≥ 480 點（2W），其餘同 B0（x30） |
| R1b-x30 | block-min：合法參考依起點分成寬 960 點的時間區塊；每個 query patch 對每個區塊取最小距離，再對「區塊距離」套 x30（最小 ⌈.3·區塊數⌉ 個的平均） |
| R1b-k3 | 同上，但對區塊距離取第 3 小 |
| R2 | SP-REF：依 raw-x30 的逐視窗分數（S4_ROBUST 定義）移除參考池中最高的 10% 視窗，其餘同 B0 |

- 共同規則：處理後合法參考（或區塊）少於 3 個的 query 視窗，退回 B0 的計算。

**槽位 T（尺度）**
- **T7**：對 token 做 k×k 平均池化，k ∈ {1, 3}；k = 3 時 L2 normalize 後，PCW **在池化後**重新估計；兩個尺度的點分數以調和平均融合（VLM4TS 式）。開或關。

**槽位 H（外部數值專家，最多選 1 個）**

| 代號 | 定義 |
|---|---|
| H1 | 週期 Matrix Profile（stumpy）：子序列長度 m＝`lab.period_acf` 的 ACF 峰值週期；只有 ACF(m) ≥ .5 的序列才融合，否則維持原分數 |
| H2 | HYDRA 官方程式（README 預設：winsize 30、mode 'approx'）；程式無法在官方 harness 上執行時，H2 記為不可用 |

- **融合方式**（兩者相同）：與當前組合的分數取「序列內百分位秩」的等權平均（權重 .5，不調）。
- **准入門檻**（在訓練折上量測，不過門檻就不進入比較）：逐序列 oracle 缺口（max(視覺, 外部) − 視覺）的組等權平均 ≥ .03，**且**逐序列分數的 Pearson 相關中位數 < .5。

## 3. 巢狀選擇規則（每個外折的訓練部分內執行，順序固定 R → T → H）
1. 對當前組合，逐一加入該槽位的每個候選，在訓練折上計算組等權 ΔVUS-PR。
2. 取 Δ 最大的候選，**只有同時滿足**以下條件才接受，否則該槽位留空：
   - Δ ≥ +.01；
   - 組級 bootstrap CI 下界 > 0；
   - UCR、TSB-MULTI、TSB-SINGLE 三層的點估計都 ≥ −.02。
3. 每個外折最多選 3 個元件（每個槽位最多 1 個）。

**外折評估**：外折 k 用「在折 k 以外選出的組合」計分，與 B0 比較。

**最終組合**：在全部資料池上執行同一套規則，用於 §5 的基準表與 EDB 轉移。

## 4. 主要判準（巢狀外折，組級 bootstrap）
| 判定 | 條件 |
|---|---|
| **COMBINATION_EFFECTIVE** | 組合 − B0 ≥ +.02、CI 下界 > 0，且三層點估計都 ≥ −.03 |
| POSITIVE_SMALL | CI 下界 > 0，但未達 +.02 或有分層 < −.03 |
| NO_ZERO_SHOT_GAIN | CI 包含 0 |
| HARMFUL | CI 上界 < 0 |

- 結論措辭限定為「已曝光 DEV 上的巢狀估計」。
- 必報：
  - 各元件在 5 個外折中被選中的次數（穩定性）；
  - 逐層結果；
  - 每個單一元件相對 B0 的外折差值（描述性）；
  - AP；
  - Stage 6 定義的 halo 剖面與固定候選預算召回（描述性）。

## 5. 官方基準表與外部轉移（描述性）
- 最終組合在**官方 Eva 350** 上，以序列等權（官方慣例）與組宏平均報告，並列：B0、RAW_x30、PCW_k3、S4_BENCH 既有的基準方法，以及 H2（可執行時）。註明 Eva 350 曾出現在本研究的開發歷史中。
- EDB：只有在其標籤契約修正並通過之後，才以 `TRANSFER_` 等級另行登記評估。

## 6. 實作前檢查（不通過就停止，不看任何結果）
1. **（已由 S7-A1 §2／S7-A2 §1 取代）** B0 parity 的舊範圍為全部 600 IDs；正式端到端 parity 現為 589 lineage-eligible IDs，容差 `1e−6`。600-ID 官方表仍須完整，僅做參照表完整性檢查。
2. R1a、R1b、R2、T7、H1 的合成單元測試，包括退回規則、區塊邊界、池化後重新估計 PCW、ACF 閘門。
3. H2：確認官方程式能在 3 條序列上執行並產生逐點分數，記錄版本與授權。
4. 實作完成後，由 Claude Sonnet 唯讀審查程式是否符合本預登記，審查通過才執行。

## 7. 敏感度（只報告，不參與選擇）
R1a 的排除帶 ∈ {2W, 4W}；R1b 的區塊寬度 ∈ {480, 960, 1920}；R2 的 q ∈ {5%, 20%}；T7 的 k ∈ {1, 5}；H 的融合權重 ∈ {.3, .7}。

## 修正案 S7-A1（2026-12-09；依 Sonnet 開跑前審查 `stage7/agents/S7_AUDIT/S7_PRE_RUN_AUDIT.md`；尚無任何 Stage 7 候選元件的數字）
1. **token 來源（審查 S3；取代 §8 的「不需新 encode」）**：
   - S4_BENCH 只存了 UCR 且 T ≤ 30,000 的 layer-12 token（fp16），Eva 350 全部沒有。
   - 改為：**所有序列一律用 S4_BENCH 的 encoder 實作**（同模型、同渲染、同前處理）重新 encode 成 float32 token，存到 Stage 7 自己的 cache。不混用 S4_MAIN cache 或 S4_BENCH 的 fp16 token。
   - 每個 ID 記錄 token 來源、影像雜湊與 token 雜湊。S4_BENCH meta 中有影像雜湊的 ID，必須逐一相符，不符就停止。
   - 所有 encode 記入 ledger；預計約 27–30 個序列小時，分散到共享 GPU 名額執行。
2. **B0 端到端 parity（審查 S2、M1；取代 §6 第 1 點）**：
   - 用 Stage 7 自己的完整流程（token → 距離 → x30 → readout → 官方指標）重算 B0，與 S4_BENCH 逐序列的 PCW_x30 官方 VUS-PR 比較，容差 1e−6。
   - 數值細節**完全比照 S4_BENCH**，包括 `ceil(0.3·n)` 的浮點精度與型別。所有使用 x30 的元件也套用同一個實作。
   - 先前的 1.1e−16 只驗證了官方指標可重現，不算 B0 parity。
3. **H1 的閘門（審查 M2）**：ACF(m) < .5 的序列，融合後的分數就等於當前組合的分數。准入門檻的量測與選擇判準，都在**全部**訓練折序列上計算（閘門關閉的序列差值為 0）；外折評估使用相同規則。
4. **最終組合的 bootstrap（審查 M3）**：在全池選出最終組合時，選擇判準的 bootstrap seed 為 202712100702（折號 = 0）。
5. **fail-closed（審查 M5）**：
   - 任何序列在任何臂出現 NaN 或官方指標失敗，就在**所有臂**一起排除並計數；不允許靜默丟棄。
   - 排除超過資料池的 2% 時停止，回報主模型。
6. **實作修正**（不改規格）：
   - S1：修正 CUDA 距離函式從查詢子集取參考的錯誤，並為 GPU 路徑加測試；
   - M4：測試要覆蓋正式的 `score_patch_grid` 路徑；
   - M6：補端到端 runner；
   - 審查 §3 的輕度項。
   - 全部完成後，再做一次 Sonnet 接線審查，判定 `READY_TO_RUN` 才執行。

## 修正案 S7-A2（2026-12-10；執行前範圍與失敗處置）
> **出處揭露**：本修正案由實作代理起草，並直接寫入本檔（違反「只有主模型修改預登記」的規則）；主模型逐行審核後**正式採用**。內容只收緊執行條件、未放寬任何判準，且寫於任何 Stage 7 候選元件或 parity 數字出現之前。主模型另修正第 4 點：原文「169 個保存 token12 的 UCR IDs」與其規則不一致（依 S4_BENCH 的保存規則，UCR 且 T ≤ 30,000 只有 121 條；Sonnet 審查 `S7_ENCODE_READINESS.md`），改為只依規則認定，不寫固定數字。
1. **端點 parity cohort**：S7-A1 §2 的端到端檢查只涵蓋 **589 個 lineage-eligible IDs**；11 個排除 ID 不 encode、不進 Stage 7 計算。這取代 §6.1 原先的 600-ID parity 範圍。S4_BENCH 的 PCW_x30 官方表仍須完整涵蓋來源 600 IDs，僅作參照表完整性檢查。
2. **Parity 失敗處置**：任何 eligible ID 的官方指標錯誤、非預期 undefined，或 VUS-PR 絕對差異 `>1e-6`，立即停止該 parity 工作並保留 ledger/checkpoint；回報主模型。不得放寬容差、排除失敗序列或依結果改演算法。只有修正已確認的實作缺陷並重新通過唯讀審查後，才能重算受影響 ID；最後報告仍須列出所有 589 IDs。
3. **固定五序列 pilot**：全量 encode 前，先對以下五個 eligible IDs 做同一條 S4_BENCH float32 encode 路徑與端到端 B0 parity：
   - 最長序列（同長度時取 ID 字典序最前）；
   - ID 字典序最前、且 `T≤30,000` 的 UCR-Archive-2021 序列（涵蓋已存 fp16 token 的診斷）；
   - 依 ID 字典序排列 cohort，在 `round(q·(N−1))`（Python ties-to-even）位置、`q∈{0.25,0.50,0.75}` 依序選取；若已選過，從該位置往後循環取第一個尚未選 ID。若前兩類 ID 重疊而仍未滿五個，從 75% 選取位置之後循環補足至五個。
   五條都須 `≤1e-6`、官方指標狀態正確，且 runtime/disk/slot ledger 正常，才可繼續其餘序列。Pilot 只屬於 589-ID 正式範圍，不另形成可選的 parity cohort。
4. **既存 fp16 token 診斷**：S4_BENCH 依其保存規則（UCR 且 T ≤ 30,000）存有 `token12` 的 IDs；對其中屬於 589-ID eligible cohort 的每個 ID，重新 encode 的 float32 P token cast 成 fp16 後必須與既存 token **逐元素完全相等**。lineage-excluded IDs 不 encode、不做此 Stage 7 診斷。eligible ID 缺少 token12 或任何元素不同即停止並回報；不以影像雜湊一致取代此診斷。
5. **受限執行**：沿用 `STAGE7_BRIEF.md` 的 `kuo` 規則：fraction `0.08`、`free -g` available 至少 20 GiB、最多六個 GPU 程序、每個 canonical shared slot 最長一小時；vLLM 存在時不啟動。每個 forward batch 都要記錄 `n_forward`、GPU 秒、device、code SHA 與輸入 SHA。

## 修正案 S7-A3：串流計算取代 token cache（2026-12-10；主模型撰寫；尚無任何 Stage 7 數字）
- **原因**：全池 float32 token cache 約需 459 GiB，kuo 可用 453 GiB（資源守衛正確擋下）。token cache 只是實作手段，不是科學要求。
- **新做法**（取代 S7-A1 第 1 點「存到 Stage 7 自己的 cache」）：
  - 每條序列用 S4_BENCH 的 encoder encode **一次**；token 仍在記憶體時，一次計算**全部預登記的臂**：B0、R1a、R1b-x30、R1b-k3、R2、T7（含 R 與 T7 的組合，T7 依規則在池化後重新估計 PCW），以及 §7 的敏感度設定。
  - 只保存逐序列的**點分數**（float32，與 S4 存檔一致）、grid 雜湊、token 雜湊與影像雜湊；然後丟棄 token。
  - H1、H2 與融合在分數層計算，不需要 token。
- **不變的部分**：
  - S7-A2 的 5 條序列 pilot 與 fail-stop 規則不變；
  - fp16 token 診斷在記憶體中進行；
  - manifest 為準的參考集合不變。
- **限制**：在 Stage 7 第一階段的評估授權（外部審查 R10 之後）之前，**只能計算 B0 的官方指標（parity 用）**；其他臂只存點分數，不計算、不讀取任何指標。
- **代價**：若之後需要新的、依賴 token 的元件，就必須重新 encode。

## 修正案 S7-A4（2026-12-10；依 R10 S7-2～S7-9；尚無任何候選元件的指標，只有 B0 parity 用的指標）
1. **共同比較母體（R10 S7-2）**：
   - 11 個被 lineage 排除的 ID 中，有 7 條屬於 Eva，所以新組合最多只能評 **Eva 343**。
   - §5 的官方基準表改為：lineage-eligible 的 **Eva 343**，並取**所有比較臂的共同有效集合**；舊的 Eva 350 表只作歷史參照，不與 343 直接相減或排名。
   - 表格 helper 必須先固定共同母體，任何臂缺值就整條共同排除，並計數。
2. **runner 接線（R10 S7-3）**：解除評估鎖之前，必須以端到端測試驗證以下流程：point-score store loader → 共同失敗 mask → 五折選擇 → OOF → 全池 final → Eva 343 表。測試至少包括：
   - (a) 改動某個外折的標籤，不改變該折選出的組合，只改變它的評分；
   - (b) H1 閘門關閉時的 no-op：融合後就是當前組合，不得把儲存的 B0 分數當成專家再融合一次；
   - (c) 主要候選白名單（§2 的 R1a、R1b-x30、R1b-k3、R2、T7、H1、H2）與 §7 的敏感度臂分開，338 個儲存臂不得成為選擇空間；
   - (d) NaN 或空集合在判定前 fail-closed（`classify_primary_result` 遇到 NaN 必須報錯，不得落入 POSITIVE_SMALL）。
3. **H1 准入政策（R10 S7-4；在任何 H1 數字之前決定）**：
   - 原規則下，只要超過半數序列閘門關閉，H1 就必然無法准入。改為：Pearson 相關中位數只在**閘門開啟的序列**上計算，而且訓練折中至少要有 8 個閘門開啟的來源組；少於 8 組記為「active 不足」，不准入。
   - oracle 缺口、Δ 與分層守衛仍在全部訓練序列上計算（閘門關閉的序列差值為 0）。
4. **描述性交互作用表（R10 S7-5）**：J(R,T) = M(R,T) − M(R,0) − M(0,T) + M(0,0)，涵蓋 5 個 R 水準（含不選）× T7 開關，全體與各分層都報。不進入選擇。
5. **措辭（R10 S7-6、S7-7）**：
   - R1b 稱為「固定的不同時間區塊」，不稱統計獨立，也不說「每個長事件只算一次」。
   - 外折 bootstrap CI 是「固定折與固定選擇下的條件性探索區間」，另報五折的選擇頻率。
   - R1b 的機制探針需要更長的參考支援，W1 素材只有 2 個區塊，必然退回 B0。這件事另行設計，不在 Phase 1。
6. **EDB（R10 S7-9）**：任何 EDB 評分或解封之前，必須完成以下四項，而且都不阻擋 DEV 工作：
   - 稽核器與正式轉換器共用同一個 frozen codebook 與解析核心；
   - Stage 7 專用的外部預登記（受測組合或選擇流程、主要對比、病人等權估計量、最小效果、共同有效段與排除規則）；
   - 最新的非識別 roster；
   - Stage 7 自己的逐檔凍結收據。

## 8. 計算
- **本節舊 token-cache 前提已由 S7-A1 取代**：589 個 eligible IDs 均須重新 encode 成 Stage 7 自有 float32 cache；不可混用 S4_BENCH fp16 或 S4_MAIN token。
- 每個臂約一次全池 kNN；MP 與 HYDRA 在 CPU 上執行。
- 遵守 `stage7/STAGE7_BRIEF.md` 的運算規則。
