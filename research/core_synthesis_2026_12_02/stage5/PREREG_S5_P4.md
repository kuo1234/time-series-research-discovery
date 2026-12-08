# PREREG S5-P4：保真專家的證據閘控讀出＋序列路由，外部驗證於 INCART 封存病人

寫於任何 P4 數字之前（2026-12-08）。Owner 選擇「修專家＋INCART／MCM 驗證」。依據：S5-P1～P3（`stage5/STAGE5_LOG.md`）。共用規則：`stage5/STAGE5_BRIEF.md`。

## 動機
- S5-P3 的路由器 R（逐序列在 M5 與 PCW_k3 間選擇）在 DEV-B 一次性驗證全體 +.084、MULTI +.108、UCR +.030，但 NONUCR −.052（守衛 −.05）→ FAIL。
- P3 的預登記診斷 D1 找出可修正缺陷：P2 的專家轉換（欄 y 最大值＋序列內 rank）使 4 個 novelty 專家的 VUS-PR 比 lab readout 低 .07–.12。閘控模型拿到的自參照證據本身已經打折。
- P4 只改兩件事：(1) **保真專家**；(2) **以 DEV-A＋DEV-B 合併訓練**（UCR 組數 18→31）。其餘沿用 P2 的 M5 與 P3 的路由器。DEV-B 已在 P3 用過，不能再當驗證。

## 保真專家（取代 P2 的專家轉換）
- 每個 novelty 專家 e ∈ {RAW_k3, RAW_x30, PCW_k3, PCW_x30}：取 E21-A1 的 float16 grid 經 **lab.readout** 得到整條序列的點分數 s_e(t)，序列內 min-max 到 [0,1]，clip 到 [1e−4, 1−1e−4]，z_e(t) = logit。
- 外觀專家：P2 的 M3 架構，欄 logit 展開到該欄的 16 個點。
- 閘門：同 P2（輸入：欄 M3 中間特徵、8 個 novelty 欄特徵、序列脈絡 c_s），每欄 5 維 softmax，展開到 16 點。
- 每視窗每點輸出 sigmoid(Σ_e g_e(t)·z_e(t))，跨重疊視窗平均。
- **保真檢查（看任何 OOF 指標前）**：閘門固定為 one-hot 時，各專家單獨的 VUS-PR 必須與 lab readout VUS-PR 一致（依固定規則抽 10 條，容差 1e−6）；不通過就停。

## 訓練與開發篩選（適應性，已曝光資料）
- 資料：E21 清單 523 條（DEV-A 289＋DEV-B 234），391 個來源組；DEV-A 沿用 S5_DATA 的 fold；DEV-B 組的 fold = (sha256(group_id|S5P4|20261208) 前 8 位十六進位 mod 5) + 1。
- 模型 EGR-v2：設定沿用 P2 的 M5（組等權取樣，不做型態平衡；AdamW lr 1e−3、wd 1e−2、10 epochs、batch 256、每組每 epoch ≤256 視窗、seed 20261208、soft-BCE、pos_weight 上限 50）。
- 路由器 R4：P3 的 21 個 label-free 特徵與 L2 邏輯迴歸（C=1.0、balanced、組等權樣本權重），在 EGR-v2 與 PCW_k3 之間選擇；fold k 只用其他折的 OOF 訓練。
- 開發篩選（合併 OOF，組級 bootstrap 10,000，seed 202712080401）：**R4 − PCW_x30** 點估計 ≥ +.03、CI 下界 > 0，且 UCR、MULTI、NONUCR 三分層點估計 ≥ −.05 → 進入外部驗證；否則停止（**不碰外部標籤**）。另報 EGR-v2 單獨、R4 − RAW_k3、R4 − PCW_k3（UCR）。

## 外部驗證（只在開發篩選通過後；一次性）
- **主要資料 INCART-S**：INCART（PhysioNet v1.0.0）lead II 中，**所有記錄都從未在 Stage 4 評估過的 15 位病人**的 34 筆記錄（標籤至今封存；唯一已知資訊是「前 60 秒含異常」——Stage 4 據此排除它們）。訊號取 Stage 4 已凍結的 `numeric_npz`（前 300 秒、257 Hz）；為對齊 DEV 的 ECG 契約，套用相同的 label-free 裁切：**前 40,000 點**。標籤：Stage 4 凍結協定（AAMI S/V/F/Q 拍區間為正類，protocol sha 9eef3d17…），由 S4_DATA 的保管腳本在凍結後解封。前 40,000 點無正例的記錄依指標可定義性排除並計數。統計單位：病人。
- **次要（已曝光，只報告）**：MCM（50 條有正標籤／8 domain；group = domain）；INCART-E（Stage 4 已評估的 12 筆／10 病人）；INCART-P（部分曝光病人的 16 筆封存記錄，病人已曝光）。
- 流程：(1) label-free 準備：encode（新 forward，記 ledger）、E21 式 grid（RAW／PCW × k3／x30，R ≤ 400）、零樣本對照；(2) 以全部 523 條重訓 EGR-v2 一次、以合併 OOF 訓練最終 R4，凍結 checkpoint／路由器／程式 SHA；(3) 套用、凍結分數並核驗 checksum；(4) 才解封標籤並評估一次。
- **主要外部判準（INCART-S，病人級 paired bootstrap 10,000，seed 202712080402）**：R4 − PCW_x30：CI 下界 > 0 → SUPPORTED；點估計 > 0 → WEAK_SUPPORT；否則 NEGATIVE。另報 R4 − RAW_k3（OEWK）、EGR-v2 − PCW_x30。次要資料只描述，不改判定。
- 限制（事前揭露）：INCART-S 只有 15 個病人，功效有限；INCART 病人與 DEV 中 ECG 來源（MITDB／SVDB／LTDB）的互斥未能證明；INCART-S 是「前 60 秒含異常」的記錄，異常負荷可能偏高；P1～P3 已在 DEV-A／DEV-B 上適應性開發，P4 的開發篩選不是確認。

## 澄清 C1（2026-12-08T06:55:49Z；S5_P4 在保真檢查前提問，尚無任何 P4 數字）
保真檢查的 10 條序列：把 `stage4/agents/S4_MAIN/e21_list.csv` 的 523 條依 `name` 字典序排序，取位置 0、52、104、156、208、260、312、364、416、468（0-based，每隔 52 條取 1 條）。每條檢查 4 個 novelty 專家（one-hot 閘門）與 lab readout 的 VUS-PR，共 40 項，容差 1e−6。

## 澄清 C2（2026-12-08T11:29:16Z；開發篩選已 PASS，外部標籤未讀，尚無任何外部分數）
MCM（次要、已曝光）的範圍以 metadata 定義，不用標籤篩選：
- **準備範圍**：`~/core2612/S4_DATA/confirm_v1/unsealed_mcm/mcm_domain_map.csv` 的全部 60 筆／9 domain。`point_count` < 240 的序列無法形成視窗，記為 `ineligible_short`、不計分。所有臂都依 E22 的規則處理無有效參考的 query 視窗（不參與 stitch、不填 0）；若整條序列沒有任何有效 query，記為 `no_valid_reference`、不計分。
- **評估範圍**：在分數凍結後讀標籤時，才依指標可定義性排除沒有任何正例的序列（與 INCART 相同），並報告各排除類別的筆數。Stage 4 的「50 筆／8 domain」只是當時依標籤得到的結果，不作為 P4 的事前清單。統計單位：domain。
- INCART 各子集照 `stage5/incart_s5_cohorts_v1.csv`；INCART-E 與 INCART-P 同樣在評估時依可定義性排除沒有正例者。
