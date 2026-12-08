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

## 修正案 A1（2026-12-08T12:34:58Z；回應獨立審查 R5 `stage5/reviews/S5_REVIEW_R5.md`）
**寫入時的資訊狀態（揭露）**：開發篩選已執行並看過（`results/decision.json`、`GROUPED_METHOD_SUMMARY.csv`）：R4−PCW_x30 +.048 [.032,.063]；分層 UCR +.053、MULTI +.053、NONUCR −.003；EGR-v2 單獨 .797 > R4 .791（MULTI .837 vs .811；UCR .450 vs .624）；R4−RAW_k3 +.070；UCR R4−PCW_k3 −.027。外部：INCART 75／MCM 55 的 label-free 準備（encode、grid、零樣本分數）已完成；**EGR-v2／R4 尚未對任何外部序列計分，外部標籤未讀**。以下修正都不改主要對比（R4−PCW_x30）與主要資料（INCART-S）；看過 EGR-v2 > R4 之後**不把主要方法換成 EGR-v2**。

### A1-1 開發篩選的性質（R5 A3）
- 原 5 折 OOF 的路由器以「非巢狀」的 base OOF 訓練：外折 k 的標籤會透過其他折的 base 分數間接影響路由器。因此原篩選結果正式定位為**有偏的開發篩選**，不宣稱是整條管線的乾淨外折表現；效果判斷由外部一次性檢驗承擔。
- 追加**巢狀群組交叉擬合**（描述性，不改已做的 go 決策與外部判準）：每個外折 k，在其餘 4 折內做內層 4 折 OOF（base 只用內層訓練折）→ 以內層 OOF 訓練路由器；外折 k 的 base 分數用既有「排除 k」模型。設定與原篩選完全相同。報告 nested R4−PCW_x30 與原值之差（偏差估計）。
- 同時加做兩個描述性消融（已曝光 DEV，不作驗證）：(a) **舊轉換 vs 保真轉換**：同 A+B、同 fold、同設定，只把專家換回 P2 轉換（R5 A5：分離轉換與資料量的貢獻）；(b) **種子變異**：EGR-v2 與 R4 以 seed 20261209、20261210 各重跑一次 OOF。

### A1-2 訓練目標與「保真」範圍（R5 P4-3；凍結既有實作，不改）
- 已執行並凍結的目標（`agents/S5_P4/s5_p4.py` SHA a03c3c24…）：欄目標 = 該欄 16 點標籤的平均；欄 logit = 該欄 16 個點 logit 的平均；`BCEWithLogits(pos_weight=min(50,(1−p)/p))`，p = 訓練組的組等權欄目標盛行率；逐視窗對 15 欄取平均，再依 P2 的組等權取樣權重加權；重疊視窗在推論時**平均 sigmoid 機率**；末端不足一窗的點由最後一窗覆蓋。
- 轉換維持已篩選的 `clip[1e−4,1−1e−4]`（篩選後改成嚴格單調內縮屬設計變更，不做）。「保真」的主張**限定為**「one-hot 閘門下 lab VUS-PR 完全一致」。另做 label-free 描述檢查（全部 523 DEV 與所有外部序列）：one-hot 輸出與 lab readout 的 Spearman、因 clip 造成新增 ties 的點比例、常數序列計數。

### A1-3 外部主要判準（R5 P4-4、P4-5、A8；取代原「SUPPORTED／WEAK_SUPPORT／NEGATIVE」）
- 指標：lab VUS-PR（vendored TSB-AD v1.5 `RangeAUC_volume_opt`，sw=100），範圍＝每筆記錄前 40,000 點全段（無 train/test 切分）。逐記錄計分 → 病人內平均 → 病人等權 paired bootstrap 10,000（seed 202712080402）。
- 判定（R4−PCW_x30，INCART-S）：CI 下界 > 0 且點估計 ≥ +.03 → **SUPPORTED**；CI 下界 > 0 但點估計 < +.03 → **POSITIVE_SMALL**；CI 跨 0 → **INCONCLUSIVE**；CI 上界 < 0 → **HARMFUL**。取消 WEAK_SUPPORT。
- 可定義性：前 40,000 點內無正例或無負例的記錄，排除並計數（所有方法同時排除）。**共同有效集合**：任何凍結方法在某筆記錄的分數缺漏或非有限 → 評估 fail-closed 停止並回報，不得靜默丟棄。
- 必報：每位病人的差值、leave-one-patient-out 範圍、R4 對每筆的選擇（label-free，在凍結時記錄）。次要指標：AP（sklearn `average_precision_score`）。**不報告 INCART-S 的操作點／FAR**：前 60 秒已知含異常，沒有合法的無標註正常校準段；本驗證只檢驗排序。
- 適用範圍（事前限定）：INCART-S 是「每筆記錄首 60 秒含 AAMI 異常拍、且從未評分的病人」這個條件母體上的病人外測（單一 ECG 資料庫、15 人）；不檢驗 P3 的 NONUCR 退步，也不是新 domain。

### A1-4 預先列出的次要對比（R5 A9；全部來自凍結分數，不改判定）
INCART-S 與 MCM 上：R4−EGR-v2（路由增量）、R4−PCW_k3、EGR-v2−PCW_x30、R4−RAW_k3、R4−FIXED，以及新增固定融合 **FUSE**（序列內 EGR-v2 與 PCW_k3 的百分位秩各半平均；無參數、無標籤）的 R4−FUSE。FUSE 也在 DEV 合併 OOF 上報告（描述性、事後新增）。

### A1-5 凍結與解封流程（R5 P4-1、P4-2）
- **凍結收據**（JSON、固定 schema）：記錄 × 方法的精確全集（INCART 75 × {R4, EGR-v2, PCW_x30, PCW_k3, RAW_k3, RAW_x30, FIXED, FUSE}；MCM 55 × 同一組），每個分數檔的 SHA-256、長度、有限性、patient／domain；EGR-v2 checkpoint、R4 路由器、全部程式（s5_p4、lab、renderer、評估器）、cohort 清單、解封 roster 的 SHA。收據 **commit 並推送到 GitHub 之後**才可解封（以 GitHub 的時間當第三方時間戳）。
- **解封工具**必須：解析收據並逐檔重算分數 SHA、驗證 record×method 全集；roster 為兩欄 `record_id,cohort`，由 `incart_s5_cohorts_v1.csv` 導出並 commit；解封時重驗 S＝34 筆／15 人、P＝16 筆、S 與其他群病人互斥。**解封範圍＝S＋P**（兩者都已登記；判定只用 S）。評估器在讀標籤前再驗一次收據。
- **標籤轉換一致性**：新的 annotation→mask 轉換必須在 Stage 4 已解封的全部 25 筆記錄上，與既有標籤的前 40,000 點逐點一致；另用合成 annotation 測試邊界與未知符號。不得以 NPZ 自我 roundtrip 代替。
