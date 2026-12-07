# PREREG S5-P1：真實標註監督的時間欄事件證據讀出（ViT4TS 局部證據 → 時間分數）

寫於任何 S5-P1 數字之前（2026-12-08）。依據：S5_IDEA_A（CATE 的「凍結 token＋欄 head」消融）、S5_IDEA_B（ERMH）、S5_HIST（Q1、可訓練方案逐項審視）、S5_LIT（VisualAD-lite）。共用規則：`stage5/STAGE5_BRIEF.md`。

## 問題與機制假說
Stage 4 的分數都是「固定規則」把 patch 證據轉成時間分數（kNN 統計量＋固定 readout）。四路獨立分析收斂到：**瓶頸之一是局部證據如何變成時間分數，固定規則無法同時處理尖峰、細微形態與長事件**（E20、S4_WHY：最佳統計量依事件長度而變）。過去的可訓練方案失敗於特定目標與監督（正常重建、合成監督、重疊 view 的 InfoNCE），從未用**真實事件標註、來源組外測**訓練局部證據讀出器。
【假說】以 DEV-A 真實點標註、按來源組外測訓練的時間欄讀出器，可在不更動 CLIP 的情況下勝過最佳零樣本 ViT4TS 設定，而且收益可歸因於（a）監督讀出本身、（b）時間情境、（c）自參照 novelty 證據作為輸入。

## 資料
- 樣本：E20／E21 清單中 DEV-A 的 289 條／222 組（layer-12 token 已快取於 `~/core2612/S4_MAIN/lab_remote/cache`，E21-A1 的 RAW／PCW × k3／x30 逐視窗 grid 已存於 `e21a_out/grids/`）。此清單含標籤相依選樣（多事件 ≥3 事件），已在 Stage 4 曝光，pilot 只作探索性篩選。
- 外層 5 折：依 `stage5/agents/S5_DATA/dev_a_kfold_groups_v1.csv` 的 group→fold；同一組永不跨折。DEV-B、INCART、MCM、Stage 1 CONFIRM 一律不碰。
- 監督：DEV-A 原始逐點標籤（含 UCR 與 TSB-AD-U）；主分析用全部 DEV-A 訓練組。敏感度：訓練時排除 UCR 組（UCR 部分異常為人工植入；只改訓練集，評估不變）。
- 目標：每個 240 點視窗的 15 個時間欄（欄 j 對應原始點 s+16j … s+16j+15），soft target＝該欄異常點比例。

## 模型（全部只訓練新增模組；CLIP 不動；不做超參數搜尋，以下設定即凍結）
共同輸入：每視窗 layer-12 token [225, 896]，排成 15 列（y）× 15 欄（時間）。
- **M1 欄 head（凍結 token 基線）**：每欄對 15 個 y-patch 取平均 → LayerNorm → MLP 896→128→1。
- **M2 token 讀出（VisualAD-lite）**：每欄以一個可學習 query 對 15 個 y-patch 做 attention pooling → 與可學習 normal／anomaly 兩個向量的 cosine 差 ×溫度（可學）→ 欄 logit。
- **M3 時間情境（ERMH-lite）**：M1 的欄特徵（投影到 128 維）＋可學習欄位置嵌入 → 2 層、4 頭 Transformer encoder（視窗內 15 欄）→ 每欄 logit。
- **M4 證據融合**：M3 的輸入再串接 8 個 novelty 特徵（E21-A1 的 RAW_k3、RAW_x30、PCW_k3、PCW_x30 grid，每欄的 y 平均與 y 最大值；每條序列先做 rank 標準化到 [0,1]）。
- 推論：每欄 logit 經 sigmoid、展開到 16 點、跨重疊視窗平均（與 Stage 4 stitch 相同）。
- 訓練：AdamW lr 1e−3、weight decay 1e−2、10 epochs、batch 256 視窗；每 epoch 每個訓練組最多抽 256 視窗（組等權）；soft-BCE，pos_weight＝訓練折的負／正欄比例（上限 50）；seed 20261208；每折各訓練一次。早停：不用（固定 10 epochs）。

## 對照（零訓練，lab 契約）
SELF RAW_k3（OEWK anchor）、RAW_x30、PCW_k3、PCW_x30（E21 確認的最佳固定臂），取自 E21-A1 的同一批 grid、同一 readout／stitch。

## 評估
- 每條序列 OOF 全長點分數 → lab VUS-PR（sw=100）、AUC-PR。組級 paired bootstrap 10,000（seed 202712080101）。分層：UCR／MULTI／NONUCR。
- **主要對比（篩選用）**：M4 − PCW_x30（全體）。
- **機制對比（事前寫下方向）**：M1 − PCW_x30（監督讀出本身是否已勝過零樣本）；M3 − M1（時間情境）；M2 − M1（token 讀出）；M4 − M3（自參照 novelty 作為證據是否仍有用）。
- 守衛（S5_HIST）：分層不得有 CI 上界 < 0 的大幅傷害；另報 UCR／MULTI 的弱事件與長事件分層（依 manifest 事件長度中位數分兩半）；操作點（正常前綴 q99.5 校準的 event recall、point FAR）作為次要。
- **篩選判準**：主要對比點估計 ≥ +.03 且 CI 下界 > 0，且沒有分層顯著傷害 → 進入 S5-P2（DEV-B 一次性開發驗證＋CATE／內部 attention 版本）；點估計 > 0 但未達 → 只保留機制分析，不升級；≤ 0 → 停止此讀出路線，報告負結果，不用改 loss／epoch／閾值在同一 OOF 上挽救。

## 計算
kuo；token 從快取讀取（0 新 encode）；訓練在共用 GPU 名額（gpu_slot4／5，每次 ≤ 1 小時、memory fraction 0.08）；VUS 用 spawn worker pool。每折的訓練步數、GPU 秒、參數量記 ledger。

## 修正案 A1（2026-12-07T18:10:27Z；S5_P1 在 parity 檢查停下，尚無任何 smoke／訓練／OOF 數字）
- 原因：E21-A1 的 grid 以 float16 儲存，而 `e21a_out/rows` 的指標由量化前的 float32 grid 計算；以 float16 grid 重算 readout 與 rows 比較，1,156 組中 578 組差 > 1e−6，最大 .0234。原檢查的容差 1e−6 是主模型寫錯（沒考慮儲存精度），不是實作錯誤。
- 新檢查（取代原第 (3) 項）：(3a) **管線一致性**——依固定規則（`e20_list.csv` 依名稱排序後每 29 條取 1 條，共 10 條）從快取 token 以 float32 重跑 E21-A1 的同一路徑（`e20_equal_count.dist_stats`、PCW、R≤400、lab.readout），與 rows 比較，容差 1e−4；不通過就停。(3b) **儲存精度影響**——float16 grid 重算值與 rows 的差異全量報告（中位數、最大值、各臂），不作門檻。
- 主分析：零訓練對照（RAW_k3、RAW_x30、PCW_k3、PCW_x30）與 M4 的 novelty 輸入**一律使用同一批 float16 grid**，所有比較內部一致；報告中註明這些對照值與 E21 rows 的差異（3b）。其餘設定與判準完全不變。
