# PREREG S5-P3：UCR 缺口的診斷與監督式序列級路由（CPU；寫於任何 P3 數字之前，2026-12-08）

依據：S5-P1、S5-P2 結果（`stage5/STAGE5_LOG.md`）。兩者在 MULTI 有大幅增益（M5 − PCW_x30 MULTI 短事件約 +.11），但 UCR 仍明顯低於零樣本 PCW_k3（.661）：P2 的 M5 UCR .491。閘門沒有學會在 UCR 倚重 PCW_k3（權重 .08）。**全部在已看過 P1／P2 OOF 的 DEV-A 上進行，屬適應性探索**；只有通過篩選，才以凍結的設定做 DEV-B 一次性開發驗證。

## D1 專家轉換保真度（不訓練）
對 4 個 novelty 專家，用 P2 的專家轉換（每欄 y 最大值 → 序列內 rank → logit → sigmoid → 展開 16 點 → 跨視窗平均），在 DEV-A 289 條上單獨計算 VUS-PR（等於閘門固定為 one-hot），與同一 grid 經 lab.readout 的零樣本 VUS-PR 比較，分層報告。
- 判讀（事前寫下）：若 PCW_k3 專家單獨的 UCR VUS-PR 比 lab readout 低 ≥ .05，則 P2 的 UCR 缺口至少部分是「專家轉換丟失資訊」造成的，閘控架構的 UCR 上限被壓低。

## D2 序列級選擇的空間（不訓練，oracle 只作上界）
在 P2 的 M5 OOF 與 PCW_k3 之間逐序列取較好者（用標籤，非可部署），報全體與分層的 oracle 缺口。

## D3 監督式序列級路由器（主要）
- 目標：每條序列決定用 **M5**（P2 的 OOF 分數）或 **PCW_k3**（零樣本 lab readout，float16 grid）。
- 特徵（全部 label-free、在推論時可得）：序列長度 T（log）、視窗數；4 個 novelty grid 在整條序列欄位上的 mean／std／skewness（12 維）；M5 分數與 PCW_k3 分數各自的 std、skewness、top-1% 均值／中位數比（6 維）；兩者分數的 Spearman 相關（1 維）。共 21 維，逐特徵在訓練折上標準化。
- 模型：L2 邏輯迴歸（C=1.0，class_weight="balanced"），預測「M5 的 VUS-PR > PCW_k3 的 VUS-PR」；機率 ≥ .5 選 M5，否則選 PCW_k3。
- 訓練與外測：沿用同一個 5 折（group→fold）。fold k 的路由器只用其他 4 折序列的 (特徵, 標籤) 訓練；M5 分數一律使用 P2 的 OOF 分數（每條序列的 M5 分數都來自沒看過該序列的模型）。樣本權重：每條序列權重 = 1 / 其所屬來源組的序列數（組等權）。不做任何超參數搜尋。
- 主要對比（DEV-A 篩選）：**R − PCW_x30**（全體 VUS-PR，組級 paired bootstrap 10,000，seed 202712080301）。另報 R − PCW_k3、R − M5、R − RAW_k3，分層 UCR／MULTI／NONUCR 與事件長度兩半，以及 D2 oracle 缺口的回收比例與路由器 AUROC。
- 篩選判準（大贏小輸，與 P2 相同）：主要對比點估計 ≥ +.03 且 CI 下界 > 0，且 UCR、MULTI、NONUCR 對 PCW_x30 的點估計都 ≥ −.05。

## D4 固定融合對照（不訓練，次要）
每條序列內 M5 與 PCW_k3 點分數各自 rank 標準化後取平均；報同樣的對比，用來判斷「路由」是否優於「固定融合」。

## DEV-B 一次性開發驗證（只在 D3 通過篩選後）
1. 以全部 DEV-A 289 條、P2 的 M5 設定重新訓練一個 M5（seed 20261208），凍結 checkpoint；2. 以 DEV-A 全部 OOF 樣本訓練最終路由器（同設定），凍結；3. 套用到 E21 清單的 DEV-B 234 條（token 與 grid 已快取，0 新 encode），分數凍結後才讀 DEV-B 標籤。判準：R − PCW_x30 的 CI 下界 > 0，且三分層點估計 ≥ −.05；排除 PROTO 4 組（Stage 4 E21 固定的 group ID）的敏感度另報。通過才算開發證據；確認仍需外部資料（目前 CONFIRM_BLOCKED）。
