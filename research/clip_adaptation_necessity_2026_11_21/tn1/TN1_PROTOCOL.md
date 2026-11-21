# TN-1 — 資訊階梯：ViT4TS 的瓶頸在渲染、Patch Embedding、Transformer，還是幾何／計分？（封存協定，執行前推送）

日期：2026-11-21。所屬任務：「Is CLIP Representation Adaptation Necessary?」Gate 1。
性質：**合成 fixture 上的機制診斷（Gate 1）**。不訓練 CLIP、不讀任何真實資料標籤、不動保留種子（7201–7220、8301–8310、8401–8410）。
執行：本機 CPU（`clipts` 環境；ViT-B-16-plus-240 / laion400m_e31，權重 sha256 `8fb26589…`）。

## 0. 已知的理論事實（不需實驗）

* 上游渲染是灰階（R=G=B），patch embedding 對灰階輸入的有效映射是 896×256 線性矩陣，**秩 256、條件數 235**（本機由權重計算）。
  所以 conv1 本身不可能丟失像素資訊；`ln_pre` 只移除每個 token 的平均與尺度（每 token 2 個自由度）。

## 1. Fixture（沿用 PR #78 E-CAUSE 的 `cf_common.py`，未改動；只換新種子）

* 3 個族群（MSEAS、ARSM、QPER）× 種子 9001–9005 ＝ 15 條基底；參考段 2,880 點（全正常）、測試段 2,400 點；值映射到 [0.2, 0.8]、y 軸固定 (0, 1)。
* 渲染：E-CAUSE 的 `draw`（PR #78 已證與上游 `draw_image` 逐像素相同），config A：240 點、1 px/pt、stride 60。
* 事件：E-CAUSE 的 14 類（SPK1/4/16/64 × LO/HI、STK4/16/64、REV4/16/64），每條基底 8 個固定位置；
  另加 4 個**振幅掃描**類 `SPKA_0.5/1/2/4`：1 點尖峰，振幅 0.5、1、2、4 個像素（1 px = 1/240 影像單位），用來量「振幅太小」的渲染極限。
* 單位：token（列 r、欄 c），每欄涵蓋 16 個時間點。

## 2. 量測

**渲染可見性（H1）。** 每個（事件、受影響窗口）配對：異常影像與同位置乾淨影像的相異像素數。`RENDER_VISIBLE_FRAC[k]` = 有 ≥1 個相異像素的配對比例。

**正例／負例（token 層級）。** 正例：類別 k 的受影響窗口中，16×16 像素 patch 與乾淨對應 patch 有任何差異的 token。
負例：乾淨測試窗口中所有含墨（任一像素 < 255）的 token。

**特徵層級。**
`NUM`（該欄 16 個原始值，數值對照）、`PIX`（16×16 墨量 1 − px/255，256 維）、`B0`（`ln_pre` 後、進 block 1 前，再套 `ln_post`）、
`B3`、`B6`、`B9`（block 輸出套 `ln_post`）、`F`（`encode_image` tokens）。另有兩個零訓練幾何變換：`FC`、`B6C`（減去參考庫逐位置平均）。

**(a) 資訊上限：監督線性探針（oracle）。** 每類別、每層級一個 L2 logistic regression（標準化、C = 1、class_weight balanced），
以基底為單位 5-fold GroupKFold，彙整 out-of-fold 預測算 AUROC。**用到合成標籤，只代表「線性可解碼的資訊量」，不是可部署分數。**

**(b) 可部署可分性：normal-only kNN。** 參考庫 = 同一基底參考段的 45 個窗口（全部 225 個 token）。
距離 = 對每個參考窗口取 0.5·(1 − max cos)，再取第 3 小（與 OEWK／E-CAUSE 的 reference-only 規則相同）。
`NUM` 用歐氏距離（同規則）；`PIX` 的空白 patch 以 cos = 0 處理。每類別、每層級算 AUROC。

## 3. 事前判定規則

目標類別 T = {SPK1_LO, SPK1_HI, SPK4_LO, SPK4_HI, STK4, REV4, SPKA_0.5, SPKA_1, SPKA_2, SPKA_4}（1–4 點事件）。

* **R1 渲染極限**（逐類別）：`RENDER_VISIBLE_FRAC < 0.5`，或 probe(PIX) < 0.75 且 probe(NUM) ≥ 0.90 → 該類別記 `RENDERING_LIMIT`。
* **R2 Patch embedding 損失**：probe(B0) < probe(PIX) − 0.05 → `PATCH_EMBED_LOSS`。
* **R3 Transformer 資訊損失**：probe(F) < max(probe(PIX), probe(B0)) − 0.05 → `TRANSFORMER_INFO_LOSS`。
* **R4 幾何／計分瓶頸**：probe(F) ≥ 0.90 且 kNN(F) ≤ probe(F) − 0.10 → `GEOMETRY_OR_SCORING_GAP`。

**Gate 1 總判定（只看 T 中未被 R1 判為渲染極限的類別）：**
* 若 ≥ 半數類別 R3 成立，且 max(kNN(B0), kNN(B3), kNN(B6)) < kNN(F) + 0.05（凍結的較淺層讀出救不回）→ `REPRESENTATION_TRAINING_JUSTIFIED`（只代表可進 Gate 3，不代表方法有效）。
* 若 ≥ 半數類別 R3 成立，但凍結較淺層讀出已救回 → `FROZEN_REPRESENTATION_SUFFICIENT`。
* 若 R3 成立的類別 < 半數，且 R4 成立的類別 ≥ 半數 → `SCORING_OR_GEOMETRY_BOTTLENECK`。
* 若 T 中 ≥ 半數類別 R1 成立 → `RENDERING_INFORMATION_LIMIT`（可與上列並存，分別報告）。
* 其他 → `INSUFFICIENT_EVIDENCE`。

## 4. 不做、不改

不以結果改門檻、層級、探針設定或 kNN 規則；不加類別；任何事後分析標 POST-HOC。
冒煙（1 條基底）只檢查形狀、渲染閘門、parity，不輸出任何 AUROC。

## 5. 已知限制（先寫）

合成 fixture（三族群、固定事件形狀）；reference-only kNN，不是 transductive OEWK、沒有 L/M/P 與縫合；
探針是監督的資訊上限，可能學到注入器形狀（這正是它只當上限的理由）；token 層級評估，不是時間點層級 VUS／AP。

## 6. 實作細節（封存前補充）

* 探針的負例每條基底以固定種子（20261121）抽樣至多 400 個（kNN AUROC 使用全部負例）；正例全取。
* 探針只在正例分布於 ≥ 5 條基底的類別上計算（GroupKFold 5 折需要）。
* 冒煙（seed 9001 的 3 條基底）只輸出渲染閘門、形狀與 token 數，不輸出任何 AUROC。

## Amendment 1（2026-11-21，TECH_STOP 後；附加，上文未改）

第一次完整執行在 Stage A 第 14 條基底（QPER 9004）停止：E-CAUSE `cf_common.base` 的 QPER 抖動以 `N // P + 2` 個節點值配
`np.arange(0, N + P, P)` 的節點，當 N = 5,280 被 P 整除（9004：P = 55）時長度差 1，`np.interp` 報錯。停止時 Stage B 尚未開始，
**沒有計算或看到任何 AUROC**；已完成的 13 條基底的 Stage A 中間結果只在記憶體中，未寫出。
修正（`code/cf_common.py` 一行）：抖動值的個數改為 `len(kn)`。驗證：對 74 條原本可產生的基底（3 族群 × 種子 9001–9005、8101–8110、8201–8210，
扣除 QPER 9004），修正前後的參考段與測試段**逐值完全相同**；QPER 9004 由失敗變為可產生。除此之外協定、門檻、程式均不變，整個 Stage A 重跑。
停止紀錄：`TECH_STOP_run1.log`。
