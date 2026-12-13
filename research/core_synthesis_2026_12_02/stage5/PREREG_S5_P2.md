# PREREG S5-P2：證據閘控讀出（Evidence-Gated Readout, EGR）

寫於任何 S5-P2 數字之前（2026-12-08）。依據：S5-P1 結果（`stage5/STAGE5_LOG.md`）。共用規則：`stage5/STAGE5_BRIEF.md`。

## 動機與聲明
- S5-P1 顯示異常證據有兩種：**外觀型**（由 CLIP token 監督學得、跨來源泛化，MULTI 短事件 M4 − PCW_x30 +.136）與**相對自身正常**（只能由自參照比較取得；UCR 上 token 語意讀出 M1 只有 .126，PCW_k3 .661）。M4 雖有 novelty 輸入，但訓練組 MULTI:UCR = 185:18，網路主要依賴外觀證據，UCR −.173。
- 【假說】讓模型**明確地在「自參照 novelty 專家」與「學習的外觀專家」之間做逐欄閘控**，並平衡訓練中單事件與多事件序列的權重，可以保住 UCR 的自參照優勢、同時保留 MULTI 的外觀增益（大贏小輸）。這同時是 E21（label-free 路由失敗）的監督版本：閘門可讀取序列層級的 novelty 統計來推斷「這條序列需要哪種證據」。
- **適應性聲明**：P2 的設計是在看過 P1 的 DEV-A OOF 結果後提出的，DEV-A 上的 P2 結果屬適應性探索；P2 只有在 **DEV-B 一次性開發驗證**通過後才算有開發證據；確認仍需外部未曝光資料（目前 CONFIRM_BLOCKED）。

## 資料與共同設定
與 S5-P1 相同（DEV-A 289 條／222 組、同 5 折、soft-BCE、AdamW lr 1e−3、wd 1e−2、10 epochs、batch 256、每 epoch 每組最多 256 視窗、seed 20261208、0 新 encode、float16 grid 一致使用）。未列出的設定一律沿用 S5-P1。

## 模型
專家（每視窗每欄一個 logit）：
- 4 個 **novelty 專家**：E21-A1 的 SELF 自參照 grid RAW_k3、RAW_x30、PCW_k3、PCW_x30；每欄取 y 最大值，每條序列內做 rank 標準化到 (0,1)（(rank+0.5)/n），再取 logit。這 4 個專家沒有可學參數。
- 1 個 **外觀專家**：S5-P1 M3 的架構（欄 y 平均 token → 128 → 2 層 4 頭 Transformer → 欄 logit），可學。
- **閘門**：每欄對 5 個專家的 softmax 權重，由小網路產生：輸入＝[該欄 M3 中間特徵（128）、該欄 8 個 novelty 特徵（同 P1 M4）、序列層級脈絡 c_s]；c_s（label-free）＝4 個 novelty grid 在整條序列所有視窗欄位上的 mean、std、skewness（12 維）＋整條序列欄特徵的平均（128→32 投影）。閘門網路：Linear(128+8+44→64)→GELU→Linear(64→5)。
- 輸出：欄 logit = Σ_e g_e · z_e；sigmoid → 展開 16 點 → 跨重疊視窗平均（同 P1）。

變體（4 個；全部事前固定）：
- **M5**：EGR，取樣同 P1（組等權）。
- **M5b**：EGR，**型態平衡取樣**：訓練組依 manifest 的 event_count 分成單事件（=1）與多事件（≥2）兩類，每 epoch 兩類各占 50% 的抽樣權重（類內組等權）。event_count 只用於訓練取樣，推論不需要。
- **M6**：S5-P1 的 M4，改用型態平衡取樣（隔離「平衡」本身的效果）。
- **M4**：沿用 S5-P1 的 OOF 結果（不重訓）。

## 評估
- OOF 全長點分數 → lab VUS-PR（sw=100）、AUC-PR；組級 paired bootstrap 10,000（seed 202712080201）；分層 UCR／MULTI／NONUCR，另報 UCR／MULTI 的事件長度兩半（沿用 P1 的分割）。操作點同 P1。
- **主要（DEV-A 篩選）**：M5b − PCW_x30（全體）。
- **機制對比**：M5 − M4（閘控）；M6 − M4（平衡，無閘控）；M5b − M6（平衡下的閘控）；M5b − M5（平衡，有閘控）。另報 M5b − PCW_k3（UCR）、M5b − RAW_k3（全體，OEWK anchor）。
- **可解釋性**：各分層的平均閘門權重（5 個專家），以及 UCR 上 PCW_k3 專家權重是否高於 MULTI。事前預測：UCR 上 novelty 專家（尤其 PCW_k3）權重較高；MULTI 短事件上外觀專家權重較高。
- **DEV-A 篩選判準（大贏小輸）**：主要對比點估計 ≥ +.03 且 CI 下界 > 0，且 UCR、MULTI、NONUCR 三個分層對 PCW_x30 的點估計都 ≥ −.05 → 進入 DEV-B；否則停止並報告。

## DEV-B 一次性開發驗證（只在 DEV-A 篩選通過後執行）
- 以全部 DEV-A 289 條（不分折）、同設定重新訓練 M5b 一次（seed 20261208），凍結模型 checkpoint 與分數腳本（sha 記錄）後，套用到 E21 清單的 DEV-B 234 條（token 與 grid 皆已快取；0 新 encode），計算全長 VUS-PR。
- 判準：M5b − PCW_x30 的 CI 下界 > 0，且 UCR、MULTI、NONUCR 點估計都 ≥ −.05；排除 PROTO 4 組的敏感度另報。通過才稱為「開發證據」，申請外部確認；不通過即停止，不在 DEV-B 上做任何調整。DEV-B 已曝光，不是確認。

## 澄清 C1（2026-12-08T02:06:48Z；S5_P2 預檢提問，尚無任何 P2 數字）
型態平衡取樣的單位定為 **(全域來源組, 型態)** 配對；型態依每條序列自己的 event_count（=1 單事件、≥2 多事件）判定。DEV-A 289 條中單事件配對 31 個、多事件配對 192 個；混合組 `G520d60c9514c` 的單事件序列與多事件序列分屬兩個配對。每 epoch 兩類各占 50% 抽樣權重；類內各配對等權；配對內只從該型態的序列抽視窗（每配對每 epoch 上限 256 視窗）。fold 分派與統計單位仍是全域來源組（不變）。原文「31 組、193 組」的計數以本澄清為準。
