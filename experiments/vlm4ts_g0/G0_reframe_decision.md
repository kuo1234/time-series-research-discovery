# VLM4TS G0：研究問題重評與暫停決策

> **歷史決策保留／後續範圍修正：** 本文件當時提出的 `PARK VLM4TS`，僅適用於 **Issue #9 既有單通道 screening 漏檢 → 簡單數值候選補回** 的未通過研究路線，**不是對多通道雙階段候選加可驗證關係解釋整體研究的最終否定**。依後續自審，新的有條件研究方向與嚴格 STOP 規則改見 [G0_multivariate_dual_stage_reframe.md](G0_multivariate_dual_stage_reframe.md)。既有 v3/v4 唯一 gate 仍為 `G0_PROTOCOL_INVALID`，不能拿新方向修改舊結果。此注記保留原文與原本決策時間語境。

依 [PR #11 最新審查](https://github.com/kuo1234/time-series-research-discovery/pull/11#pullrequestreview-5616677970)，本文件只做一個研究設計決策。沒有建立 v5 程式或 seeds，沒有執行新 CPU/GPU 實驗、VLM API 或 G1。現有唯一 gate 仍是 `G0_PROTOCOL_INVALID`；v4 preflight STOP 已被接受。

## 要檢驗的貢獻是什麼

「逐通道視覺編碼器不能直接觀察跨通道依賴」是模型輸入結構的事實；「在前面加 lagged residual 會多找到候選」若成立，也只是數值偵測器的貢獻。兩者都不足以構成 VLM4TS 的方法論文。

真正值得投入 VLM4TS 的假說須是：**在相同、固定數量的候選與相同可見數值證據下，VLM4TS 的長視野視覺／語義驗證能辨別「正常的關係變化」與需要處置的關係異常，並優於一個強 numeric-only 驗證器。** 這會改進 VLM4TS 的第二階段 verification decision，而非僅替第一階段接上相關係數警報。可預想的單一改動是讓 verification 接受對齊的多通道上下文與關係候選，輸出是否確認、受影響通道及可核對理由；但此改動目前沒有 G0 證據，也沒有被授權實作。

因此本輪**建議 `PARK VLM4TS` 作為論文主線**。保留上述 VLM 專屬假說作為將來需要新資料與 G1 對照時才可能重啟的條件；現階段不能因原方法輸入是單通道、或 plain regression residual 有訊號，就推進 VLM 實驗。這是研究資源的暫停判斷，不改 Issue #9 或 Draft PR #11 的歷史狀態。

## 唯一保留的未來資料設計（尚未實作）

若有人重新提出此方向，僅考慮**長事件 core + 獨立正常 donor segment + 同通道 splice sham**。訓練與校準保持時間順序；donor 由預先固定的資料索引規則自正常前綴抽取，不依 test label、模型分數或肉眼挑選。用另一段正常資料替換預定通道的長 core，嘗試製造關係破壞；對照組對同一通道做相同邊界處理、但以原序列片段重插或等價的零關係變更方式形成 splice sham。這種 sham 只控制 splice 操作本身，**不能保證與 donor 替換有相同的局部單通道分布**。因此還需比較 donor→recipient 的局部單通道 score/feature 變化，與正常→正常 donor 的自然變異分布；不要求每張 224 點圖像的 realized mean/std/PSD 完全相等。事件與 splice sham 的位置、長度、donor 規則和停止門檻必須在新實驗前固定。

此設計能檢查候選對跨通道關係破壞是否比對正常 donor/splice 更敏感；它**不能保證每個局部視窗都沒有單通道差異**，也不能單靠偵測召回證明 VLM 的語義判斷有價值。有限樣本、工作模式變化與 donor mismatch 都可能形成單通道線索。若正常 donor 的局部分數分布與關係破壞樣本無法區分，或 univariate baseline 同樣找到事件，便不能宣稱 relation-only 優勢。

## 若未來重啟，最低限度的對照與停止條件

- **候選階段：** 固定同一 image/window grid、同一 train/calibration 資訊範圍與候選預算。對照官方逐通道 ViT4TS 原生 intervals（獨立描述）、同預算 B0 wrapper、簡單單通道預測/重建殘差、lagged linear residual/Mahalanobis、shuffled-relation 控制，以及各方法同數量的候選。記錄每個事件的新增與失去、正常段與 splice sham 的 false proposals、首候選延遲和推論成本；不得用 test labels 選門檻。
- **驗證階段：** 對**完全相同的一組候選**比較 (1) numeric-only verification（關係殘差、長視野趨勢/週期特徵與校準置信度）、(2) VLM4TS 固定 prompt/model 的單通道圖驗證、(3) 對齊多通道圖驗證。公平報事件 precision/recall、誤報、定位、通道歸因、拒答率、latency/token/API 成本，並以人工可核對的理由一致性評估。VLM 不得從 oracle 候選獲得 numeric-only 方法沒有的資訊。
- **停止：** 只要 numeric-only verifier 在同候選、同長視野資訊及相同誤報預算下達到或超過 VLM 的事件品質，或 VLM 增益只靠更多候選／oracle 關係資料／事後 prompt 選擇，判為**沒有 compelling VLM-specific increment**。若兩者都有高誤報，不能用單一 recall 上升挽救題目。

若 reviewer 日後另行允許**一次全新官方第一階段 smoke**，上限設定為一條固定 condition × 3 通道 × 每通道 1 次 ViT4TS inference，約 3 個 stage-one calls；依先前遠端條件預算最多 **5 分鐘 GPU wall time**。這只是供審查的資源上限，不是執行授權；不含付費 VLM API。任何 G1 的 VLM 驗證成本須另案估算與批准。

## 既有結果的證據標籤

[preflight_v4_results.json](preflight_v4_results.json) 的舊 `valid: true` 只表示**全事件**排序值、PSD、指定 lag correlation 與其他通道不變量通過；不能解讀為歸因有效或可執行確認性推論。v4 局部 224 點 mean/std/FFT-power 的非零變化是**有限窗單通道訊號可能存在**的警訊，並不等於已證明單通道偵測器能找出它們。原報告的 FFT-power 平均差 `84.44` 沒有正規化，不能單獨比較大小或當效果量。依 reviewer 決定，既有 v4 僅支持 STOP，不支持 ViT4TS 正面或負面效果。
