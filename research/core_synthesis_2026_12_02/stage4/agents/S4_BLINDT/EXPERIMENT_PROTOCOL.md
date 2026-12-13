# DEV-A 探索試驗規格

## 邊界與抽樣

- 僅使用 DEV-A 的 TSB-AD-U、UCR-Archive-2021；不讀取 DEV-B、確認集、其他代理輸出或研究報告。
- 先以 `inspect_dev_a.py` 對 27 條 TSB-AD-U、16 條 UCR 序列做來源群組分層隨機波形盤點。圖上的紅色區段是原始異常標註、橘線是 `train_end`；圖只用於形態觀察，不用於方法打分或調參。
- 實驗選集由 `select_dev_a.py` 固定 seed `20261206`，只讀 manifest：
  - UCR：每個符合 `T<=50,000` 的 DEV-A group 取一條代表序列，共 17 groups。
  - TSB-AD-U：先按 `group_family` 隨機取一個合格 group，再以隨機化的 family round-robin 補到 15,000 個視窗預算；每 group `T<=50,000` 且不超過 1,000 views。共 62 groups、14,997 views。
  - 排除重複 `group_id` 後總計 79 groups、79 條序列。每條 view 數為 `max(0, floor((T-240)/60)+1)`，共 21,275 次 encoder forward，低於 40,000 配額。
- 選集 CSV `selected_dev_a.csv` 保存每列 ID、來源、group、長度、view 數與選取原因；重播前應確認只有 DEV-A 且 `group_id` 唯一。

## 波形觀察與可否證預測

檢視分層隨機波形後，看到標註涵蓋局部尖峰／衝擊、短時 burst／不規則脈衝、週期內振幅或相位變化、較長狀態／頻率切換等不同尺度；也有全域波形上不明顯的標註。以下預測在比較分數前固定：

1. **Multiwindow innovation（CPU 新法）**：取寬度 5、17、65、257 的置中局部中位數殘差 `log(1+|x-median_w(x)|/sigma_w)`，其中 `sigma_w` 只由 `train_end` 前綴的殘差 robust scale 決定，跨尺度取最大值。它是零樣本、自參照分數，測試時可用全序列局部鄰域。預測：短衝擊／burst 應勝過單一差分或單尺度局部分數；長狀態轉換或週期改變可能被寬尺度基線吸收。
2. **Prefix phase residual（CPU 新法）**：只用正常前綴估週期（TSB-AD `find_length_rank`）、線性趨勢與相位中位數模板；以訓練殘差 robust scale 正規化未來預測殘差。預測：穩定週期上的相位／振幅改變應比局部新穎性更敏感；週期估錯、週期不穩或訓練週期不足會失效。若週期不可用，該序列記為 unavailable，不以標註補救；該列不進入該方法的指標與 fusion。既有 archive 內的零值 placeholder 由 evaluator 忽略，不視為 detector score。
3. **Rank-2 fusion（探索性第三法）**：對可用的兩個最高 pointwise empirical percentile 取平均，候選輸入為前兩法、Matrix Profile、Sub-PCA、OEWK。完全不看標籤，但用整段分數分布，屬 transductive 排序分數；不是線上 p-value，也不具 prefix-only 校準保證。預測：若前兩法與既有 detector 互補，群組平均可改善；否則不應勝過最強單法。

## 比較器與評估

- **ViT4TS**：同一次 240×240 view encoding 供各臂共用；M0 ORIG、上游 harmonic 修正 FIXED（主要 anchor）、P-only 診斷，以及每個參考 view 對 patch 做跨位置 cosine 最近距離、取不重疊參考中的第 3 近鄰的 OEWK。每條序列 `n_views<=768` 時用全參考；較長的兩條固定均勻抽 128 refs，metadata 保存 ref IDs。
- **CPU 比較器**：多尺度 discord Matrix Profile、train-prefix AB-join、TSB-AD Sub-PCA、POLY、IForest、NUM_knn1_m4、level deviation、DIFF。KShapeAD 曾在第一條長序列（T=38,774）耗時逾 10 分鐘且 RAM 約 4.4 GiB、未產生分數；為遵守 8 GiB 單程序限制及快速試測，本輪停止該執行並不納入 KShapeAD。Sub-KNN 亦未納入。
- **主要指標**：TSB-AD `get_metrics` 官方 VUS-PR（sliding window 由 TSB-AD `find_length_rank` 決定）；另報官方 AUC-PR、test-only VUS-PR/AUC-PR、UCR 單事件序列 top-1 ±100 點命中。
- **合法操作點**：各序列只以 `train_end` 前綴分數的 99.5 百分位定門檻，要求至少兩個完整的 240/60 train windows；報測試段 event recall（±8 點）、point FAR、false episodes/1,000 點。此操作點不代表 rank-2 fusion 可在線上取得 prefix-only score。
- 統計先按 `group_id` 聚合；本試驗每個 group 僅一條序列。另輸出來源家族摘要及逐序列結果。所有結果是 DEV-A 探索結果，不是獨立確認集或泛化證據。

## 重播與資源

遠端腳本、固定選集、輸入／輸出 hash、套件版本及逐序列分數 metadata 均放在 `~/core2612/S4_BLINDT/`；逐點分數不回傳本機。ViT 執行器每次啟動前檢查 forward 配額、可用記憶體、896 維架構及 pinned checkpoint SHA-256。必須先取得 `~/core2612/S4_LEDGER/gpu_slot4.lock`；成功或失敗均寫遠端 ledger，完成後立即釋放鎖，並把 ledger 複製追加到本機 Stage 4 ledger。

### 執行路徑補充（2026-12-06）

- 遠端 CUDA preflight 因可用記憶體低於 10 GiB，在任何 encoder forward 前退出；故這次沒有遠端 GPU forward，也沒有取得 slot4 lock。
- ViT4TS anchor 改由本機 Apple MPS 執行，使用同一 pinned 上游 commit／checkpoint；DEV-A 原始序列以 label-free 方式讀取，score archive 與 ledger 經 SSH 寫入代理專屬遠端目錄。本地 MPS 不適用遠端 CUDA lock。
- MPS 不支援 upstream harmonic aggregation 使用的 float64；僅將該 harmonic double-precision 累加移至 CPU，結果再回傳 MPS float32。其餘 patch-token 與 memory scoring 仍在 MPS 執行。
- 正式指標使用 TSB-AD `get_metrics(version="opt_mem")` 與 `generate_curve(..., version="opt_mem")`；在固定 seed 的短 parity fixture 上，與預設 `opt` 的全部共同比標量完全相等。此路徑快取相同 250 個 threshold masks，不更改 VUS-PR 公式或 threshold 數。
