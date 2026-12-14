# P4-A7 §2｜DEV 來源稽核

【事實】SMD 有跨折檔案逐點吻合同一台機器的公開 test 標籤窗；Exathlon 可由事件邊界區分相近的 trace。OPPORTUNITY 的五批 22 條跨折序列，批內連完整二元標籤都相同，但未取得對應原錄製的索引。

【推論】SMD 有強同機證據，Exathlon 高度支持同次執行跨折；OPPORTUNITY 不能只憑相同標籤確證同受試者或工作階段。這是來源相依風險，不能由固定 OOF 量出訓練偏差。**真正的修正需要按來源重新分組、重切內外折，重跑相依的選擇與重訓；只改 bootstrap 不會消除已經學到的共源訊息。** 本診斷不改 P4 或 EDB 判定。

## 固定 OOF 敏感度

【事實】每格為 ROUTE 減欄名，組等權均值 [95% percentile CI]。三列方案逐步增加連結：SMD 唯一相符窗；再加 Exathlon 最接近 trace；再假設 OPPORTUNITY 八種完整標籤各是一個來源。最後一項是代理，並非查證出的受試者分組。

|來源連結|組|指標|P2|B0|SERIES|LEN|
|---|---:|---|---|---|---|---|
{{scores}}

【事實】586 條；只取 `S7_RUN/phase{2,3,4}_formal/s7_p*_oof_evaluation.json` 的 `per_id_metrics`，P2、B0 三檔逐值一致，LEN 只有 VUS-PR。`phase1_formal/s7_a4_oof.csv` 只讀 ID、原組、折號。先做序列配對差，再對合併後組內序列平均、組間等權。保留原 286 組的全部連結，取傳遞閉包（含 844、180、188、194 原共組及其他家族），以最小原組 ID 排序；每方案重設 `numpy.random.default_rng(202712142355)`，整組有放回等量抽 10,000 次，七項對比共用抽樣。區間條件於固定預測和該分組，未校正多重比較。

## 逐批證據

【事實】`dev_series_v1.csv` 三家族共 99 條，90 條在 OOF（27、30、33）；另 9 條 tuning 無折號，只在 JSON 依摘要列候選，不納入估計。下表前 3 欄為觀測值；檔號是 `source_file` 開頭三碼，F 為實際外折。每列按家族、T、train_end、首事件、事件數、異常點數、事件長度 min/median/mean/p90/max 分批；再以 `kuo` 唯讀 TSB-AD-U ZIP 的表頭與 Label 核對，批內全長標籤逐點相同。單條與同折批也列出。末欄是【推論】候選；匹配數、位置與誤差為【事實】。

|家族|T / 首事件 / 條數|外折：檔號|錄製候選與證據|
|---|---|---|---|
{{batches}}

### 來源判讀

- 【事實】[TSB-AD 論文](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf) 說明從多變量序列選取通道轉為單變量；[資料表](https://thedatumorg.github.io/TSB-AD/) 三者均為轉換集。[命名規格](https://github.com/TheDatumOrg/TSB-AD/blob/main/Datasets/README.md) 只有 index、dataset、id、domain、train、first；實查表頭全為 `Data,Label`。[公開 U/M 清單](https://github.com/TheDatumOrg/TSB-AD/tree/main/Datasets/File_List) 沒有原欄位對照，且 Exathlon M 多檔同首事件。【推論】不能將 `id` 當受試者、機器或通道號；無法證明任兩條必是不同通道。需取得作者 U 檔→原檔、列篩選及欄位索引才能逐條定案。JSON `null` 代表未知或無折，非人類資料受試者記 N/A。
- 【事實】[SMD 原始文件](https://github.com/NetManAIOps/OmniAnomaly#dataset) 將 28 台機器各分 train/test。對 [test_label](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset/test_label) 搜尋容得下全長的所有對齊窗，包含裁切末事件，座標從 0 起、右端不含。187 是 184/190 的標籤前綴；202/206 與 201/203/207 雖摘要不同，前 25,000 點相符。196 少 `[27995,28001)`，不算完整匹配，但因與 206 在原組 `Ge199279b2d69` 仍連入。【推論】唯一窗強烈支持同台 test，同機不代表已知感測欄位。
- 【事實】[Exathlon](https://github.com/exathlonbenchmark/exathlon) 每條 trace 為 Spark 執行紀錄。對 [ground_truth](https://github.com/exathlonbenchmark/exathlon/blob/master/data/raw/ground_truth.zip) 34 條有標註 trace 按開始時間排序，取足夠事件的前綴，使用 root_cause_start 到 extended_effect_end（缺則 root_cause_end），兩端都相對首事件起點，以過原點最小平方法擬合每秒點數。表列最佳／次佳最大絕對邊界誤差；最佳皆不足 2 點，次佳皆逾 30 點。【推論】這是事後近似比對，不是官方映射。63、64 是不同執行，未按應用編號合併。
- 【事實】[UCI OPPORTUNITY](https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition) 24 檔以 `S受試者-ADL場次` 或 Drill 命名，沒有原長直接相等者。第 244 欄 Locomotion 的 5 是 Lie；S3-ADL3 有 `[1117,2259)`，長 1,142，另有第二段；TSB 9 條卻只有 `[908,2050)`。【推論】S3-ADL3 是等長線索，不是唯一來源證明。表中「Lie 候選」只問若把 Lie 當異常並容許任意刪列，能否保留相同二元序列（各段長度可縮短、整段可消失）；「等長」為其中有原始單段長度相等者。不是已知 TSB 轉換規則，不能據此排除其他人。逐批候選見 JSON。五批跨折之外，842/845、851/866 各在同一折，849 單條。

【推論】在上述 Lie＋刪列假設下，9,057 點批只有 S3-ADL1、S3-ADL3、S3-ADL4 三個可能，**受試者均為 S3**；22,194 點批只有 S4-ADL1、S4-ADL2，24,852 點批只有 S4-ADL1，兩批均指向 S4。若假設成立，按受試者切分還須跨摘要合併，表中的 OP 代理不是受試者隔離估計。

【事實】SMD 的 machine-2-8、3-8、3-11 和 Exathlon 的 63、60 候選各跨折。按兩家來源連結後，VUS-PR 的 ROUTE − P2 為 +0.0391，ROUTE − B0 為 +0.0461；加入 OP 代理後分別為 +0.0289、+0.0172。後者區間跨零；ROUTE − LEN 在三種方案均跨零。

## 重現

【事實】本目錄執行 `python3 -B audit.py`（NumPy）離線產生本報告及 `SOURCE_AUDIT.json`；`label_metadata.json` 保存標籤區間及公開網址，不含訊號。選用 `python3 -B collect.py` 可重新擷取公開標籤與 SSH 唯讀 OOF 標籤。原始區間均按半開表示，Exathlon 保留原時間戳。`results.merged` 可追溯各方案原組，`records` 逐檔列摘要、原組、折、標籤區間、來源候選與證據。
