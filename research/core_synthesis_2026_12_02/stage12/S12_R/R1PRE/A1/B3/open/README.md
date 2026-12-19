# B3 開標輸出｜僅作描述

主模型在 2026-12-19 11:22:37 UTC 確認研究分支已包含鎖定提交 `731dbfea`。11:22:54–11:24:03 UTC 下載 B3 的 100 份目錄內 `-arousal.mat`，逐一符合 `A1/expected.csv`。`label_sha256.json` 保留核對清單。

以交件 `ae560c36` 的 [reveal_batch.py](../../B1/open/reveal_batch.py) 和 `transfer.event_record` 讀取 `data/arousals`，使用原始 T 轉換。`events.json` 留在 lab。以同一交件的 `readouts.py` 核對鎖定的分數、選窗及事件，得到以下檔案：

|檔案|SHA-256|
|---|---|
|manifest.json|`a37d5cb705925948a4d69e8b20c699a570b1b87b2bf6cf20137c8ab8c3954931`|
|events.json|`d50850d75747f4dc5b98cb4e23dc59fbf162547343cf8dd9115ecddf35ec4976`|
|series.csv|`5638958648700e8c2edf189014f573a22701b0e6d0a4261718252fe15f135242`|
|estimates.csv|`e31c3d2629a155f412300079744eb60dc25ee8917424a4cb902c754bd610b31f`|

資料來源：[PhysioNet Challenge 2018 v1.0.0](https://physionet.org/content/challenge-2018/1.0.0/)，Ghassemi 等人，ODC-By 1.0。此處為衍生讀數。
