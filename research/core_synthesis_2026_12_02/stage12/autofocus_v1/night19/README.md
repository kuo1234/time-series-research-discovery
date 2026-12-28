# NIGHT19｜整圖 CLIP 序列的盲選評估

**結果：維持 J14 與原警報。** Full822 原生 VUS-PR：J14 .667133，O19 .484200，S19 .547588。兩個固定混合公式停止。六候選的保長上限 .720205 需要真值逐檔擇優，只用於評估互補性。已核驗 34,800 筆正式紀錄和 462 次無快取複驗。

先讀 [判決](decision.md)、[原機程序](protocol.md)、[限制](deviations.md)。Full822 是主評估，U350 是其中的官方 Eva 子集。全部真實資料都已曝光。10 個新臂與前輪 30 臂分開核驗。原始資料、影像、特徵、權重、官方窗、標記、逐檔選擇、曲線和收據留在原機。

## 離線核對

先從發行頁下載 ZIP 和同名 `.sha256`，在父目錄核對外部 SHA-256。確認 ZIP 只有一個根目錄、名稱無重複、沒有絕對路徑、上層路徑或連結，並驗 CRC。解壓後在 `night19_results_v1` 內以 Python 3.11+ 與 NumPy 執行，保留斷言。線下驗證不需模型。

```sh
python3 -IB verify_public.py
python3 -IB code/night19/test_public19.py .
```

如另有 NIGHT18 發行包，可核對舊 30 臂排名、M2 與 J14 警報、舊庫上限：

```sh
python3 -IB code/night19/prior19.py ../night18_results_v1.zip .
```

Git 版表格位於 `public/`，可從本目錄執行 `python3 -IB verify_public.py public`。ZIP 的資料表置於根目錄，並附 `manifest.json`、`SHA256SUMS`、`code/` 和驗收輸出。公開檢查可從來源彙總重算區間、校正及 F1；逐檔座標和逐件保留需原機證據。

後續沿用整圖特徵時，請先核對 `audit.json` 的 `cache_index` 和 `frames.json` 的 `recipe`，依[快取程序](protocol.md#第二張-gpu-和後續快取)在原機唯讀查找。變更排名方法可沿用符合條件的 CLS。評分收據另有逐檔重用限制。

## 讀表

|問題|表|
|---|---|
|低分是否集中於長序列？|`diagnostics`、`strata`、`overlap` 分開看序列長度、事件型態、陽性率與配對。`tie`、`transfer` 核對前輪平手與長件歸因。|
|算了哪些圖、付了多少成本？|`frames.json`、`cost`、`blind_checks`、`audit.json`，以及 `native`、`regression` 的實算／沿用／複驗分母。|
|時序有沒有增加資訊？|`ranking`、`paired`、`cluster`、`influence`、`stress`。O19 比 F19 及 B19；S19 比 SX19。`J_RANK` 控制秩化，`O_ONLY`、`S_ONLY19` 是純影像分數。|
|圖層或事件位置是否影響判斷？|`layers` 比較秩相關、勝負組合與兩臂擇優；`positions` 看中心和兩端；`oracle` 是讀答案的逐檔擇優上限。|
|是否可替換現有警報？|`alarm`、`f1_source`、`gain_loss`、`parent_edges`、`dense`、`mapping`。逐件差集各自對 M2 及 J14 計算。|

`NA` 表示不適用、沒有分母或小組分數未揭露。`INSUFFICIENT` 表示單一來源無法做來源推論，或分組檔數不足。`NOT_RUN` 沒有實驗成績。差值為候選減基準；正常點、空框和毛失越少越好。面板及不同分組可重疊。

`status.csv` 由公開數據逐列重建。主臂 `STOP` 表示未過探索門檻，`EXPLORATORY` 只過探索，`STABLE` 另過全部穩定條件。純圖對 J14 的正增量或同保長庫上限增加至少 .005 記 `HYPOTHESIS`，只供新批研究。絕對 .69／.70 的 `BELOW`、`POINT`、`LOWER` 依序為未達、點估達標、95% 下界也達標。警報 `PASS_CELL` 只適用該方向和政策，同一候選須四格皆通過才可考慮升級。
