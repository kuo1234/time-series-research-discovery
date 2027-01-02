# NIGHT20｜用相似的左右畫面判斷中央異常

**維持 J14 排名和 M2 警報，停止本批整圖 CLS 後處理。** Full822 原生 VUS-PR 為 J14 .667133、R20 .667024、C20 .667152。兩項差值的 95% 區間都跨零，上界也都低於預定的 +.003。兩主臂各有四格警報未過，無全方面改善。

這輪在同一檔案內找四個遠處的相似情境。R20 測試反覆出現的高峰可否安全降分；C20 測試罕見的中央畫面能否找回異常。兩者沿用 NIGHT19 已凍結的整圖特徵，僅在 CPU 上計算。全體面板均已曝光，檢索會使用未來畫面，結論限於離線開發評估。

先讀[結果與判決](decision.md)、[方法與分母](protocol.md)、[差異與限制](deviations.md)。Full822 是主面板；官方 Eva 子集 U350 包含於 Full822。All870 及 Tuning48 只作描述。差值為候選減基準，點對代價、正常警報點、空框及毛失越低越好。

## 如何查表

|問題|優先檢查|
|---|---|
|排名是否超過 J14、錯配及錯位？|`ranking.csv` 絕對分數；`paired.csv` 的 R20、C20 為兩主差。`cluster.csv` 可重算區間，`influence.csv`、`stress.csv` 查看來源與最差 5% 檔案。|
|有多少機會可改分？|`anchors.csv`、`retrieval.csv` 列可比錨點與可信率。`edits.csv` 區分遮罩、真的改分、改變名次與實改檔上限。`trigger.csv`、`reference_overlap.csv` 分開查詢與參照的事件重疊。|
|高分正常點從哪裡來？|`pair_cost.csv` 拆成三種事件長度和兩種距離，`mechanism.csv` 合併點對並檢查 250 個閾值，`top.csv` 看前 1%。`strata.csv`、`overlap.csv` 呈現分組與配對限制。|
|為何上限不能當實測？|`oracle.csv`、`oracle_source.csv` 以真值逐檔擇優，逐層加入八級保護。`status.csv` 僅使用實際候選的成績判定。|
|是否可以換警報？|`alarm.csv`、`f1_source.csv` 列三種 F1 與實付點框；`gain_loss.csv`、`parent_edges.csv`、`dense.csv` 對 M2 及 J14 分別比較。`mapping.csv` 是分位映回對照。|
|如何追溯？|`audit.json`、`cache.json`、`blind_checks.csv`、`cost.csv`、`native.csv`、`regression.csv`、`tests.txt`、`verify.log`。|

`NA` 代表無分母、不適用或小組數值隱去。`EMPTY` 為空格，`NO_PAIRS` 為無有效點對，`SUPPRESSED` 是稀疏格，`INSUFFICIENT` 是無足夠來源或檔案。只有 `STABLE` 代表符合全部排名穩定條件，`EXPLORATORY` 僅過保留門檻，`STOP` 未過保留門檻。`PASS_CELL` 限單一警報格，四格都通過才能升級。`BELOW`、`POINT`、`LOWER` 分別表示未達標、點估達標、95% 下界亦達標。`NOT_RUN` 為未執行，不能視為零分。

## 離線驗收

下載同一版 ZIP 和 `.zip.sha256` 後先驗外部雜湊、單一根目錄、路徑、重名、連結及 CRC。解壓後在 `night20_results_v1` 目錄用 Python 3.11+、NumPy 執行，保留斷言，建議 BLAS 單執行緒：

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -IB verify_public.py
python3 -IB code/night20/test_public20.py .
```

另有 NIGHT19 發行包時，可執行 `python3 -IB code/night20/prior20.py ../night19_results_v1.zip .`。Git 版在本目錄執行 `python3 -IB verify_public.py public`；ZIP 將匿名表格放在根目錄，另附 `code/`、`manifest.json` 及 `SHA256SUMS`。

公開驗收從匿名彙總重算分區、區間、Holm2、三種 F1、點框支付、點對恆等式、可行上限及判決。逐檔曲線位元、事件 ID、母框交集和快取內容由原機核驗。原數列、標記、官方窗、向量、逐點結果、身分映射及逐檔收據留在原機。
