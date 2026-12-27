# NIGHT13｜局部平滑過 .69，正式警報與定位維持原版

已曝光 U350 上，**LOCAL 的原生 VUS-PR 為 .691787414**。22 臂中只有它過 .69，沒有一臂過 .70。LOCAL 是探索臂。預先指定的綜合候選 C_JOINT 得 .688788586，在 Bi 及 CAP240 分別失去 6、12 件原本碰到的長事件。正式使用 **M2-P0 母框與 L4 + LOCK2（D0）**。相鄰單點可共用一個查閱窗，命中仍按事件分開計。

[驗收結論](decision.md) · [排名與分層](RANKING.md) · [警報與等額交換](ALARMS.md) · [共窗與定位](LOCALIZATION.md) · [合成停止原因](gpu/README.md) · [CUDA 重播](cuda/README.md) · [缺項](failures.csv)

## 如何讀結果

|曲線|原生 VUS-PR|距 .69|距 .70|AP|Standard-F1|
|---|---:|---:|---:|---:|---:|
|M2|.677520|−.012480|−.022480|.612629|.647369|
|W2|.682104|−.007896|−.017896|.618471|.650025|
|R7|.682608|−.007392|−.017392|.618468|.650419|
|PERM，機制|.684772|−.005228|−.015228|.623857|.652448|
|C_JOINT，綜合|.688789|−.001211|−.011211|.638777|.662452|
|LOCAL，探索|.691787|+.001787|−.008213|.632455|.661587|

- 每一列分母都是 350。總表 [ranking.csv](ranking.csv) 有 22 條預測曲線。`native250` 指 VUS-PR 的原生口徑。AP 用 `average_precision_score`，Standard-F1 用上游 `metric_PointF1`；完整 `get_metrics` 的臂另做逐檔交叉核對。警報點 F1 另用固定門檻。
- [official_metrics.csv](official_metrics.csv) 包含歷史 VP2 的 M2、W2 與另列的 N0，以及本次正式佇列 PERM、C_JOINT、R7、N2、U2。另有開標後追加核對的 [local_metrics.csv](local_metrics.csv)。N0 是同協議重現對照，缺少可核實的原始 ViT4TS 同協議逐檔表。其餘 14 臂只宣稱原生 VUS-PR。`full` 欄是用全部門檻的額外診斷，`check` 是 fast250 與官方 VUS-PR 的絕對差，兩者都不參與過關判定。
- `quick/` 保留歷史原生對照和首輪快算。`contrasts.csv`、`decomposition.csv` 是開發階段配對分解；其中 `fast250` 明列快算。`PROGRESS.md` 是當時的快照。`gpu/` 是原機 CPU 合成預檢的原始交付，`cuda/` 是開標後的合成重播。兩次均在合成止步。

## 封存、開標與計分

沿用 Frozen OpenCLIP ViT-B-16-plus-240 既有視覺圖。逐檔盲預測不讀標記、來源、異常位置或官方視窗長度。沒有訓練、微調、RL 或原始序列數值偵測分支。含 `ink` 的方法使用圖像筆畫輔助。官方 `w` 僅在隔離計分端使用。所有時間為 2026-12-27 UTC，完整摘要見 [manifest](manifest.json)、[封存](seal_public.json)、[收據](receipts.json)。

|時間|記錄|
|---|---|
|10:25:11|正式凍結輸入、原型程式與四檔 smoke 摘要|
|10:34:24|396 份 CPU 決策及 D 目標清單封存，逐位元反序重播通過|
|10:41:05|原機 CPU 合成結束；正常尖峰與接縫均被放行|
|10:41:33|D 另寫預鎖摘要，晚於合成結束、早於 CPU 開標；沒有實檔 D 封存|
|10:42:43|五窗之前綴及獨立名額另封，396 份重播通過|
|10:44:57|排名、定位、警報三程序分別開標；查 30 份重複與歷史曲線|
|10:45:48|RTX 3070 開始獨立合成重播；後續 2,880 張只作失敗診斷|
|12:20:51|原生彙整及私有收據稽核完成|
|12:29:46|開標後補驗 LOCAL 全套，350 檔與獨立原生 VUS-PR 逐檔相同|

U350 有 18,160,361 點、23 來源及 16,308 件事件。U279 與 OTHER71 依歷史重疊旗標切分 U350；先導 30 檔中 27 屬於 U279、3 屬於 OTHER71。OMIT30 剩 320 檔，其中 252 屬於 U279。CLEAN16 沿用先導的正常檔，獨立計誤報。歷史 REAL870 包含 U350、New472、Tuning48；New248 是 New472 的子集。後三組未納入本輪。DEV4、NORMAL4、既有真實及正常面板均已曝光。本輪封存只限制當輪資訊流，沒有獨立確認或未見正常校準。

計分使用 SCORECACHE02，依曲線、真值摘要、`w` 和環境分隔快算與全套命名空間。`accounting.csv` 的 quick 為 350 份、每份 22 臂，2,776 次命中；full 為 1,750 筆、70 次命中。另有 700 筆兩主臂獨立重播及 5,250 筆其餘臂原生 VUS-PR。原生重播與歷史、全套可重疊，不把收據總數當成獨立樣本量。補驗使用原封存 LOCAL，另有 350 筆全套收據、18 次命中，並未新增候選或改動預測。時間欄為各工累計經過秒數，不能當作牆鐘耗時。

## 表格與公開範圍

- `alarm/` 有 1,430 列警報和 13,728 列配對事件彙總；`marks/` 有 1,610 列定位、同數量預算及 3,220 列配對比較。各有 `preflight.csv`、`clean.csv`、`source_ci.csv` 及 `leave_out.csv`。原有與追加費用、同額限制、重切結果分開計。`NA` 表示該策略無此欄或缺適用分母，`EMPTY` 表示該層無檔。
- [來源差](rank_sources.csv) 將四個單檔來源合為 `pooled`，其餘 19 組沿用匿名來源代碼。推論統計仍按原本 23 來源計。[最差十檔](rank_tail.csv) 和 [長事件降幅](long_tail.csv) 隱去檔案、事件鍵與位置。`sharing.csv` 補同窗多件，`matched.csv` 比短路同實送額，`strata.csv` 補雙尺度及極值。來源重抽區間不校正多臂選擇。
- 依回傳規約以彙總、筆數與雜湊交付。逐檔原生、逐事件、完整開標與身份對應均留原機。公開驗證可核對收據摘要、檔案完整性、表間分母、得失與加權還原，無法從匿名表重新跑私有推論、逐檔計分或重建全部抽樣。

## 驗收 ZIP

在解壓縮後的 `night13_results_v1/` 執行，Python 3.11 以上即可。`-B` 會避免產生干擾檔案清單的快取。`VERIFIED FAIL_DISCRIMINATION` 表示已核實 D 的失敗紀錄。

```sh
python3 -IB verify_public.py
python3 -IB gpu/verify_d13.py
```

`SHA256SUMS` 包含內部檔案，外部 `night13_results_v1.zip.sha256` 可用 `shasum -a 256 -c night13_results_v1.zip.sha256` 核對。ZIP 的 `code/night13_plan` 保留凍結時原型及規約，`code/night13` 為計分與稽核程式，`gpu/` 保留其獨立收據及程式；`code/night10/run.sh` 是計分機共用啟動器。原型內的歷史相對連結請對照 [原計畫](https://github.com/kuo1234/time-series-research-discovery/tree/88a300d2f8e0296e444ad34ca0c1e25ee612d336/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night13_plan)。測試環境見 `environment.txt`、`tests.log`。
