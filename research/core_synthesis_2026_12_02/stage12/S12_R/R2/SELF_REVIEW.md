# R2 自審｜G120 與 G60

* **已做：事前約束。** PLAN `69c6c77c` 先推送。對照及四臂、短事件 ≤60 點、差與區間判準未改。雙機分片及 G120 先算只改順序。G60/mean、G60/max 均於全量完成後彙整。
* **已做：第九次外審 §5.2–4。** lab `verify_G60.log` 450/450，評估 559/559。實際入口 SHA `b86f4f3d…` 與 `203d12c4` 版一致；`g60_evaluation.json` SHA `305a9300…`，逐列核對入口、參數記錄和版本。NumPy 1.26.4、SciPy 1.16.3；OpenBLAS 單執行緒，lab NumPy Zen、SciPy Haswell，lab2 兩者 Haswell。部署前後指紋拒收規則未變。新版四項測試通過。診斷另列排除 hit=1 後的 NMS 漏失。未重跑 G120。
* **已做：G60 收件。** 兩次 B0 比對 559 列，除程式 SHA 外共同欄全部相同；兩批合併後 2,795 列，`tables.py --check` 比對主區間、分數 SHA、實際起點、短事件命中及四臂表格。`v3_G60/` 913 個清單項目全部通過 SHA 核驗；含清單 914 檔。G60 次要比較未調整多重性，不作確認或改選。
* **已做：資料與一致性。** 僅使用 E1 109 與 E0 450；讀了這兩池測試標籤，未碰 EDB、CONFIRM 或封存資料。六次 E1 與六次跨 A6000 點對點驗證見 `checks.json`、`cross_checks.json`。`test_identity.py` 三項通過：包含外審的自洽錯 z、錯 encoder／切點／可用性、兩種融合 SHA、IQR 失效、缺點、強制回退及 NMS。lab `verify_G120.log` 450/450；舊檔無切點，只能驗證固定切點下重建的可用性與記錄相符，無法證明歷史進程實際使用哪個切點。
* **已做：主讀數。** 以 `primary.json` 配合 V 帳本另行核對 B0 450 條事件數、組名、命中；NumPy `default_rng(202712161000).choice` 對排序後 216 個組平均重抽 10,000 次，−0.4745107064 [−2.051014133,+1.036190966] pp。`g120.py` 再由原分數算，B0 逐窗起點清單、K、命中、超標點相符；有事件的 AP、VUS-PR 與 V 絕對差 <1e−6。`tables.py` 核對兩次最終訊號 SHA、命中及主區間。雙條件觸發低優先；不宣稱永久無效。
* **已做：次要分析。** 固定臂無訓練，逐條各自預測後依留出來源組彙整；559 條 226 折，無事件組只計負擔及成本。組、ID、SHA、去 g2、E0、三層、長度、同分、成本、負擔、AP／VUS-PR 見 `tables.md`、`estimates.csv`。`short.csv.gz` 逐件記錄首窗、抑制窗和最終命中，核對 V 的全部 E0 短事件邊界及 B0 命中。排序指標使用官方函式，相關程式 SHA 見 `code.json`。
* **已做：重現。** 依 REPORT 執行 `python3 -B estimates.py`、`python3 -B tables.py`、`python3 -B tables.py --check`；`TABLES_MATCH`，檢查前後 30 檔 SHA 未變。建包後 lab `v3_G120/` 以 `sha256sum --quiet -c SHA256SUMS` 全通過。`--check` 從 CSV 重建表格，bootstrap 抽樣另由 `estimates.py` 重跑。
* **限制。** 已曝光、跨硬體、未調整多重比較，少數組可影響組等權差。個別來源可能受益；固定 240 均值、既定讀出與 1% 名額可能限制短事件。即使平均 AP 提升，仍未證明在這個預算下改善召回。重新投入條件見 REPORT。
