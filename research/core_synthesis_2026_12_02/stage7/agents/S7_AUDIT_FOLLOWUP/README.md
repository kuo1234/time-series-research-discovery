# P4-A7 §3：影子評估與標籤隔離核查

依 `S7_P2_P3_P4_INDEPENDENT_REVIEW_55bf91a.md` §二、§四進行。正式資料只讀，
計算在 kuo 的 `~/core2612/S7_AUDIT_FOLLOWUP_20261215/`。這是已曝光 DEV 的抽查及合成測試，
沒有重訓正式模型或更改判定。`code_a4` 僅作為複製到 scratch 的原版來源。

## (a) P2 原序列版

`serial_check.py plan` 在讀取評估結果與計算指標前，以 P2 訓練收據的 586 個 retained ID、
五折及 `dev_series_v1.csv` 建立 `sample.json`（SHA-256
`4be4e2e4d6af3a1d17bfeeb3cdea36917404b85f2ef9c5428145c8798ea10bd3`）。
檔案採排他建立；`check` 不重選。每折按 `(T, id)` 升序取第 0、`n//2`、末列，
分別記 S、M、L。補樣按 family 內 ID 升序取第一條。

**數量歧義**：五折各三條加三個家族共 18 條，本次沒有重複。為保留 12 條檢視，
在計分前另標記各折 `SM / ML / LS / SM / L`（每種長度各三條）加三個家族；
這個 12 條子集是執行時的補充規則，並非 A7 唯一指定的名單。另加 UCR2021 層的首條，
區別於 TSBADU 的 UCR 家族。`primary12`、`all_requested`、`all_checked` 分別對應 12、18、19 條。

`check` 按折分給五個獨立 CPU 程序，各自直接呼叫
`S7_P2_RUN_20261212/code/stage7/agents/S7_P2/p2_eval.py` 的 `official_metrics_by_id`，
檢查函式來源並排除 `s7_parallel_metrics`。每個呼叫內循序計算，沿用部署的 S4 harness，
五個 OOF 檔先對收據 SHA。用標準庫 `csv` + `float` 解析影子 CSV，逐 ID、方法、指標比較
IEEE-754 binary64 位元組；輸入檔 SHA、最大絕對誤差與不一致數見 `serial_result.json`。

| 範圍（彼此包含） | 序列 | 五方法 × VUS-PR、AUC-PR | 位元不一致 | 最大絕對誤差 |
|---|---:|---:|---:|---:|
| 預先標記的 12 條 | 12 | 120 | 0 | 0 |
| A7 全部選取位置 | 18 | 180 | 0 | 0 |
| 另含 UCR2021 首條 | 19 | 190 | 0 | 0 |

結果僅適用於抽查的序列。啟動 SSH 的本機命令在 30 分鐘時逾時，kuo 已啟動的程序繼續
完成全部五折，未重跑或重選；待遠端程序結束後取回並核對結果檔。

## (b) 測試折標籤置換、(c) 延後 targets

- `p4_route.partitions` 保留全池形狀、二元值、事件存在性及分折檢查；移到折內的只有
  `window_targets`，依原訓練順序建立。測試攔截每次建構與正類權重計算，逐折核對 ID。
- 使用 `p4_synthetic.fixture()` 的五條合成序列，五折各留一條，每折固定
  20261208／09／10 三種子；1 epoch、batch 4、每來源組取 4 窗。以
  `default_rng(202712142355)` 隨機排列當折測試序列的逐點標籤，確認排列確實改變，
  名單及訓練標籤固定。這個測試針對固定 OOF 名單下的預測，不測試重新選樣。
- `test_route_a7.py` 三項通過。原版與修改版的逐折稽核一致；改前／改後及原標籤／
  置換標籤兩組比較的模型參數、逐種子與集成 OOF 點分數、集成閘門皆逐位元一致。
  四次執行的 15 份對應 OOF NPZ 檔 SHA-256 也全部一致，見 `synthetic_result.json`。

重跑時在 scratch 複製的 `code/stage7/agents/` 內放置 `S7_AUDIT_FOLLOWUP/test_route_a7.py`
及修改版 `S7_P4/p4_route.py`。`P4_BEFORE` 指向改前的 `p4_route.py`（repo
`53b902f2b0f85aa8a8e890d8e479a39d1bc1fa4d`，測試另核對 SHA）。設定
`CUDA_VISIBLE_DEVICES=""`、`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`
（三個環境變數各為 1），`TMPDIR` 指向 scratch。用 kuo venv 的
`python3 -B -m pytest -p no:cacheprovider test_route_a7.py` 執行。
