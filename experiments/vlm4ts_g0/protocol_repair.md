# PR #11 review 後的 G0 協定修復提案（待審查，未執行新模型 sweep）

> 2026-10-22 更新：使用者後續授權 `ssh kuo` 測試，已執行 seed 101／211 的**兩個固定條件 smoke**，詳見 [repair_smoke_report.md](repair_smoke_report.md)。下述 `101,211,307` 現已不適合作為未來確認性 full sweep 的全新 seeds；若審查後另案允許完整測試，必須先選擇全新 seeds、更新協定並凍結，不能把已看過的兩個 smoke 當作確認性樣本。目前未執行新 12-condition sweep。

對應 [PR #11 owner review](https://github.com/kuo1234/time-series-research-discovery/pull/11#pullrequestreview-5615750020)。舊 v3 的 12 條件已標為 `G0_PROTOCOL_INVALID`，不得作確認性證據。本檔是下一次實驗的**設計候選**，不是授權執行或新結果。審查通過後需先固定版本、判準與資料，再跑最多 1–2 個預定 smoke condition；任何完整 GPU sweep 或 G1 仍需另行授權。

## CPU 依賴實測

[provenance.py](provenance.py) 核對 upstream SHA 與 `model_utils.py` 的乾淨狀態後，對其 `stitch_anomaly_maps`、`align_anomaly_vector` 和 `compute_detection_intervals` 做模型權重無關的 tap。長度 2048、image window 224、stride 56、事件 `[512,960)`、guard 64、候選 `[576,800)`：候選自身完全落在 guarded event 內；只把輸入 image `[448,672)` 的 anomaly map 從 0 改為 1，候選對齊分數平均上升 `0.10714285714285714`，原生 `alpha=.01` interval 由 `[]` 變成 `[(464,673)]`。那張影像跨越事件左邊界。逐一對 image maps 加 impulse 的 CPU test 又核對了開頭、內部、尾端三個候選：幾何 support 包含實際 stitch/align 的 contributor union。這證明候選的**可能**輸入支援超過其座標視窗；不量化真實 ViT 異常分數的污染程度。

## 下輪資料與預先固定的停止閘門

- 新 seeds `101, 211, 307`，與舊 G0 的 `11,23,37` 分離。正常同步與每通道固定 4 點 lag、三通道 AR(1) 生成式不改；train 2048、正常 calibration 1024、test 12288。`W=224`、stride 56、每方法最多 16 個非重疊候選。
- 新關係事件每段長 **1024** 點：三段 test-relative `[1024,2048)`、`[4096,5120)`、`[7168,8192)`。兩種固定注入仍是第 2 通道的 rank-preserving phase surrogate 與事件內 channel roll；單通道 amplitude control `[9728,10752)`；邊界 sham `[2560,3584)`、`[5632,6656)`。事件間至少 512 點。另保留未注入正常段作 false-proposal 控制。
- 關係候選的 raw image 支援範圍須**完全**位於 event core；不能只檢查 224 點 scoring window。以官方 image start、stitch coverage、align interpolation 的索引映射求每個候選 union support，並保存 `support_start/support_end`。224 點 guard 僅是初始設計；若精確 provenance 表明仍碰邊界，記錄 `PROTOCOL_INVALID`，不能事後加大 guard 挑有利事件。原生 interval 的 EWMA 與全域 threshold 不具有局部支援，故只報 observed interval overlap，不做純關係因果歸因。
- train/calibration 的模型與分數選擇不能用 test GT。事件注入後要對每個 seed/事件報排序值、mean/std、PSD、正常 lag correlation 差；固定有效性門檻：被替換通道的事件內排序值最大絕對差 ≤ `1e-9`；相對 PSD L2 差 ≤ `0.05`；normal lag Pearson correlation 前後差 ≥ `0.20`。單通道 amplitude control 不套用前兩條；其他通道應逐值未變。任何一項失敗，整個相關 condition 標 `PROTOCOL_INVALID`，不換 seed 或事件位置。boundary sham 命中、純正常段 false proposals 與 univariate control 命中都要報零與負結果。

## 表 A：忠實官方路徑

逐通道用 pinned ViT4TS 的完整推論路徑取得 aligned per-point scores，再以官方 `get_intervals` / `compute_detection_intervals` 固定 `alpha=.01`、EWMA 與原生 threshold 取得各通道 intervals。多通道 interval union 是**另加 wrapper**，單獨標示；不要把它稱為官方 multivariate model。保存完整每點分數、每通道原生 interval、threshold、smoothing output、image/window 索引、source/checkpoint SHA 及全系列 test-data memory/normalization 語義。此表不限制 16 候選，也不與表 B 的 precision 直接比，因原生 interval 數不同且使用全序列資訊。

## 表 B：固定預算比較

使用同一批官方 aligned scores，但每通道只以**預先固定的 normal calibration 段**做分數尺度化，再在同一 224/56 grid 上產生 B0；B2 為 train-prefix lagged numeric residual；B0+B2 用凍結的 `max` score 融合。三者套用相同的 16-slot nonoverlap 選擇器。固定 raw-support gate 與 event hit 定義，報每 seed × mechanism 的命中/失去事件、univariate event、sham、正常誤報與完整候選來源支援。這是**自訂 matched-budget 路徑**，不是原作者的 `get_intervals`。

官方 B0 的整序列 detrend/min-max 和全視窗 median memory 使其仍是 transductive；B2 只看 normal prefix。若未來要做「相同觀察歷史」因果比較，必須另建 frozen-prefix memory 與 prefix-only normalization 的**受控變體**，固定後另表報告，不得標成忠實官方重現。表 B 僅是指定不同資訊範圍下的探索性對照。

## Gate 與執行順序

1. `PROTOCOL_INVALID` 優先：source/support 檢驗失敗，邊際/PSD 控制不成立，或標籤進入候選生成。
2. 表 A 先描述原生 interval 結果，但其全域 EWMA/threshold 不能拿來證明邊界隔離；對表 B 的固定 16-slot B0 若 36 個關係事件中至少命中 30 個、且同步/lagged × 兩種注入的每格 9 個事件至少命中 7 個，報 `G0_NO_SCREENING_GAP`。否則再看表 B 的補回試驗。
3. 表 B 的 `G0_RELATION_PROPOSAL_SIGNAL` 必須在同步與 lagged、兩種注入各至少 2/3 seeds 顯示 B0+B2 相較 B0 有**淨新增**事件；四格合計淨新增至少 6/36，B0 原已命中但 B0+B2 失去的事件總數 ≤ 1/36，且 24 個 sham 命中與每 1000 正常點 false proposal 都不得增加，univariate 事件命中不得下降。所有分子分母、增益與損失逐事件保存。任一條不滿足，只能報 `G0_NO_STABLE_PROPOSAL_GAIN`（需在 Issue #9 增列此 terminal label 或由 reviewer 指定既有標籤），不延伸 VLM 或 G1。
4. 先完成 CPU support test 與協定審查，再做最多兩個固定 condition smoke；只有審查另行授權後才有完整新 sweep。舊 v3 數字僅供失效診斷，不參與新 gate。
