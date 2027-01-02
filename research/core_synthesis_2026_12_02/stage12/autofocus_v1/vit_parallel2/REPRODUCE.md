# 第二批：公開核對與原機重播界線

## 不連原機的重驗（Python 3.10+ 標準庫）

從 PR 指定的審查 commit 取得、檢視 `verify.py`，另將 Pre-release 的兩個資產下載至同一空目錄。不要在下載目錄執行程式，也不必解壓或安裝依賴。先將 ZIP 的 SHA-256 與 PR 及發行頁的值比對，再從可信目錄執行：

```bash
python3 -I /path/to/review/verify.py /path/to/download/vit_parallel2_results.zip
```

檢查 ZIP 與 sidecar、路徑/檔案類型、SHA256SUMS、送交清單 74 個 digest、23 個凍結 Python 檔與 4 份計畫、依賴、環境、校準、封存/開標時序、收件及 26 張 gzip 表共 7,926,080 列。直接由逐檔表重算 U350/U279 的 N0/M2 兩基準 ×（3 個 VUS + 2 方向 × 2 種 F1-max）共 28 數、U350 的 R 與 W2_L4 原分及後者的 Bi 作者 F1-max、三面板四組短命中及主候選長事件保護。這是公開表的獨立重算，不是用私有標籤重跑 TSB-AD，也不重抽所有區間。Git 內不放重型明細；ZIP 根目錄另附 `transfer.json`、`SHA256SUMS`。

## 表格與重算方法

- `roster.csv`：以 split、key 聯結；REAL 的 panel 以 `|` 分隔。U350 含 23 來源，去歷史重疊後 U279；Old129 + REST150 = U279。New472 去 YAHOO 224 得 New248。Full822 = U350 + New472，Full527 = U279 + New248。Tuning48 只描述。REAL 全是 EXPOSED，非新盲測。合成以 source、mother、variant 配對，四族 × 20 變體，開發/校準/確認/遷移各 16/64/64/32 母波。CAL2 不混評分。原機隨機秘密只供匿名化；公開鍵為截斷 HMAC，跨表一致，不公開原鍵、私有映射或時間索引。
- `rank/rank.csv.gz`：split/key × arm × smooth；以 status=OK 且兩臂都有值者逐檔等權。NO_CLASS 為無正或無負，指標缺值；非失敗或零分。原生同檔同 w、min-max，常數置零，`get_metrics(..., pred=None, version='opt', thre=250)`；AP 獨立算，full 與 check 分別為全排名及 fast250 絕對誤差。`rank_changes` 是分數改動，`reject` 是獨立拒報模擬。`R` 即 W5R，`W2_L4` ≠ `L4_LOCK2`。`arm_registry.csv` 為凍結登記，實際覆蓋依逐檔表，非所有臂都在每個資料集有定義。
- `alarm/alarms.csv.gz`、`alarm/source.csv`：Bi 是雙向 adjust EWMA，span=max(1,T//100)，CAP240 再限制 240。警報門檻為均值加常態分位數乘母體標準差，α=.1/.01/.001。固定 .1 與每來源三 α 取最大再等權分報，另有等點重切 K_M2/K_N0（有對應基準時）。同來源先合計 TP、FP、FN，算 2TP/(2TP+FP+FN)，`11` 表示嚴格一對一。`stats/matched_risk.csv` 的 FP/T 乘 10,000 才是每萬點空框，正常點率分母是 negatives，離散門檻無可行值為 UNREACHABLE。
- `alarm/events` 的 C/P 分別為任意框覆蓋/原峰命中，A/B/C_lock/D/RES 為不同候選的峰命中。`local/windows` 為完整比較組的逐檔彙總；`slots` 與 `near` 僅主 Bi .1 K 的 A/B/C/D/RES。`windows.feasible` 為原可行區配對，**嚴格鎖原峰用 `near.reachable11`**。`near`、`window11` 和 ±1/2/4/12 都不是精確 M。`new/lost` 若含長事件，重算短事件時按 `length_bin` 篩選。H1 可見性不適用時記 NA。`physical` 的 offset 為合成控制的相對位移，不是真實位置。
- `split` 為影子切框；`reselect` 分採納峰、argmax、重選三種，不寫回警報。`outside/cells` 看實際得失，`capacity` 用真值算上限，不是成績；`handoff` 的 H2 是幾何模擬。`stats/timing` 不含原始警報陣列。CSV.gz 為多 member gzip，必須讀到串流結束。NA/空白表示對應欄無定義、不適用或控制缺席；不可填 0。
- `stats/paired.csv` 為 right−left。每面板重設 PCG64 4218402，10,000 組共用索引；真實按來源整群有放回，合成按族內母波重抽、保留變體。率重加分子分母，F1 先在來源或族內算，再依抽中次數等權，沿用第一批勘誤。穩定增加需點估、95% 百分位下界及最差去群差皆正。STABLE_UP 指原數值上升，空框等負向項不是通過。RISK_UNCERTAIN 不算穩定，INSUFFICIENT 不補零。`effects`、`leave_one`、`sensitivity`、`random*` 為分群、去群、去兩檔及 20 次控制摘要。依凍結種子重抽的精確排列還依賴私有鍵順序；公開表可重算點值及同設計的區間，不能藉匿名鍵還原私有次序。

## 快速診斷（非主結果頁）

先行 `analysis/quick.py` 在封存分數上核對 M2、R、W2_L4；`analysis/sensitivity.py` 作額外方向診斷。正文以收齊的原生表為準。全部 OK 列原生與 fast250 最大誤差約 5.55×10⁻¹⁶，小於 10⁻⁹。pandas 摘要與標準庫對該最大誤差的 CSV 轉換相差最後一位（1 ULP）；驗證器對兩值均強制原門檻，另檢二者相差最多 1 ULP。

## 原機完整流程與已知限制

以下為執行索引，非公開 ZIP 可直接跑的安裝腳本。完整推論需受權資料、既有第一批與 M2 私有封存、繪圖器與匹配模組、模型、TSB-AD 上游及隔離的分片環境。用 `env.json`、`freeze.json`、`control/pin.json`、`receipts/registry.csv` 核版本；`code/env.sh` 的外部啟動環境不隨包分發。凍結的推論程式與後續計分、匯出工具分開，勿把後者誤當預登記程式。不要對不可信資料執行 pickle 反序列化。

1. `preflight.py` → `w0.py` → `gate.py`。`syn.py`、`gpu3.py`、`maps3.py` 依分片建共用 W60（合成另有粗尺度）與 conv1、L4/L8/L12 讀出。`gpu.py`、`gpu2.py`、`maps2.py` 只保留凍結歷史：最初 MAD 廣播錯誤，次版 x30 取成單視圖，正式版要求每個輸出為視圖數 × 225，均在確認前修正。裝置對照見 `receipts/device.csv`。保留摘要、降維圖及索引，不發布完整 patch bank。
2. OLD/DEV2 後 `cal.py` 只用 CAL2 X0；`control/auto.py` 驗碼封存。`freeze.json` 鎖的是含 tie rule 的 `qrule.json`，不是原始 `calibration.json`。UTC 2026-12-24 18:57:04.553303 凍結，CHECK2、SHIFT2 輸入分別在 18:57:05、18:57:06 建立。`predict.py` → `open_batch.py` → `post/dispatch.py` → `post/native.py`、`post/events.py` → `post/collect.py`；交接唯讀。合成補跑 N0 時間及狀態見 `receipts/supplemental_N0.json`。
3. 加速只重用同檔同曲線 digest；異環境先核 DEV2 的 484 個數值，長檔助手先核 36 個值。兩輪輔助安裝 16,318、24,242 份快取，4 檔已開算而略過；不可再加到完成檔數。私有派工、傳輸及重試日誌不公開。`checks.json` 保留超過單機 CPU 限額偏離與計時失效。
4. 私有原機用 `analysis/verified.py`、`readout2.py`、`infer.py` 核收據與事件。新隔離匯出區預備 32-byte 隨機匿名化密鑰和空 public；依序 `bash release2/pack.sh NAME EXPORT_DIR`，NAME 為 rankexport、locations、registry、stats、supplement、finish。修正過匯出器模組搜尋順序、逐檔時間欄和校準摘要指向，未動凍結預測或計分。僅匯出白名單。公開驗算不需密鑰或私有序列。
