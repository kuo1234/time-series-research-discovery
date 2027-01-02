# Astra ERRATA｜第七次審查 §4 自審

計畫 `e35e002d` 先推送，之後才重算。三份報告開頭均列更正，錯句保留刪除線，SHORT 舊成本另列。與 §4 同精度逐項比較，未發現數值差異。

- **§4.1 已做。** SHORT B、C 交接表按 ID 雜湊對齊別名表，核對輸入 SHA、組與 P0 共同臂。依 B0、B0max、C10/max、W6、主融合順序，第一名 72/81/86/86/78，全切點皆中 SHA 48/54/59/60/54，按 SHA 扣先導後 ID 67/73/78/76/71；完整 K、去 g2、雙向交換與 AP、VUS-PR、p99 均見 P0。C10/max 與 C20/max 點分數雜湊逐條一致。撤回「唯一」；先導排除仍屬探索。
- **§4.2 已做。** 由 `P0/out/events.csv` 的 W6 中、B0 漏集合按平均命中分兩批，保留 9/9、未保留 4/9 也中 B0max。再按 ID 查 `out/ledger.csv` 的 `B0+W6/mean`，九件皆 `delta_B0 < 0 < delta_second` 且 `delta_fused < 0`。保留 §5 與 T7 未定結論。PR 新留言更正前述錯誤。
- **§4.3 已做。** `CUT/out/attribution.csv` 篩 B0、flip=1，八對同組範圍、一對格點。遍歷 `arms.csv` 只動校準，#463/#118 的 ABAA→ABAB 由中轉漏，ABBA→ABBB 重複。SHORT 測試段與 P0 前綴 max 相差三件，平均逐件相同。
- **§4.4 已做。** 九／六組召回、AP、VUS-PR 差逐列核對；G60/mean 對 B0max 九組 +22.07 對 +20.38 pp，六組 −0.24 對 +13.90 pp。SHORT 以 `n_encode` 和 `T` 重建九列成本，逐條檢查基數、增量與新增率。總率 15.68／48.35／81.61，新增 0／32.67／65.93。P0 T11 採全池總長度作分母，保留並註明。

## 重現、測試與限制

在 `reviews/` 執行 `python3 -B -c 'import pr123_review7 as r; r.offline()'`（需 NumPy、SciPy）；另依上列條件查分差與歸因。只使用既有 E1 與合成資料，沒有讀 E0、操作 Part V、修改預登記或日誌，未重跑 GPU。

在 `S12_X/{P0,CUT,SHORT}` 各執行 `python3 -B tables.py --check` 均通過；逐目錄比較執行前後遞迴路徑與 `st_mtime_ns` 均相同。SHORT 的 `python3 -B tables.py --self-test` 新斷言在修正前失敗，修正後通過；`python3 -B run_cpu.py --self-test` 通過，含 197/12000 與增加 400 次的相容性。`git diff --check` 通過。

P0、CUT 的檢查範圍是原生成表；新增敘述及敏感度由上述離線重算逐項比對。SHORT 唯讀檢查涵蓋更正模板與九臂成本三欄；原主機的 GPU 計時與快取資料未重新產生，舊版主機 CSV 相容路徑未在主機實跑。無法從本次重算推論未曝光來源表現。
