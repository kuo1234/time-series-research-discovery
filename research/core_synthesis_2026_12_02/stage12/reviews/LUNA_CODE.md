# LUNA｜Stage 12 程式正確性獨立審查

日期：2026-12-16｜範圍：PERIOD、PROBES、PREFIX（含進行中的 F2-PREF）、TAXONOMY pilot/full、S12-X fixture/C/pooling 及進行中的 X/A、X/B；著重時間座標、前綴／參考資料隔離、評估重現與延後執行錯誤。只讀檢查；未碰遠端程序，未改程式或資料。

## 發現

### 1. 【中｜事實】ORD/OM-PERM 的 Sinkhorn 溫度跨 query/reference 矩陣共用，輸出受同批其他樣本影響

`S12_X/B/b_run.py:94-103` 以 `D.median()` 取得單一 epsilon；呼叫端 `:132-134` 將所有 query/reference 的 15×15 成本矩陣攤平成一批後送入；`ordered()` 再於 `:251-255` 用它產生 ORD/OM 排列控制分數。事前規格 `S12_X/B/ARMS.md:24-33` 是對每個 query/reference 配對做排列指派，ε = 0.05·median(D)，因此尺度應來自各自的 15×15 矩陣。現在一個配對的分數會依同批其他配對而變，query 分批或 cohort 組成改變也可能改變結果，破壞臂分數的逐 query 可重現性。

**重現：**依同一 Sinkhorn 公式以 CPU 數值重算一個 15×15 矩陣 D1：單獨處理時 ε=.0175、成本 .10189；將所有值為 .9 的 D2 加入同批後，D1 的 ε 變為 .03125、成本變為 .10859。這是溫度共用造成的差異，不是 D1 改變。**修正：**對每個 15×15 矩陣分別取 median（例如先展平最後兩維，再沿矩陣批次維計算），並加上「單獨／與不同矩陣同批時，D1 成本相同」的 CPU 單元測試。

### 2. 【中｜事實】A 線重用 token cache 時未驗證資料／模型指紋，可能靜默使用過期表示

`S12_X/A/a_run.py:78-99` 在 metadata 存在且 requested starts 是 cache starts 子集時直接回傳快取；metadata 雖在 `:94-97` 記錄 `z_sha`、encoder 與權重資訊，重用分支並未與當前 `z`、`W`、encoder／weights 或檔案 SHA 比對。故同一序列／family 的起點不變，但 preprocessing、權重或 cache 內容改變後，重跑會沿用舊 token，後續 A/B 結果仍可產生而不提示資料不一致。這是 restartable 流程的條件式延後錯誤，尤其可能在程式或模型更新後才顯現。

**重現：**保留由 `z1` 產生的 cache/metadata，使用完全相同 starts、但不同 `z2` 再呼叫 `cached_tokens`；目前分支仍回傳舊 token。**修正：**重用前比對當前輸入與 encoder/weights 指紋、W/starts，並驗證 token 檔案 SHA；不匹配即拒絕快取並重編碼。

### 3. 【低｜事實】PERIOD 的 `--check` 不會核對信賴區間或計數，可能對錯誤結果報零不符

`S12_PERIOD/reproduce_tables.py:79-86` 將 `results.json` 全文序列化後，只檢查每個重算估計值前 12 個字元是否曾出現在全文；沒有對應 scope/contrast/metric 比較，也沒有檢查 lo/hi、n 或 groups。這與檔頭 `:10-11`「比較每個估計與區間」的描述不符；同一估計值若在 JSON 其他欄位出現也可能掩蓋錯誤。

**重現方式：**在隔離副本只改 `results.json` 的 CI 或樣本數、保留估計值，執行 `reproduce_tables.py --check`；目前檢查仍只依估計值字串決定 mismatch。**修正：**解析 JSON，按鍵逐項比較 estimate、CI、n、groups（含容許誤差），並加測「只改 CI／計數必須失敗」。

## 驗證紀錄與限制

- `S12_PERIOD/test_period.py` 通過；`S12_PERIOD/reproduce_tables.py --check` 重算 72 格，現有結果印出 0 個估計值字串缺漏（不代表 CI／計數已驗證，見發現 3）。
- `S12_PROBES/test_probes.py` 未能完成：環境缺 `stumpy`。PREFIX/visual 合成測試未能完成：環境缺 `torch`。未執行任何 GPU／遠端流程。
- 查閱到的 PERIOD 切片索引採 `[0, cut)` 作前綴，完整窗以 `start + W <= cut` 納入；PREFIX F2-PREF 的 Pass A 同樣只累積完全落在 cut 前的窗，未確認此處有越界。以上為程式審查，不等同全套 Stage 12 實驗重跑。
