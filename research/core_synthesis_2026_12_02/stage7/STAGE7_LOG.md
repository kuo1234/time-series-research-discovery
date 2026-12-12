# Stage 7 日誌（主模型）

## 2026-12-10
- 5 條序列的 pilot：視覺計分與 H 的續跑都完成；B0 parity 在 900k 序列失敗（差 1.49e−6，容差 1e−6）。
- 診斷：S4 原始路徑能逐點重現自己的值；S7 有系統性的單向偏差（36 萬點相等、54 萬點較高、0 點較低）。判定為 S7 路徑的錯誤，正在定位與修正。
- **流程變更（Owner 指示加快）**：
  - S7_P1 的修正不再等 Sonnet 差異審查（以前每次修改都有）。修正後重跑 pilot 的 parity；全部通過就直接開始全池 589 條 encode，最多 3 個 slot 並行。
  - 全池 parity 若有個別 ID 未通過，依 S7-A5 的 2% 規則處理。
  - 候選指標的解鎖仍由主模型簽發解鎖檔，前提是全池 B0 parity 通過。

## 2026-12-10 EDB 標籤契約稽核：**PASS**（S7-EDB-A1；凍結入口只執行一次）
- 合格記錄 89 筆；排除 11 筆，占 12.36%，低於 20% 門檻：
  - 歧義 8 筆：非影子的 NOTE episode 6、區間外極值 2；
  - 未配對 3 筆。
- 有效受試者群 **62**（≥ 30，不加 `EXPLORATORY_` 前綴）。
- 沒有新樣式；沒有非 0 通道的 `s`／`T`。
- 無目標標記的記錄 9 筆；含 n = 1 標記的記錄 72 筆。
- 收據鏈：ingress 的 header SHA `edca6aad…` → E1-B 重新產生後為 `1948710c…`，由主模型裁定有效。標註雜湊清單與 ingress 收據相同，89/89 個 `.atr` 雜湊相符。
- 稽核之前有兩次包裝腳本的預檢失敗（欄位名稱錯誤；收據鏈不一致），都發生在呼叫凍結入口之前，沒有產生分類結果，已記入保管區 ledger。第二次失敗時是否讀過 `.atr`，保管人無法確定，已照實記錄。
- 彙總副本：`agents/S7_EDB/s7_edb_audit_summary_v1.json`。
- **下一步**依 `PREREG_S7_EDB.md` §6：
  - 名冊依 Stage 7 重新判定；
  - 分段匯出工具；
  - 等 DEV 判定與最終組合凍結之後，才進行分數凍結與解封。

## 2026-12-10 B0 偏差的根因與 EDB 工具
- **B0 單向偏差的根因**：S4_BENCH 的 x30 有一個怪異行為。
  - 每個 query 要取幾個參考，用 float32 的 ceil(有效數 × .3) 計算，例如 1,500 × .3 在 float32 下會得到 451；topk 的容量卻用 Python 的 `math.ceil`，得到 450。
  - 兩者不一致時，S4 只加總 450 個距離，卻除以 451；S7 原本加總 451 個、除以 451。所以 S7 只會偏高。
  - B0 的定義就是 S4_BENCH 官方的 PCW_x30，所以 S7 改為逐位元重現這個行為（`x30_patch_reduce` 與 `x30_patch_reduce_many`）。所有使用 x30 的 S7 臂共用同一個函式，定義保持一致。
  - 這個怪異行為對科學判讀的影響極小：在 900k 序列上，VUS-PR 只差 1.5e−6。
  - 修正後 pilot 重新 encode，並重跑 parity。
- **EDB 名冊與工具**（未匯出、未評分、未解封）：
  - Stage 7 名冊：89 筆、78 個 metadata 群，只含 metadata 欄位。
  - 兩個血緣欄位全部是 UNKNOWN。589 條選擇池中仍有 6 筆 LTSTDB 檔名線索與 1 筆 TSB-LTDB 家族記錄，與 EDB 的逐筆交叉表未閉合，所以「選擇池不含 EDB 衍生內容」無法證明。這維持 `TRANSFER_` 前綴，也代表不能使用「從 ECG 轉移」的語氣。
  - 分段匯出器 `f4630573…`、保管區評估器 `d996f540…` 已凍結；33 項合成測試通過。

## 2026-12-10 全池 encode 啟動
- `S7_P1/` 的程式樹已凍結，SHA-256 `08e35c1d6c1edc08a2e7b2e7e76ab1cf5b8834d9cea9da7bc0a07b703192592a`。執行層腳本一律放在此目錄之外。
- 先前的重試 retry5～retry8：retry5 因 helper provenance 過舊而作廢；其餘都在計分前就失敗。紀錄都保留。
- 依 Owner 加快的指示，不再單獨重跑 pilot 的 parity（上一版 pilot 5/5 通過，最大差 5.55e−17）；pilot 的 5 個 ID 會在全池 parity 中一起檢查。
- 流程：全池 589 條 encode（retry9）→ H 的 CPU 續跑 → 全池 B0 parity，依序自動進行。

## 2026-12-11 依 R11 更正
- **parity（R11-5E）**：撤回「全池 parity 若有個別 ID 未通過，依 S7-A5 的 2% 規則處理」。S7-A5 的 2% 只適用於候選官方指標的共同失敗 mask；**B0 parity 必須 589 列全部通過**（與現行 S7_A4 程式一致）。「前一版 pilot 5/5 通過」不等於最新程式樹已通過，必須以最新樹的全池 parity 為準。
- **x30（R11-5A）**：「影響極小」只描述已檢查的那條 900k 序列。同一個函式也用在 R1b 的區塊距離；小參考池時分數縮放差可達 6.25%（例如 n = 50）。主要結果保留 legacy 相容的計算；開跑前另外寫定每個臂容量與分母不一致的 query 比例（描述性）。repaired-x30 敏感度**不執行**，因為 store 只存點分數，無法重建；結論據此限定，不宣稱排序穩健。
- **EDB 有效群（R11-6G）**：62 是稽核摘要中的有效群數，依 E1-E 第 7 點（< 30 為 INSUFFICIENT、30–39 加 `EXPLORATORY_`），所以 62 ≥ 40，不加前綴。這不是保證的評估 n：還要扣掉沒有混合段或計分失敗的群。若 σ = .10，對真差 .02 的檢定力只有約 35%。

## 2026-12-11 kuo 資源規則更新（Owner 同意）
- vLLM 近期不啟動：取消 RAM 閘門，只保留防 OOM 的底線（可用 ≥ 6 GiB 才啟動新程序，< 4 GiB 時暫停）；GPU 比例總和 ≤ 0.95。
- GPU 程序上限從 6 放寬到 **10**。slot0–5 優先給 Stage 7 Phase 1 的全池 encode（凍結的 `S7_P1/` 可能只接受 0–5）；W2-R、E1 補充分析與 Phase 2 改用新的 slot6–9。
- W2-R 持有的過期 slot1 鎖（PID 507365 已不存在）由 W2-R 自行釋放。

## 2026-12-11 R12 的處理與 Owner 決定
- **Owner：「不接受變成理論型的論文」**。論文是方法論文：ViT4TS++ 的自然任務效能（DEV 巢狀＋EDB 外部轉移）是主結果。
- **依 R12 的修正案**（全部早於任何 Phase 1 候選指標與 Phase 2 數字）：
  - **S7-A6**：第 10 個綁定是依賴與環境收據；全池 B0 parity 必須 589/589；Eva 343 共同有效集合；只做一次正式執行，外部控制器的 SHA 要記入。
  - **S7-P2-A3**：勘誤 RR 的措辭；判定採 harm-first，NaN 一律 fail-closed；端到端的巢狀標籤置換測試；必報 P2 − B0、P2 − APP、P2 − gate-only。
  - **S7-EDB-A6**：EDB 受測系統的選擇表。
    - P2 路徑需同時滿足：`READOUT_EFFECTIVE`、P2 − B0 達 `COMBINATION_EFFECTIVE`、UCR 守衛、INCART 守衛。
    - P2 路徑不成立，就看原本的 P1 資格；兩者都不成立則 BLOCKED。
    - 另含 R12 §7 的保管、路徑、MDD 與時序補充。
- **新增 Phase 3（創新讀出）**：同一個 589 巢狀框架，以 P2 為對照。設計中，預登記會在任何 Phase 1 候選指標之前寫定，同時把 P3 路徑併入 EDB 選擇表。

## 2026-12-12 全池 encode 完成，但收尾檢查擋下來源不一致
- retry10e 的全池 encode 約在 2026-12-12 00:15 UTC 完成，比原先估的晚。
- 無人值守的收尾腳本在第一步就 FAILED，這是設計上的 fail-closed：
  - **589 個檢查點中，585 個屬於凍結的 S7_P1 程式樹 `08e35c1d…`**；
  - **4 個 pilot ID 的檢查點屬於凍結之前的程式樹 `1a0d2c70…`**：`331_UCR_id_29`、`819_Exathlon_id_10`、`004_UCR_Anomaly_DISTORTEDBIDMC1`、`101_UCR_Anomaly_NOISELab2Cmac011215EPG4`。全池 encode 時因為這些 ID 已經有檢查點，就直接沿用了。
  - 原 workflow 的 H 續跑也沒有真正開始：controller 啟動時缺少執行期檔案，屬於工具錯誤。
- **處置**（主模型核准）：
  - 舊檢查點搬到 `superseded_tree_1a0d2c70/` 保留；
  - 只用凍結的程式樹重新 encode 這 4 個 ID，新舊差值只作揭露；
  - 修正 H controller 的啟動錯誤後，執行 H 的 CPU 續跑；
  - 接著做全池 B0 parity（必須 589/589）、資料收據與環境收據，停在解鎖之前。
- 沒有計算任何候選指標。S7-A6 第 5 點（不得混用不同 retry 的產出）正是防這種情況；收尾檢查發揮了作用。

## 2026-12-12 Phase 2 外觀專家 token 已在 kuo 上就緒
- lab2 上的 encode 完成 589/589，總收據稽核完成（aggregate `b835ea26…`、audit `5ea376f2…`）。
- **傳輸方式**（Owner 同意）：在 kuo 上產生專用金鑰 `~/.ssh/id_ed25519_kuo_to_lab2`，加進 lab2 的 `authorized_keys`（原檔已備份），由 kuo 以 rsync 直接從 lab2 拉取，約 110 MB/s。原本經本機中轉的方式只有約 2.7 MB/s，已經停止。
- 在 kuo 上核對：封包大小 16,442,408,960 bytes、archive SHA `5c90e038…`、aggregate 與 audit 兩份收據都是 589/589，全部吻合。解開在 `~/core2612/S7_P2_A3_tokens_kuo_20261211/`。兩個中斷留下的舊 `.part` 已刪除，大小記錄在 `direct_pull_cleanup_20261212.json`。
- Phase 2 的訓練仍要等 Phase 1 解鎖並跑完巢狀選擇。

## 2026-12-12 Phase 1 解鎖並啟動唯一一次的正式巢狀執行
- S7-A7 套用後，S7_A4 程式樹 SHA 為 `0b056812…`（commit `cec844d`），部署到 kuo 後 17/17 檔案逐檔一致。
- 全池 B0 parity 的檔案（2026-12-12 15:08，重新 encode 之後）：589/589 passed，SHA `d12c046e…`。
- 主模型以 `main_model` 身分簽發解鎖檔 `agents/S7_RUN/unlock/phase1_unlock.json`（SHA `fce6244f…`），綁定 10 個值；執行紀錄為揭露用，有 21 個警告。
- 正式執行已在 kuo 上以 `nohup` 啟動（PID 1069322），輸出寫入 `a4_unlock_prep_4a71501/formal-output/`；只執行這一次。

## 2026-12-12 晚間：無人值守的主線串接（Owner 斷網期間）
- **Phase 1 正式執行**：kuo PID 1069322（21:40 時已執行約 5 小時）。
- **P2 串接**：PID 1437419／1437420，狀態檔 `~/core2612/S7_P2_RUN_20261212/STATUS.json`；目前 `WAIT_PHASE1`，合成資料的端到端空跑通過。
- **P3 串接**：PID 1436994，狀態檔 `~/core2612/S7_P3_RUN_20261212/STATUS.json`；目前 `P3_WAITING_P2`。CUDA 耗時基準通過：RANK 1.035 倍、PATH 1.090 倍，上限 1.5 倍。
- 其他在 kuo 上的程序：ALIGN PID 1421746（等 P2／P3 放行）、W2-R 分析 PID 1414877（只用 CPU）、方向 A 的 A7 等待器 PID 1422045。
- 每一步失敗就停下並寫入狀態檔，不重試。
