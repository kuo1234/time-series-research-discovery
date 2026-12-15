# P4-A8 B／A9 §4 來源隔離重跑

正式串接於 lab `~/explore_2612/S7_SRC_RERUN/`，控制程序 PID 155975。
主分析後依序跑代理版；兩版所有神經網路訓練、推論與重播都綁定同一張 RTX A6000
（UUID `435baf75-3497-a163-6ec6-695e4abcc99e`）。Phase 1 選擇、LEN 樹、
秩運算、官方平行 harness、bootstrap 也在 lab。`STATUS.json` 與 `run.log` 記錄進度。
此處記錄開跑檢查，並非正式結果。

## 凍結與複審 §3 對照

`python3 -B groups.py --freeze` 生成 `stage4/data_manifests/groups_v2{,_proxy}.csv`
及各自的 `.sha256`；已存在時只核對。保留 v1 的 1,120 列供追溯，**只讀
`retained_id` 非空的列作分析名單**。先沿用 Phase 1 的 lineage 和零事件排除，
再排除主分析的 27 條 OPPORTUNITY。v1 組與 SMD 機器、Exathlon 推定 trace
取傳遞閉包，每個連通組件取字典序最小 v1 組 ID，沿用 `fold_for_group`。
SMD 的一條部分吻合已有同 v1 組的完整命中，不增加連結。敏感度版另依
`[T, 全部事件區間]` 的 SHA 分為八種完整標籤代理，不能視為已證實的受試者。

| 版本 | 條／組 | 折 1 | 折 2 | 折 3 | 折 4 | 折 5 | 相對 v1 換折 |
|---|---|---|---|---|---|---|---|
| 複審預檢 | 559/226 | 109/51 | 156/42 | 117/48 | 115/41 | 62/44 | 48 |
| 主分析 | 559/226 | 109/51 | 156/42 | 117/48 | 115/41 | 62/44 | 48 |
| 代理版 | 586/233 | 111/52 | 156/42 | 122/50 | 128/42 | 69/47 | 59 |

主分析與複審無差異，包括 260 個原組、5 個合併後跨舊折的組。`python3 -B groups.py`
重建核對並輸出 `splits.jsonl`：每版五個外折、各外折內其餘四折的留一檢查、
MSAD 原 `validation_split` 早停集，v1 組、來源鍵與 v2 組交集皆為零。
Phase 1 實際採外折內訓練組 bootstrap，沒有另加內層 CV。kuo 與 lab 的切分一致。

## 開跑證據

- `verified.json`：rsync 轉入 18.61 GB，9,390 個檔案與 kuo 的 `inputs.sha256`
  逐檔吻合。16.43 GB 的 589 份 token 用唯讀 memmap，完整收據驗證後才縮到分析名單；
  原始序列與標籤 586 條、PT 586 條逐值核對。六路、R×T7、H1/H2 及重新組合的
  fusion 依原 ledger 核對 15,991 筆。PT 不加入訓練。各階段分程序釋放記憶體，
  評估最多 10 個單執行緒 CPU worker，與 CUDA 訓練程序分開。
- `smoke_a9.json`：使用凍結主分析全部 559 個 ID、實際來源、折與家族，
  替換為合成 360 點資料、token 與專家分數，各臂 3 種子、1 epoch。
  `inputs.dataset` 讀凍結名單，不呼叫舊 P4、MSAD 正式 loader。
  原 Phase 1 選擇器五折皆選 R1a；逐折逐 ID 核對新 Phase 1、P2、P4 的
  兩槽分數位元 SHA 和訓練 scaler。刻意代入舊 B0 選擇、竄改測試折專家分數皆遭拒。
- 逐折比對 Phase 1 實際訓練 ID、15 個 P2 及 30 個 ROUTE／SERIES scaler、
  15 個 MSAD fit／早停集、LEN、Vote、所有評估 ID；交集及名單外 ID 均為零。
  快取拒絕名單外鍵。合成測試已產生同折 `MSAD-Vote_minus_P4-LEN` 的
  VUS-PR 和 AUC-PR；正式兩版 `result.json` 同樣輸出此配對與 A8 對比、
  分層及舊結果並列，組等權、10,000 次、seed 202712151145。A3 依原門檻重播。
- lab 專用 venv：Python 3.12、torch 2.13.0+cu130、NumPy 1.26.4、
  pandas 2.3.3、scikit-learn 1.7.2、SciPy 1.16.3、TSB_AD 1.5。
  在新目錄依序用 `bash code/stage7/agents/S7_SRC_RERUN/start.sh verify`、
  `smoke`，再 `nohup setsid bash code/stage7/agents/S7_SRC_RERUN/start.sh launch >run.log 2>&1 </dev/null &`。
  正式程序啟動時再次核對輸入與合成通過收據；已有輸出目錄會拒絕重建。
