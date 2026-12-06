# INCART 公開資料取得與 label-blind 稽核報告 v1

日期：2026-12-06  
狀態：數值資料已取得並完成稽核；原始註記與衍生 labels 保存在遠端 `sealed/`。**未證明與 DEV 病患層級互斥，因此不是已驗證獨立確認集。**

## 摘要

1. 【事實】取得 PhysioNet INCART v1.0.0 的 75 筆記錄；官方 record-to-patient 對應為 32 個 patient groups，同病患記錄固定同組。
2. 【事實】75/75 筆數值波形通過 label-free 檢查：原生 257 Hz、每筆裁切 77,100 點、前綴 `train_end=15,420`；全有限、非恆定，均使用 lead II。
3. 【事實】數值 NPZ 只有 `x`、`record_id`、`patient_id`、`fs`、`train_end`；未放入任何 annotation 或 label 欄位。
4. 【事實】對 DEV 的 1,120 條 `x` 序列，raw／z-normalized 全序列 exact 命中皆為 0；未找到符合既定長段 window-link 門檻的局部連結。
5. 【事實】原始 `.atr` 分開保存在 sealed；凍結後由隔離程式機械產生 sealed labels。未由人解封、檢視、列印或統計 label 內容。
6. 【推論】本次訊號比對未發現直接數值重疊，但不能證明資料來源或病患身分互斥。
7. 【事實】UCR ECG1–4 的原始 record／patient provenance 與跨資料庫 patient crosswalk 未能確認；INCART 不得宣稱為獨立確認集。
8. 【流程例外】核對官方病患對照 metadata 時，曾有部分診斷 metadata 意外顯示於工作輸出；未據此選記錄。beat-level `.atr` 仍只由程式轉換，未人工讀取。
9. Stage 4 明文禁止 Git commit；protocol 以 SHA-256 凍結，沒有 commit、push 或 merge。
10. 此結果不改變既定來源角色：MCM 為次要領域來源，PSM 僅保留紀錄。

## 1. 凍結協定與預先來源查核

取得 INCART 資料前，先建立 `confirm_incart_protocol_v1.md` 並記錄：

`9eef3d17773f2c130cbd66f26dc5552a29ffc67c2ef1c65ed234e6e0cc130997`

hash 記錄在 `confirm_incart_protocol_v1.sha256`。協定固定來源、分組、導程替代規則、257 Hz、77,100 點裁切、60 秒 `train_end`、AAMI-style beat mapping、beat-to-point 區間及 label-based 排除規則；未依標註內容修改任何選擇。

PhysioNet INCART v1.0.0 文件說明資料含 75 筆、每筆 30 分鐘、12 導程、257 Hz，抽自 32 個 Holter／病患來源；同 patient number 的 records 來自同一 Holter。official record/patient metadata 用來建立 patient groups。INCART 來自聖彼得堡；MIT-BIH 系列來源文件描述為 BIH／Beth Israel。未找到兩個來源間的 patient crosswalk，因此來源機構不同只能支持「未見相同來源」，不是逐人不重疊的證明。

DEV metadata 顯示下列 ECG 來源：

| DEV 來源家族 | 系列數 | provenance 查核 |
|---|---:|---|
| TSB-AD-U / MITDB | 8 | benchmark source family 可辨；檔案 `id` 不提供原始 patient ID |
| TSB-AD-U / SVDB | 20 | benchmark source family 可辨；無跨資料庫 patient crosswalk |
| TSB-AD-U / LTDB | 9 | benchmark source family 可辨；無跨資料庫 patient crosswalk |
| UCR ECG1、ECG2、ECG3、ECG4 | 2、2、4、8 | UCR 官方頁可確認 archive 身分，但不足以確認各 ECG1–4 的原始記錄／病患 |
| UCR NOISEECG4、sel840mECG1、sel840mECG2 | 1、2、2 | 個別原始 patient provenance 未確認 |

另有一項 DEV 內部來源連結：UCR 的 `mit14046longtermecg` 序列與 TSB-LTDB 衍生系列在 DEV manifest 有 91,200 點 exact common prefix。這證明此 UCR/TSB 系列存在數值來源連結，但不提供與 INCART 的跨庫病患對照，也不代表 ECG1–4 都有相同 provenance。

PhysioNet/CinC Challenge 2021 公開來源包含 74 筆 INCART 記錄，是可能的重包裝／重複暴露路徑；公開 cross-check 指出其為原始 75 筆中的 74 筆。DEV manifest 沒有 Challenge 2021 cohort 的資料集鍵，也未發現 INCART 的直接來源鍵；這是 manifest 層級查核，不是全歷史或模型預訓練曝光證明。

**來源判定：**未發現 INCART 與列出的 DEV ECG 資料有直接來源鍵相同或本次數值比對命中；但 UCR ECG 原始來源未明，且不存在可核對的跨庫病患 crosswalk。因此，**未能確認 patient-level non-overlap**。INCART 目前只能列為外部 ECG domain 候選，不得宣稱已驗證獨立確認。

## 2. 取得、封存與固定訊號轉換

公開來源為 PhysioNet `incartdb/1.0.0`。初次串列下載在 52 筆後遇 HTTP 502；保留既有完成檔，改以不覆寫、有限次重試續傳，最終取得官方清單 75 筆、150 個 `.dat/.hea` 檔及 75 個 `.atr` hash。

- 數值 `.dat/.hea`：遠端 `~/core2612/S4_DATA/confirm_incart_v1/raw/`
- 原始 `.atr` 與衍生 labels：遠端 `~/core2612/S4_DATA/confirm_incart_v1/sealed/`
- 數值 NPZ：遠端 `~/core2612/S4_DATA/confirm_incart_v1/numeric_npz/`
- label-free manifest／稽核輸出：遠端 `~/core2612/S4_DATA/confirm_incart_v1/metadata/`

lead II 在 75 筆皆可用，故沒有觸發預先指定的 I+III 重建替代。依 WFDB gain/baseline 轉成物理單位；不重採樣、不濾波、不去趨勢、不標準化。所有輸出固定取 `[0,77100)`，`fs=257`，`train_end=15420`。每個 numeric NPZ 只包含五個協定欄位，抽查的欄位清單為 `fs, patient_id, record_id, train_end, x`。

`numeric_npz/` 是在任何 label-based 篩選前建立的 label-free 候選波形集合；不要把其數量解讀為通過 sealed eligibility filter 的最終數量。凍結規則的逐筆可用／排除資訊只留在 sealed，不在本報告揭露。

INCART README 說明 annotation 依標準 PhysioBank beat definitions，自動產生後人工校正；位置大致在 12 導程 QRS 中央，但 beat 樣本位置未人工校正，可能有少量偏差。凍結協定將 AAMI-style N 作 0、S/V/F/Q 作 1，並以相鄰 beat 中點形成非重疊點區間；此為本研究預先聲明的二元轉換，不是 INCART 原生 label，也不宣稱與 TSB-AD-U 的 ECG label construction 相同。完整 mapping 與排除規則見凍結協定。

label-based 前綴排除與未知 code fail-closed 僅由隔離轉換程式機械處理；其逐筆名單留在 sealed。本報告不列被排除的 record、label-derived usable 數量、類別數、正例數、比例、事件長度或位置。

## 3. Label-free 數值完整性及 DEV overlap

| 檢查 | 結果 |
|---|---:|
| 官方 records / patient groups | 75 / 32 |
| Numeric NPZ 候選 | 75 |
| 完整來源 record 長度 | 462,600 samples × 75 |
| 固定裁切長度／取樣率 | 77,100 samples / 257 Hz |
| Lead II／I+III fallback | 75 / 0 |
| 非有限／常數裁切訊號 | 0 / 0 |
| DEV 數值 `x` 序列 | 1,120 |
| Full-series raw exact / z-normalized exact | 0 / 0 |
| 符合長段條件的 DEV local-window links | 0 |

局部相似性稽核使用 256 點視窗、stride 16、z-normalized 0.01 量化 hash、RMSE ≤ 0.015；沿用既有 Stage 4 規則，至少 4 個對齊視窗且跨度至少 304 點才列為 link，reference bucket 超過 50 條 DEV 序列則忽略。**0 links 只表示未發現符合此門檻的長段連結，不表示所有短視窗都不存在相似形狀，更不是病患互斥證明。**本方法未做跨取樣率重採樣比對，衍生／重採樣資料仍可能漏檢。

DEV NPZ 稽核只開啟 `x` member；沒有開啟 DEV labels。沒有執行 detector、評分、繪圖或 GPU encoding。

## 4. 標註封存與流程例外

原始 `.atr` 留在 `sealed/annotations/`，原始標註 hash manifest 亦在 sealed；凍結後的 isolated script 僅按協定把 beat annotations 機械轉成 sealed binary mask，並在 sealed manifest 保存 hash。程式只輸出固定完成訊息；人未解封或檢視 label arrays、annotation symbols、label manifest、排除名單或 usable-record 清單。本報告只列 sealed manifest 的檔案 hash，不列任何 label-derived 統計。

**流程例外：**在凍結前核對官方 `files-patients-diagnoses.txt` 以建立 record-to-patient 對照時，工具輸出意外包含該 metadata 檔部分診斷描述。這是診斷 metadata 暴露；沒有用來挑選記錄，當時尚未取得或讀取 beat-level `.atr`。凍結後只由隔離程式機械轉換 `.atr`，未人工檢視；後續亦不再檢視診斷欄。故本報告不宣稱「完全未接觸任何診斷資訊」，只說明 beat annotation 依規定封存及機械處理。

## 5. 重現性、hash 與資源

| 物件 | SHA-256 |
|---|---|
| 凍結協定 `confirm_incart_protocol_v1.md` | `9eef3d17773f2c130cbd66f26dc5552a29ffc67c2ef1c65ed234e6e0cc130997` |
| 遠端 acquisition manifest | `107b038b2738b31813f6e764ec847eb0d193f85b0513f5ff550eee8c8d006201` |
| 原始 `.dat/.hea` hash 清單檔 | `78ace4088f98c90747969c64e036b8aead71f0c1b798508abf75667921131f8b` |
| sealed 原始 `.atr` hash 清單檔 | `13fb982d314cbba023870125e8aa2fe6ecbd498ce71a1931d79658ad370f58bb` |
| Numeric manifest | `67c3acb7ce58df7497793db9d69f80b773e57f6e116431bc32e537389c79b4fa` |
| Numeric series manifest | `140366a457d8caca35751bf4392c325206067182b29e22cd6c81b24f6f134507` |
| DEV overlap audit JSON | `24bc297cbf25d1e61df140a3aeaef394c4b1dc5f18445db2c5fdc18aa6037dad` |
| sealed 衍生 label manifest（僅 manifest hash） | `42690845ae39c549e84124a85d1018b8f6675558c599dba6dc9575becc178425` |

程式 SHA-256：

| 程式 | SHA-256 |
|---|---|
| `acquire_incart_v1.py` | `e407c075abd77edb3d5e9cec261d0e170aeb94cd71c46b5fa1ad2870fdc24a13` |
| `build_incart_signals_v1.py` | `2bec90efd32805410ea0c938053e02c0aefe495a7281efb7f37e95b309b3a56e` |
| `audit_incart_values_v1.py` | `7d3be4fe4a3d7efc7fc288ccf3606df532f239af7c3cccc879a2de4b8425c1be` |
| `seal_incart_labels_v1.py` | `ea8705cf8b32fc81e8aacb9cc1ba4ed0b0f1dfe98a5881b536b5a185c0c31d93` |

Runtime：Python 3.12.3、NumPy 1.26.4、pandas 2.3.3、SciPy 1.16.3、WFDB 4.2.0。所有遠端 CPU 工作以 `nice` 和 2 個數值運算 threads 執行；numeric build peak RSS 約 206 MiB、overlap audit 約 1.62 GiB、sealed conversion 約 103 MiB。未使用 GPU，未干擾 vLLM。

## 6. 結論分級

### 【事實】

- PhysioNet v1.0.0 來源檔已依協定分置；75 筆數值裁切與 metadata 通過 label-free 完整性檢查。
- 本次 exact raw/z-normalized DEV 比對為 0，符合長段門檻的局部 links 為 0。
- 原始 annotation 與衍生 binary labels 均留在 sealed；報告沒有輸出標註內容或 label-derived 統計。
- Stage 4 指令禁止 Git commit；凍結證據是協定 SHA-256。

### 【推論】

- 未見 direct source key 或本次數值比對重疊，但 UCR ECG1–4 provenance 未明、跨資料庫沒有 patient crosswalk，不能確認 patient-level non-overlap。
- 因而 INCART 目前不能作為已驗證獨立確認集；即使後續使用，也需以外部 ECG domain 候選和明確限制報告。

### 【假說】

- 不同來源機構可能代表不同病患族群；沒有跨庫身分資料，不能據此排除偶然病患重疊。
- 數值相似性檢查未命中不排除重採樣、裁切或衍生轉換造成的漏檢。

## 7. 公開來源

- PhysioNet INCART v1.0.0、README、record/patient metadata：<https://physionet.org/content/incartdb/1.0.0/>、<https://physionet.org/content/incartdb/1.0.0/README>、<https://physionet.org/content/incartdb/1.0.0/files-patients-diagnoses.txt>
- INCART ODC-By 1.0 metadata：<https://registry.opendata.aws/incartdb/>
- PhysioBank annotation definitions：<https://archive.physionet.org/physiobank/annotations.shtml>
- AAMI beat-grouping convention background：<https://arxiv.org/abs/1810.04121>
- TSB-AD source／curation disclaimer：<https://github.com/TheDatumOrg/TSB-AD>、<https://thedatumorg.github.io/TSB-AD/>
- UCR Anomaly Archive 官方頁：<https://www.cs.ucr.edu/~eamonn/time_series_data_2018/>
- PhysioNet/CinC Challenge 2021：<https://physionet.org/content/challenge-2021/1.0.0/>；INCART cohort 重包裝查核：<https://search-ihi-ecgbench.static.hf.space/datasets/physionet-cinc-challenge-2021.html>
- 本地 DEV source/group 證據：`stage4/data_manifests/dev_series_v1.csv`、`groups_v1.csv`、`dev_split_v1.csv`、`exposure_registry_v1.csv`。
