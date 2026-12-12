# INCART 確認資料協定 v1

日期：2026-12-06  
狀態：**資料取得前凍結；只以本檔 SHA-256 識別版本，不做 Git commit。**  
用途：規定 INCART 公開波形的 label-blind 取得、數值稽核及標註封存流程。這份協定不代表已證明 INCART 與 DEV 在病患層級互斥。

## 一、凍結前來源與重疊判定

### INCART 來源

PhysioNet INCART v1.0.0 說明其包含 75 筆、每筆 30 分鐘、12 導程、原生 257 Hz 的 ECG；75 筆來自 32 個 Holter／病患來源。同一 patient number 的 records 來自同一 Holter。官方 `files-patients-diagnoses.txt`／record metadata 提供 record-to-patient 對應。病患組是唯一統計與拆分單位；同 patient number 的 records 永不跨組。

INCART README 說明 beat annotations 使用標準 PhysioBank 定義，經自動產生後人工校正；定位大致在 12 導程 QRS 中央，但 beat 樣本位置本身未人工校正，可能有少量偏差。只讀取 `.atr` 作凍結後的機械式標註轉換，不以其診斷、節律、註記或任何統計挑選記錄。

### DEV 來源與不能確認的部分

- 本地 `dev_split_v1.csv`、`groups_v1.csv`、`dev_series_v1.csv` 顯示 DEV 包含 TSB-AD-U 的 MITDB、SVDB、LTDB 來源系列，以及 UCR Anomaly Archive 的 ECG 系列；UCR 與 TSB 的部分衍生序列已在 DEV manifest 以數值對應連結。
- TSB-AD 公開說明列出 MITDB、SVDB、LTDB 等來源，但其檔名中的 `id` 不是可直接還原的病患 ID；本地 DEV manifest 也沒有原始 ECG patient crosswalk。
- UCR 官方頁提供 2021 Anomaly Archive 下載，但公開材料不足以確認本地 ECG1–4／衍生 ECG 序列各自的原始資料庫、記錄與病患。因此無法排除其中某些原始 ECG 可能來自其他 ECG 資料庫。
- PhysioNet/CinC Challenge 2021 的公開訓練來源包含 74 筆 INCART 記錄，是原始 INCART 的重包裝／衍生版本；本協定不使用 Challenge 2021 副本。DEV manifest 所列來源沒有 Challenge 2021 cohort 的資料集鍵，但這不等於完整歷史模型曝光稽核。
- INCART 來自聖彼得堡，MIT-BIH 系列來源文件描述為 BIH／Beth Israel 的不同資料來源；這支持「未見相同來源」的判斷，卻沒有跨資料庫病患交叉表可逐人核對。

**結論：**未發現 INCART 與已列 DEV 資料集的直接來源鍵相同；但因 UCR ECG 原始來源與跨資料庫病患身分無法確認，**不能宣稱已證明 patient-level non-overlap，也不能把本資料稱為已驗證獨立確認集**。後續數值 exact／局部相似性檢查只能增加或降低重疊疑慮，不能替代病患 crosswalk。若仍完成取得，僅可報告為外部 ECG domain 的 label-blind 稽核候選；獨立確認資格維持未定。

## 二、協定版本與禁止事項

1. 本文件先於本次 INCART 數值與 `.atr` 取得凍結。其 SHA-256 另記於同目錄的 `confirm_incart_protocol_v1.sha256`。
2. Stage 4 規則禁止 Git commit、push、merge；因此不得依較早口頭／任務文字要求 commit。SHA-256 是本次協定凍結證據。
3. 凍結前不下載或開啟 INCART `.dat`、`.hea`、`.atr`；只使用公開文件與既有 DEV metadata。
4. 凍結後仍不解封、不列印、不統計、不目視檢查任何標註內容；不執行偵測器、評分或繪圖。

## 三、取得與訊號轉換

### 來源與保存

- 只從 PhysioNet 公開 `incartdb/1.0.0` 取得原始資料。
- 數值來源 `.dat` 與必要 `.hea` 放在遠端 `~/core2612/S4_DATA/confirm_incart_v1/raw/`。
- 原始註記 `.atr` 只放在 `~/core2612/S4_DATA/confirm_incart_v1/sealed/annotations/`。原始 `.atr` 與衍生 sealed label 的檔案雜湊只記入 sealed 區域的 hash manifest；公開報告只說明封存規則，不列標註值、統計或 label-derived record 清單。
- 對外的數值 NPZ 只允許以下欄位：`x`、`record_id`、`patient_id`、`fs`、`train_end`。不得包含 label、beat、diagnosis、rhythm、annotation 或其他欄位。
- 遠端只寫入上述 `S4_DATA` 目錄；本機交付只寫入本目錄。

### 固定訊號規格

- 只使用 limb lead II。若 II 不存在，依固定規則以標準 limb leads I + III（Einthoven 關係）在物理單位下重建 II；若 II 與 I/III 成對重建皆不可用，排除該 record。不得依波形品質或標註改選導程。
- 依 `.hea` 的 gain／baseline 將數位樣本轉為 mV；不重採樣、不濾波、不去趨勢、不標準化。
- 僅保留每筆 record 開始後的固定 77,100 個樣本，即原生 257 Hz 的前 300 秒；切片採半開區間 `[0, 77100)`。
- `fs=257`；`train_end=15420`，代表前 60 秒、半開區間 `[0,15420)`。每筆病患群所有 record 各自保存原始 record ID 與 patient ID。
- 若取樣率非 257 Hz、record 短於 77,100 點、指定導程不可用、訊號含非有限值，或裁切訊號為常數，該 record 依 label-free 規則排除。排除原因只記數值／metadata 原因，不讀標註。

## 四、預先固定的 beat-to-point 標註規則

這是本研究的二元異常定義，不宣稱是 INCART 原生 label，也不宣稱 TSB-AD-U 對其 ECG 系列採用相同轉換。

### WFDB beat code → AAMI 類別 → binary target

| AAMI 類別 | WFDB beat code | binary target |
|---|---|---:|
| N | `N`, `L`, `R`, `e`, `j` | 0 |
| S | `A`, `a`, `J`, `S` | 1 |
| V | `V`, `E`, `r` | 1 |
| F | `F` | 1 |
| Q | `/`, `f`, `Q`, `?` | 1 |
| N（其他 bundle／escape） | `B`, `n` | 0 |

只有上表列出的 beat codes 進入分類。WFDB 非 beat 註記（例如 rhythm、signal-quality、waveform marker、comment）不轉為異常。遇到既非已知非 beat 註記、也不在上表的 annotation code，該 record 的 label 轉換 fail-closed 並排除；不得臨時增加 mapping。

### 點標籤區間

1. 在原生完整記錄座標中，依 annotation sample index 對全部已映射 beats 排序；先為每個 beat 建立以相鄰 beats 中點為界的 Voronoi 區間，再裁切到前 77,100 點。首／末 beat 區間延伸至 record 起點／終點。
2. AAMI N 區間標 0；S/V/F/Q 區間標 1。整數中點取 `floor`；區間採半開形式，避免相鄰區間重複計點。
3. 節律字串、診斷文字、非 beat 註記不擴張或覆寫此 beat-level label。
4. 原始 `.atr` 及衍生二元 mask 均在 `sealed/`；轉換程式不得 stdout/stderr 輸出符號、樣本位置、區間、正例數、比例、類別數或依 label 排序的 record ID。只可將 label hash 寫入 sealed manifest。

### 預先固定的 label-based 排除

- 為保證 60 秒前綴可作正常訓練前綴，若任何 binary-positive beat interval 與 `[0,15420)` 相交，機械式排除該 record 的數值 NPZ 與 sealed label。
- 不因 `[15420,77100)` 的正例數、比例、事件長度、事件位置或偵測結果排除 record；不得以這些內容挑選序列。
- annotation 無法讀取、record/sample 時軸不合法、或出現未知 annotation code 時 fail-closed 排除。排除清單與原因留在 sealed，不輸出 label-derived 數量或 ID。

## 五、凍結後的 label-blind 稽核

### 數值完整性

只報告公開數值／metadata 的記錄數、保留數、長度、取樣率、非有限／常數訊號、lead fallback 次數、病患 group 數與檔案 hash。不得由 `.atr` 產生或報告任何 label 統計；label-based 前綴排除只在隔離程式內機械執行，不向 stdout、公開 manifest 或報告暴露逐筆結果或數量。

### DEV signal overlap

只讀 DEV 數值 `x`，不讀 DEV label。執行並分開記錄：

1. 全序列 canonical raw SHA-256 exact 比對。
2. 全序列 z-normalized canonical hash 比對（只適用相同長度）。
3. 256 點局部視窗、stride 16 的 z-normalized 量化 hash 候選；對候選以原始／局部 z-normalized RMSE ≤ 0.015 驗證。跨取樣率或衍生加工可能使此檢查漏報；因此「無命中」不得解讀為病患或來源獨立的證明。

不得將 signal overlap 結果與標註內容連結；不畫圖、不跑模型、不評分。

## 六、公開來源

- PhysioNet INCART v1.0.0：<https://physionet.org/content/incartdb/1.0.0/>
- INCART README：<https://physionet.org/content/incartdb/1.0.0/README>
- INCART record/patient metadata：<https://physionet.org/content/incartdb/1.0.0/files-patients-diagnoses.txt>、<https://physionet.org/content/incartdb/1.0.0/record-descriptions.txt>
- PhysioBank annotation code definitions：<https://archive.physionet.org/physiobank/annotations.shtml>
- TSB-AD sources and curation disclaimer：<https://github.com/TheDatumOrg/TSB-AD>、<https://thedatumorg.github.io/TSB-AD/>
- UCR Anomaly Archive official page：<https://www.cs.ucr.edu/~eamonn/time_series_data_2018/>
- PhysioNet/CinC Challenge 2021 source description：<https://physionet.org/content/challenge-2021/1.0.0/>；record-level duplicate/provenance limitation also cross-checked against ECGBench documentation: <https://search-ihi-ecgbench.static.hf.space/datasets/physionet-cinc-challenge-2021.html>

## 七、凍結例外與狀態

在核對官方 record-to-patient metadata 時，曾意外將該文字檔中部分診斷 metadata 顯示於工作輸出；未下載或讀取任何 `.atr`，也未以診斷 metadata 選擇 record。此為流程暴露，故不得宣稱「從未接觸任何診斷資訊」。本協定的 annotation label-blind 限制仍適用於後續原始 `.atr` 與衍生 beat labels。

**最終資格：**協定已凍結；資料取得後只可做此文件規定的 label-blind 流程。病患層級與 DEV 的完全互斥仍未證實；在取得任何進一步跨資料庫 patient crosswalk 前，INCART 不得被宣稱為「已驗證獨立確認集」。
