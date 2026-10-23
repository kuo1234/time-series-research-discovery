# SWaT Kaggle 來源決定

2026-10-23：owner明確指示「swat 先使用kaggle版本即可」。依此改採 `yeeeaten/swat-a1` **version 1**，只取 `SWaT_Dataset_Normal_v1.xlsx` 與 `SWaT_Dataset_Attack_v0.xlsx`。選擇基於P1b已查庫存／版本與所需normal/attack檔名，不依模型成績選擇。

這項owner決定取代「必須先取得官方申請紀錄才可使用Kaggle來源」的工作流程限制；不再以等待iTrust申請作為本次取得阻擋。鏡像再散布資格與官方binary等價性仍 `UNVERIFIED`，兩者與owner採用來源的決定分開記錄。raw/xlsx/解包資料保留本地、不進Git；不代用戶接受網站條款、提交申請或發布資料曲線。

限定取得與來源檢查：總network payload≤512MiB、raw+暫存≤2GiB，每檔單次HTTP，版本固定、大小核對、逐檔SHA-256，無自動重試／無換鏡像。環境只用CPU；本次不執行CLIP/ViT/VLM、GPU、模型推論或訓練。這是取得兩個指定檔及有限header/schema查閱，並非完成新protocol的normal fit／完整label audit／saturation／geometry gate。

來源檔案大小預期為 Normal_v1 130,566,907 bytes、Attack_v0 116,016,616 bytes（合246,583,523 bytes）；HTTP傳回可能另有archive壓縮，傳輸與解包bytes分別記錄。檔案SHA只識別本次Kaggle來源，不能稱官方checksum。

歷史P0、SMD P1及P1b當時查核結果保存；本檔是新的來源決定，不把未執行的資料／模型gate改成PASS。後續新preflight依 `SWAT_PAIR_WINDOW_V1_DESIGN` 的物理pair、split、fit-only scaling及無偏窗口方案另行執行，禁止以attack labels挑成功片段。

## 取得與有限查閱結果

已完成一次取得：Kaggle public endpoint明確指定 `datasetVersionNumber=1`，兩檔HTTP200、直接XLSX，未下載Normal_v0／整包。總傳輸 **246,583,523 bytes（235.16MiB）**，與預期檔案大小一致；每檔一次request、無重試。資料在本工作樹的ignored `experiments/swat_kaggle/inputs/`，取得ledger另存可審核副本，不含raw rows。

| 檔案 | SHA-256（本次Kaggle檔案，非官方驗證） |
|---|---|
| Normal_v1 | `fb7bb0a9c10f86ad29d8f2ae4fd09284e7db70c76350f5b2afcca58d9ace6c49` |
| Attack_v0 | `6cc72c24425453879bac1565cae4c6f35ad585a578510ab2a27b325d1bac2e8d` |

bounded header inspection確認兩檔第一張sheet的第2列均有53欄：timestamp、51個process tags、Normal/Attack欄；FIT101/LIT101存在。Attack宣告dimension=`A2:BA449921`，Normal=`A1:BA495002`；只記workbook宣告範圍，**沒有全檔掃描證明實際row數、timestamp連續性、缺值、正常性或標籤分布**。未讀worksheet data rows的attack label值。

第一次header檢查因「前128個shared strings包含header」假設錯誤而停止；錯誤保存在 [header_inspection_attempt1.json](../experiments/swat_kaggle/header_inspection_attempt1.json)。修正為讀取≤64MiB的sharedStrings metadata表、只保留tag/header名稱，再驗證前2列worksheet header；不改資料、窗口、pair或參數，也未往worksheet data rows尋找合適header。最終 [header_inventory.json](../experiments/swat_kaggle/header_inventory.json) 保存結果。

證據語義補充：sharedStrings dictionary在掃描時會解碼其字串（可能包括Normal/Attack字詞），再篩選，只保留tag/header名稱；因此僅聲稱 `worksheet_label_cells_read=false`，不聲稱從未接觸過label字詞。獨立review指出的row上限檢查已移到row start event；兩項合成fixture測試覆蓋晚出現的shared-string header與拒絕第3列header。合計5項mock／synthetic測試通過，沒有因此重跑下載或讀取worksheet data rows。

下載監控wall=20.152s、peak working set=33,112,064 bytes（31.58MiB），100ms輪詢、未超限；此數字只包含下載process，不含約3秒的header查閱。未把worksheet XML解包到disk，避免約1.8GB的展開內容占用。下載器3項mock測試通過：直接XLSX/外包ZIP、cap耗盡不重試、既有目錄拒絕。

當前結論是**owner已選定Kaggle來源，指定檔案已取得、header已核對；完整資料preflight仍待執行**。不再等待官方申請來開始Kaggle資料檢查；官方binary等價、再散布資格仍保持未知，原始檔不提交PR。P1b原審查保留為當時紀錄，不能將這次source acceptance寫成模型或資料gate通過。
