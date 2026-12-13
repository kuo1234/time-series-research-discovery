# S4_DATA｜來源互斥、形態分層外部重驗候選盤點

日期：2026-12-07  
盤點狀態：公開文件／網頁與檔案清單查證；未下載候選訊號或標註檔，未主動開啟或解析標註檔，未執行偵測器、未渲染或評分。**例外揭露：CAP Sleep 的網頁搜尋結果預覽意外顯示 `.txt` 標註檔的實際文字片段（含 `nfle15.txt`、`rbd21.txt` 檔名）；我在預覽中看到了這些片段，但未用來判斷候選標籤適配或估計。**
完整候選表：[`scout_candidates.csv`](scout_candidates.csv)

## 摘要

1. 【事實】依 R2，下一輪需做來源可追溯、事前形態分層的外部重驗；主要對比固定為單次形態異常層的 PCW-k3 − raw-k3，參考規模為至少 61 個有效獨立組。
2. 【事實】公開候選中，European ST-T 的 ST/T 形態事件標註、250 Hz、2 小時訊號及 79 位受試者最接近需求；資料庫公開、ODC-By 1.0。
3. 【限制】European ST-T 與 QT Database、Long-Term ST 有資料血緣／片段重疊；UCR metadata 亦有 QTDB 與 LTSTDB stems。未完成逐筆來源 crosswalk 前，不能認定其與 DEV 互斥。
4. 【事實】CAP Sleep 有 108 筆 PSG 及 A1/A2/A3 CAP subtype 標註，但官方頁面未確認獨立受試者數與固定 EEG 取樣率；CAP subtype 也不是「單次形態 vs 重複形態」的直接標籤。
5. 【事實】MIT-BIH Arrhythmia 已透過 TSB-AD-U 的 MITDB 家族曝光，排除；Long-Term ST 與 QTDB 亦不列為可直接採用的新來源。
6. 【推論】目前沒有候選能同時證明：至少 61 個有效獨立組、與所有 DEV／曝光來源互斥、以及足以事前分出單次波形形態異常層的標註。
7. 【建議】European ST-T 是**條件式首選**；先以公開來源 metadata 完成 EDB–QTDB–LTSTDB–UCR 逐病患／逐記錄 crosswalk，再確認清除重疊後仍有 ≥61 組且主要分層可用。
8. 【建議】CAP Sleep 可作分開報告的次要 EEG cohort；不要與 ECG cohort 合併估計主要效果。SHDB-AF 可作另一個獨立的候選來源，但其 AF 節律標籤不是形態異常標籤。
9. 【結論】目前已核實且通過所有門檻的獨立組數為 **0（尚未證立；不代表候選實際組數為零）**，因此本輪目標尚未達標；不可用資料庫筆數或多通道數取代有效獨立組。

## 1. 評選契約與邊界

本盤點依據 [`S4_REVIEW_R2.md`](../../reviews/S4_REVIEW_R2.md) §5、[`STAGE4_BRIEF.md`](../../STAGE4_BRIEF.md) 與已曝光 registry、DEV groups／provenance metadata。R2 指出目前缺少來源保留且事前形態分層的重驗；約 61 個有效獨立組僅為以既有病患差異作常態近似的規模參考，不是保證功效的普遍常數。

評選順序：

1. 原始來源、受試者／設備／記錄群可追溯，且能與 UCR、TSB-AD-U、既有曝光來源及彼此分開。
2. 至少 61 個**通過互斥、標註及 label-free 完整性 gate 的獨立組**；多導程、多檔或同一病患重複記錄不得湊組數。
3. 可在看任何模型分數前，依預先凍結的波形／事件定義形成單次形態偏差主要層；事件類別、診斷或睡眠分期不自動等於形態標籤。
4. 有一致且可事前固定的導程／通道、取樣率與時序；有另行指定的正常校準資料或區段。
5. 合法取得，並保留公開授權或資料使用協議的證據。

**重驗方法固定**：raw-k3、PCW-k3、raw-x30、PCW-x30、FIXED anchor、MatrixProfile 及多尺度 discord；主要指標／對比為單次形態異常層的 PCW-k3 − raw-k3。視窗 240 點、stride 60；四個方法臂共用同一批影像 token，encode 量按視窗數計一次，不乘四。FIXED、MP 與 discord 是對照，不因排名結果更換主臂。排序納入應涵蓋預先選定且有正例的記錄，**不得以首分鐘正常作為納入條件**；正常校準段另行指定，不作排序樣本的入選門檻。

**候選資料邊界**：只查公開頁面、文件、版本資訊及檔案清單；未下載訊號或標註檔，也未主動開啟或解析候選標註。CAP Sleep 搜尋預覽意外露出標註 `.txt` 檔的短片段及檔名（見本節開頭揭露），因此不宣稱完全未見任何標註文字；該片段未用於標籤適配判斷。未讀取訊號數值或執行候選資料分析。CSV 的 encode 數為公開摘要參數下的量級估計，並非候選資料實測值。未知值明列未知，不以其他論文或資料庫名稱替代來源互斥證明。

## 2. 排名與資格判斷

「名目組數」只表示官方文件可支持的上限或 cohort 人數；**沒有任何一列已證明與整個 DEV／曝光 registry 來源互斥**。逐筆文件交叉表、固定通道／取樣核對及 label-free 重疊檢查完成前，不將名目數換算為有效組數。

| 排名 | 候選 | 名目獨立組／信號 | 形態分層適配 | 240/60 預估 encode 視窗 | 判斷 |
|---:|---|---|---|---:|---|
| 1 | European ST-T Database | 79 位受試者、90 段；每段 2 小時、2 導程、250 Hz | 最接近：ST/T 變化的形態及位置有專家註記；仍需盲態規則把記錄分成預先定義的單次／重複形態層 | 約 2,699,730（每段固定一導程） | **條件式首選**；需先排除 QTDB、LTSTDB、UCR 血緣及 DEV 交集，並確認清除後主要層仍 ≥61 組 |
| 2 | CAP Sleep | 108 筆 PSG；受試者數未知 | A1/A2/A3 是 CAP A-phase subtype，可作 EEG subtype 探索；不直接標記單次／重複形態異常 | 暫不可估：官方 landing page 未提供逐記錄 EEG 取樣率／長度 | **條件式次要 cohort**；需確認受試者對照、通道與取樣率；不可與 ECG 主分析合併 |
| 3 | SHDB-AF v1.0.1 | 122 位受試者、128 筆；其中 98 筆有人工 beat-level 節律註記 | AF 節律轉換／beat 標籤不是異常波形形態類別 | 約 17,639,706（98 筆 × 約 24 h × 125 Hz，一固定導程） | 條件式外部 ECG cohort；可補來源多樣性，但不支持主要形態分層 |
| 4 | MESA Sleep | 2,056 位 PSG 參與者 | 呼吸／睡眠事件時間標註；不是腦電波形形態異常分類 | 約 221,054,952（2,056 筆 × 假設 7 h × 256 Hz） | 組數充足但標籤不匹配；受限申請、跨隊列互斥未知 |
| 5 | SHHS | 約 5,804 位 PSG 參與者（公開入口摘要） | 睡眠呼吸／睡眠事件標記不等於 EEG 形態分層 | 約 304,692,588（5,804 筆 × 假設 7 h × 125 Hz；未計第二次檢查） | 大樣本但標籤與來源 cohort 交疊需核對；存取申請 |
| 6 | MrOS Sleep | Visit 1 有 2,907 位；Visit 2 有 1,026 筆重複追蹤 | 睡眠分期／呼吸事件標籤，不是形態異常標籤 | 約 422,864,361（3,933 筆 × 假設 7 h × 256 Hz；同人重複仍只算一組） | 可做另外的生理事件研究；需 cohort/person 去重及申請 |
| 7 | Long Term AF Database | 84 筆長程記錄；病患 ID／一人多記錄對照須確認 | beat／AF rhythm 註記，非單次形態異常分層 | 約 15,482,628–16,127,748（84 × 假設 24–25 h × 128 Hz） | 名目組數不足 61，且資料族系與 UCR 長程 ECG stems 風險待排除 |
| 8 | PTB Diagnostic ECG | 549 筆、290 位受試者；15 導程、1,000 Hz | 臨床診斷多為受試者／記錄級，非時間定位的異常形態事件 | 約 1,096,353（549 × 2 min × 1,000 Hz，一導程） | 可作短 ECG 的資料表示研究；事件定位／正常連續校準不合格 |
| 9 | Siena Scalp EEG | 14 位病患，多 EDF/人 | 癲癇發作起訖與型態診斷，不直接等同波形形態層 | 約 3,932,157（128 小時彙總估值 × 512 Hz，暫按單一連續訊號計；實際分檔會較少） | 組數遠低於 61；僅適合小樣本次要研究 |
| 10 | CHB-MIT Scalp EEG | 22 位受試者、23 cases；同一人跨 case | seizure 起訖註記不是形態異常類別 | 約 12,963,837（以公開二手 844 h 彙總 × 256 Hz，暫按單一連續訊號計；實際分檔會較少） | 組數不足；不推薦作主要重驗 |
| 11 | TUSZ v2.0.6 | 官方入口未提供本次可核實的固定版有效病患數；屬 TUEG 子集 | seizure 起訖／channel／type 註記；不是波形形態異常分層 | 不可由公開摘要可靠估計；須先確認版本檔案清單及通道／取樣率 | 申請制；TUEG 來源家族及其他 TUH cohort 交集須先核對 |
| 12 | Sleep-EDF Expanded | 197 個整夜 PSG；受試者去重數須由 subject metadata 核對 | 睡眠分期註記為主，非形態異常標註 | 約 9,455,409（每夜假設 8 h × 100 Hz，一固定 EEG 導程） | 不符合形態分層；可用於睡眠分期型問題 |
| 13 | PTB-XL | v1.0.3 有 21,799 ECG、18,869 病患；每筆 10 秒、12 導程、500 Hz | ECG statements 是記錄級診斷，無逐點事件邊界 | 約 1,743,920（21,799 × 10 s × 500 Hz，一固定導程） | 公開取得、CC BY 4.0；主要任務視窗太短且標籤粒度不合，排除主要重驗 |

逐候選授權、固定通道規則、估值假設、DEV 重疊風險及官方來源網址見 [`scout_candidates.csv`](scout_candidates.csv)。視窗數按每筆訊號 `floor((N−240)/60)+1` 估算；時數假設只用於計算負載，不是各檔實際長度承諾。對僅有彙總時數的 EEG 候選，暫把總樣本視為單一連續訊號，未扣除多檔邊界，故為粗略上限。

## 3. 首選來源的關鍵風險

### 3.1 European ST-T：有用，但現在不能宣稱互斥

【事實】PhysioNet 文件說明 90 段來自 79 位受試者，已知多筆同一人重複記錄；每段 2 小時、2 導程、250 Hz。專家逐拍及逐段標註 ST/T 形態變化，標記 onset、extremum、end；資料庫是 ODC-By 1.0 公開授權。此為目前候選中唯一同時具長時序與形態事件註記的強候選。

【事實】官方 QT Database 說明其 105 段 ECG 從多個既有資料庫取樣，包含 European ST-T；Long-Term ST 官方文件也指出部分訊號來自與 European ST-T 相同的蒐集來源／原始記錄。既有 UCR source metadata 有 `qtdbSel100MLII`、`qtdbSel1005V` 及 `ltstdbs*` stems；這證明相關來源家族已出現在 DEV 清單，但**不能單靠名稱判定每個 EDB 病患或每段 EDB 是否已曝光**。

【推論】先以公開記錄 ID、既有 UCR／TSB group metadata、QTDB 來源表、LTSTDB 對照表及受試者重複關係建立逐筆 graph；同一原始訊號、受試者或其衍生 excerpt 合併成一個來源組。保守剔除所有可連至曝光來源的節點後，再數剩餘病患；如果少於 61 組或主要形態層不足，**不採用**，不得把其餘資料庫名稱當互斥證據。

### 3.2 CAP Sleep：標註看似相關，必要資訊尚缺

【事實】PhysioNet 列出 108 筆 PSG、至少三個 EEG 通道及專家 CAP A-phase 標註；ODC-By 1.0。官方資料描述 A1/A2/A3 subtype，但首頁沒有明確給出 108 筆對應的唯一病患數、固定 EEG 取樣率及所有記錄長度。

【推論】CAP A subtype 反映 CAP 分類，不應改寫成「同一形態異常重複／單次」標籤。若能向資料方取得不含標註的 de-identified person crosswalk、EDF header metadata，並在另一套盲態協議中確立 A1/A2/A3 與研究 estimand 的關係，才可作獨立 EEG 次要 cohort；不得因記錄數 108 就宣稱有 108 個獨立組。

## 4. 組合建議與是否達標

### 建議的取得順序

1. **先做 European ST-T 公開 metadata crosswalk，不先取波形或 annotation**：列出 EDB record → patient group → QTDB derived record → LTSTDB record → UCR／TSB group → exposure registry 的關係及證據。只在剩餘病患下限 ≥61、固定導程可用數足以維持 61 組、且單次形態主要層可由預先凍結的盲態審查形成時，才列為主要 cohort。
2. **CAP Sleep 只列為分開的次要 cohort**：先向官方文件／資料維護方確認病患唯一性、EEG header 取樣率及通道可用率；即使組數足夠，也不能把 A1/A2/A3 直接當研究要求的形態事件層。
3. **SHDB-AF 作獨立來源備選，不拿來補主要形態分層組數**：v1.0.1 有 122 位唯一受試者的描述、98 筆具人工 rhythm annotations 的記錄、125 Hz 雙導程、約 24 小時及 ODC-By 1.0；但 AF rhythm 標籤不提供需要的形態層。
4. 若首選 crosswalk 後不夠 61 個有效組，轉向**資料方合作的新 cohort**：至少 61 個可追溯、互斥的病患／來源組；固定 ECG lead 與取樣率；由不接觸分數的專家依事前形態定義分層，並提供逐點／事件邊界。若另需操作點，另供正常校準段。不要以降低門檻或拼接不相容資料集湊數。

### 組合判決

- 【事實】可公開核實的候選容量不少，但容量不是標註合格數、獨立組數或 DEV 互斥證明。
- 【推論】目前最佳方案是「**European ST-T 經逐來源剔除後作單一主要 ECG cohort；若不達 61 組則新收案／取得新來源**」。CAP Sleep、SHDB-AF 與睡眠隊列只能分開報告，不與 EDB 合併成同一主要效果。
- 【結論】**未達標**：截至本盤點，沒有任何資料組合可被核實為具有 ≥61 個有效獨立組、事前可分層的單次形態異常、來源互斥及可用正常校準資料。European ST-T 僅為條件式首選，不等於已通過。

## 5. Label-blind 取得／判定流程

1. **先鎖協議**：凍結形態定義、single-event／recurrent-event 分層規則、病患與來源 group 規則、主要比較、排除規則、固定 lead／channel、sampling rate 處理、240/60 視窗、統計單位及資料存取權限。不得檢視分數後改分層。
2. **來源稽核先行**：僅以公開文件、檔案清單及不含標註的受試者／記錄 metadata 建立來源圖；與 UCR、TSB-AD-U、exposure registry、DEV provenance、衍生資料庫及本次其他 cohort 交叉比對。來源身份不明、交集無法排除者，先標 `unresolved`，不計入有效組。
3. **權限與固定取樣**：取得資料方授權／DUA；只按事前規則選一個導程或 EEG channel（例如 EDB 僅納入 header 明示的固定 lead；無該 lead 不作 fallback）。只取一條單變量訊號/record，重複記錄仍按病患合組。所有濾波、重取樣或長度處理須在標籤解封前凍結。
4. **封存與 label-free 完整性**：由保管人分離訊號及 annotation。標註檔只封存與計 SHA-256；只對訊號做長度、有限值、常數性、timestamp／sampling interval、固定 channel、資料來源及 label-free overlap 檢查。禁止解析 annotation 欄、畫圖、算正例率、執行偵測器或 encoder。
5. **分層由盲態標註人員完成**：在任何分數產生前，依事前定義審查所需的事件資料；至少兩名標註者獨立分類並保留裁決／一致性流程。檢定主層固定為單次形態異常層，其他層只作次要分析。納入不依賴首分鐘是否正常。
6. **獨立正常校準另列**：如果資料內沒有設計過的正常校準片段，另找來源互斥的正常資料或事前指定的正常時段；不得以排序記錄的前綴正常與否作樣本納入條件。沒有正常校準時，保留排序分析，但標示操作點不可估。
7. **解封前再鎖模型**：封存來源 manifest、protocol、程式／模型 hash 和 scorer；使用 raw-k3／PCW-k3／raw-x30／PCW-x30 共用 encode；保留 FIXED、MP、多尺度 discord。只有全部 gate 通過才向獨立評估流程解封。

## 6. 排除與未採候選來源

- **MIT-BIH Arrhythmia**：官方資料是 48 段、47 位受試者、360 Hz、專家 beat/rhythm annotation；本 repo 的 TSB-AD-U manifest／exposure registry 已有 MITDB 系列，故不得當新的獨立 cohort。
- **Long-Term ST Database**：UCR manifest 出現 `ltstdbs30791AI/AS/ES` 等來源 stem，且它與 European ST-T 有已記載的來源／片段關係；需納入 EDB crosswalk，不獨立算作補充來源。
- **QT Database**：UCR metadata 出現 `qtdbSel*`；QTDB 官方文件也說資料含 EDB 來源。本盤點不把 QTDB 當候選，EDB 必須逐筆查其衍生關係。
- **使用者指定排除或已曝光來源**：UCR、TSB-AD-U、Yahoo、NAB、Seagate、PSM、INCART、MCM，以及 exposure registry 可識別的已讀／已評分／已渲染來源；不因改名、轉格式、改資料庫名稱或切片而恢復資格。

## 7. 證據與來源限制

官方／主要來源連結、固定版本與每列判斷附於 CSV。主要文件包括：

- [European ST-T Database v1.0.0](https://physionet.org/content/edb/1.0.0/)；[ODC-By 1.0 license](https://physionet.org/content/edb/view-license/1.0.0/)；[QT Database source notes](https://physionet.org/physiobank/database/qtdb/doc/node3.html)；[Long-Term ST Database](https://physionet.org/content/ltstdb/1.0.0/)
- [CAP Sleep Database v1.0.0](https://physionet.org/content/capslpdb/1.0.0/)
- [SHDB-AF v1.0.1](https://physionet.org/content/shdb-af/1.0.1/)；[Long Term AF Database v1.0.0](https://physionet.org/content/ltafdb/1.0.0/)
- [PTB Diagnostic ECG v1.0.0](https://physionet.org/content/ptbdb/1.0.0/)；[PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
- [Siena Scalp EEG v1.0.0](https://physionet.org/content/siena-scalp-eeg/1.0.0/)；[CHB-MIT v1.0.0](https://physionet.org/content/chbmit/1.0.0/)；[TUH/NEDC EEG access](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)
- [SHHS on NSRR](https://sleepdata.org/datasets/shhs/)；[MrOS on NSRR](https://sleepdata.org/datasets/mros/)；[MESA on NSRR](https://sleepdata.org/datasets/mesa/)；[Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/)

公開說明只證明文件中記載的數量、技術規格、標註類型及授權，不證明全部記錄可用、標註分布足以分層、跨資料庫互斥或模型／預訓練語料未曝光。這些只能在後續授權、metadata crosswalk 與 label-free 稽核完成後更新。
