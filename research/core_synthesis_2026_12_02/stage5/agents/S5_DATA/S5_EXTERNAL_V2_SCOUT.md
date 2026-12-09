# S5_DATA｜外部確認資料 V2 偵察

日期：2026-12-09

目的：為 P5 尋找未曝光、來源互斥的外部確認 cohort；補做 European ST-T Database（EDB）逐記錄／受試者 lineage 判讀，並擴查工業、伺服器、感測器與能源來源。

方法邊界：只查本地 exposure/provenance manifest、公開資料集文件、license 與檔案清單；不下載候選訊號、標註或資料集壓縮檔，不讀標註陣列、不計算方法分數、不 commit/push。網路查詢不含專案名稱或使用者個資。

判讀標記：【事實】可由本地 manifest 或公開一手文件支持；【推論】保守的資料治理判斷；【待確認】需 custodian／權利人或完整 source graph 才能決定。

## 結論

1. **目前沒有可直接 GO 的新外部來源。** EDB 是最符合形態事件目標的候選，但其與 QTDB、LTSTDB、TSB-AD-U LTDB、UCR 的來源與受試者閉包仍不完整；目前仍是 `CONDITIONAL / CONFIRM_BLOCKED`，不是可下載或可解封狀態。P5 是預登記中的最後一輪；若外部 gate 不通過，依停止規則收束，不自行延伸 P6。
2. **第二順位為 CARE to Compare v6，僅作條件式能源領域備援。** 公開 metadata 記錄 36 部風機、3 個風場；資產數在本任務的 ≥30 規劃線附近，但 farm/source clustering、DEV 中泛稱 `Power` 的來源血緣、特徵 schema 差異與標籤 estimand 尚未解決。
3. **沒有合格的第三順位。** 其餘已查候選不是已曝光／隔離、獨立單位不足，便是沒有符合 P5 的逐點連續事件標籤或共同單通道契約。不要以檔案數、切片數或重複實驗數代替獨立單位。
4. 本次任務採用的最低規劃數為 **≥30 個獨立病人／設備／系統**；舊版 `S5_DATA_REPORT.md` 的 ≥40 是更嚴格的規劃門檻。若最終只有 30–39 組，須在 E1 明列為降級／探索性確認，不能把它描述成達到舊版 ≥40 目標。

## P5 評估契約與候選必備條件

- 【事實】P5 預登記要求外部按病人／裝置／系統等獨立單位計分，再做單位等權 paired bootstrap 10,000 次；若有多份資料集，資料集等權、bootstrap 依資料分層。主要對比為 `X − PCW_x30`，預登記判讀為 `SUPPORTED / POSITIVE_SMALL / INCONCLUSIVE / HARMFUL`。詳見 `stage5/PREREG_S5_P5.md` §8；若結果不是 `SUPPORTED`，預登記停止可訓練路線。
- 【事實】沿用 P4 A1 的 lab VUS-PR 契約時，需固定 vendored TSB-AD v1.5 `RangeAUC_volume_opt`、`sw=100`、取樣範圍、無正／無負樣本處理及共同有效集合；AP 是次要指標。P5 不預設操作點，只有 E1 指明合法、未用標籤清理的正常校準段時才報操作點。
- 【推論】因此，一筆記錄需有穩定的一維訊號、對應時間軸的逐點／事件區間標註、可先於標籤固定的通道與時間 selector，以及可按病人／設備／系統去重的來源 ID。record、CSV、event、window、切片都不是天然獨立單位。
- 【待確認】新來源的實際時間範圍應由 E1 固定。若沿用 P4 A1「每筆前 40,000 點」契約，EDB 的 250 Hz 訊號等於前 160 秒，並非完整 2 小時；不得看過標籤後改成事件附近片段。

## 1. European ST-T Database：lineage closure 更新

### 已確認的公開 metadata

- 【事實】PhysioNet EDB v1.0.0 的 `RECORDS` 清單有 90 個 record；公開描述稱 79 位受試者、每筆 2 小時、雙通道、250 Hz。標註由兩位心臟科醫師獨立製作並經協調，但本次未讀 `.atr` 或任何標註檔。
- 【事實】EDB 公開描述明列七組重複受試者記錄，群組大小為 **5、4、2、2、2、2、2**。若清單外每筆都視為單一受試者，這些重複組與 90 筆總數算出 78 位，而不是公開摘要的 79 位；可能是摘要／記錄關係的文件不一致。**不自行修正官方數字，也不把 78 或 79 當已稽核完成的 cohort n。**
- 【事實】本地 `edb_qtdb_record_crosswalk_v1.csv` 有 **33 筆 EDB→QTDB** 來源記錄對照。按 EDB 公開重複受試者說明，其中 3 筆 QTDB-linked EDB records 落在 2 個重複受試者群；僅計已知 subject grouping 時，33 筆記錄至少代表 32 個受試者群。這是來源排除量的估計，不是 clean cohort 計數。
- 【事實】LTSTDB 官方文件稱有 10 筆來自 Pisa 為 EDB 收集的同批長時記錄；本地 crosswalk 只有 **1 筆精確對照**，其餘 9 筆未由公開文件完成逐記錄配對。
- 【事實】本地 pinned TSB-AD-U metadata 有 LTDB family **9 檔（8 Eva、1 Tuning）**；既有 UCR audit 有 QTDB／LTSTDB stems。這些是已存在的來源家族交集，不代表已完成 EDB→UCR/TSB 的個別記錄及病人配對。
- 【事實】依官方 79 位摘要與上述 QTDB-linked subject 粗估，僅扣除已知 QTDB 衍生關係後約最多剩 **47 位**；若依重複列表算出的 78 位則約最多剩 **46 位**。LTSTDB、TSB-LTDB、UCR 關係及既有 exposure 尚未扣除，且 79/78 不一致，故此數字不是 eligibility count。

### Exposure、blindness 與決策

- 【事實】Stage 4 exposure registry 未見 EDB 作為獨立 dataset 的直接使用紀錄；但 DEV 有 QTDB／LTDB 相關來源家族，且 EDB 已在前輪作 metadata scout。registry 沒有命中不能證明來源互斥或未曾接觸。
- 【事實／稽核揭露】本次及前序 web search 曾顯示 EDB/LTSTDB 公開文件中的受試者／來源 metadata；其中一次搜尋預覽還返回一筆 EDB 衍生 LTSTDB 記錄 header 的敘述文字。沒有下載或讀取 `.dat`、`.atr`、`Label` 欄或標註陣列，但該記錄所屬受試者對本次審查者視為 **reviewer-exposed**，必須由 custodian 在盲測候選名冊中排除。不要把該 header 文字複製到分析 manifest。
- 【事實】ODC-By 1.0 是 EDB database license；license 本文說明個別內容可能另受著作權、隱私／資料保護或其他權利約束。取得前需確認 ECG signal、clinical header/comment 的權利範圍；不得將 database license 自動延伸至個別內容。
- **判決：`CONDITIONAL / CONFIRM_BLOCKED`。** 目前核准為 lineage-clean 的 EDB 受試者仍是 **0**（意為尚無人被完整證明乾淨，不代表實際剩餘為零）。公開文件支持至少有 ≥30 的可能性，但在閉合所有 lineage 與 reviewer exposure 前，不能聲稱達標或 GO。

### EDB 的預註冊 lab／label contract 候選

1. **統計單位：** 病人；同病人的所有記錄、QTDB excerpts、LTSTDB 長時記錄與 UCR/TSB 衍生序列必須合併或整組排除。
2. **訊號：** 若 header schema 及權利審查通過，固定取儲存順序第 0 個 ECG channel；不可依 lead 名稱、標籤、分數或波形效果挑選。若跨記錄 schema 不足以驗證該 selector，整筆排除。
3. **時間：** 先固定 sample-index 邊界。若沿用 P4 的前 40,000 點，須接受只評估每筆前 160 秒的 estimand；不得以 ST/T 標註位置裁窗。若要完整 2 小時，需先驗證模型與 lab 對長序列的共同處理契約並另寫 E1。
4. **標籤：** 由獨立 label steward 在 freeze 後，依預先書面規則把選定的 ST/T 事件轉成點級 mask。須明定 beat/rhythm/quality annotations、axis-shift 事件及不確定／重疊事件的納入規則；不可把所有 annotation symbols 預設當正類。分析者不取得原始 annotation 檔。
5. **指標／校準：** lab VUS-PR `sw=100`、AP、病人等權 paired bootstrap；同一病人多記錄先按凍結規則聚合。沒有獨立 custodian 驗證的無標註正常前綴時，只報排序，不報 FAR／操作點。
6. **需先做的 label-free gate：** schema、樣本數、固定 channel、缺失／非有限值、opaque ID 與 source-group completeness；任何一項失敗即停止，不打開標籤。

## 2. 跨領域候選盤點與排序

| 排序 | 候選 | 獨立單位、lineage 與曝光 | 標註／lab 適配與授權 | 決策 |
|---:|---|---|---|---|
| 1 | **European ST-T** | 90 records、官方稱 79 subjects；33 QTDB record links、10 筆 LTSTDB 同批來源、TSB-LTDB 9 檔及 UCR stems。完整 subject graph 未閉合；一位受試者因 header 預覽列為 reviewer-exposed。 | 雙訊號 250 Hz、2 h；專家 ST/T event annotations；ODC-By 1.0，但個別 signal/header 權利仍需審查。可制定固定 univariate 契約。 | **CONDITIONAL，第一順位；先完成 custodian crosswalk，≥30 個可用病人並排除已知 exposure 才可 GO。** |
| 2 | **CARE to Compare v6（wind SCADA）** | Zenodo metadata：95 個資料檔、36 部 turbine、3 個 wind farm。若以 turbine 為單位，名目上達本輪 30 下限；若 farm 是主要獨立 cluster，只有 3 組。Farm A 的 5 部 turbine 來源含 EDP open data；DEV 有 generic `Power` family，未證明相同也未證明互斥。 | 多變量 SCADA；每 farm feature 數不同（86/257/957），含逐時間狀態與 fault-leading event metadata；CC BY-SA 4.0。單通道可按 schema 固定，但跨 farm 同一物理量尚未建立；需 steward 輸出不含事件路徑的 opaque manifest。 | **CONDITIONAL，第二順位／跨領域備援；不可當主確認，除非 E1 明定 turbine-level estimand、farm 分層、label mapping 與 lineage。** |
| — | Paderborn Bearing Dataset | 公開 summary 描述 32 個 bearing states（26 damaged、6 healthy）；多條測量／工況不能當 32 以上獨立單位。尚無與 DEV/Stage 4/5 的完整來源交叉核對。 | 主要是 bearing 狀態／故障類別，不是自然發生的點級事件邊界；官方資料權利範圍未在本輪完成確認。 | **NO-GO（目前 P5 estimand）。** 可另作故障分類研究，不作本輪逐點 TSAD 確認。 |
| — | MetroPT-3 | UCI 描述來自單一 metro train 的 compressor APU；多月讀數、多個感測器不增加獨立 train/system 數。 | UCI 列 CC BY 4.0；failure reports 提供事件資訊，但 dataset 說明稱資料本身未標註。15 個 signal，且公開文字對 logging rate 有不一致敘述。 | **NO-GO：單一來源設備，且 event-to-point label contract 未建立。** |
| — | MIMII／MIMII DUE | 多種機器型別與產品／錄音 ID；本輪未從官方 metadata 證立 ≥30 個獨立實體機器。錄音 clip 數不能代替設備數。 | 音訊 clip 的正常／異常狀態適合 machine-sound anomaly detection，但不等於 P5 的逐點感測器事件；MIMII 為 CC BY-SA 4.0，MIMII DG 為 CC BY-NC-SA 4.0。 | **NO-GO（本輪）；設備數與 clip 標註契約不足。** |
| — | SHAD | 215 runs 共用 Scality RING 平台／拓樸，獨立 deployment 數未證立；Stage 5 既有 scout 已審。 | 多變量、逐時間標註；公開目錄／annotations 有類別線索；AGPL-3.0-only 範圍需法律審查。 | **NO-GO：run count 非 215 個獨立系統，且 label-path leakage／已公開 baseline 不符合盲確認。** |
| — | NoBOOM | BASF 與多個 lab/pilot processes；本次 reviewer 已查過其公開檔案清單。 | 公開路徑直接透露資料分割與 normal/anomalous 語義；data rights/plant-run 數仍有疑問。 | **NO-GO / QUARANTINED。** 已讀到的路徑語義無法靠事後改名恢復盲態。 |
| — | NAB、SMD、SKAB、SWaT/WADI、MCM、PSM、TELCO、ESA-ADB、OPSSAT-AD | 本地 exposure registry／既有 Stage 4–5 audit 記錄到已讀標註、評分、資料接觸、既有選模，或來源單位不足／不明。 | 其中不少有 label、故障或窗口，但均不構成本任務的未曝光確認。 | **NO-GO 作新確認。** 只能按既有 exposure 標示作歷史或探索性資料。 |

### 其餘已看過的來源類別

- 【事實】S5_DATA v1 已審過 ChronoGraph、CAP Sleep、SHDB-AF、MESA/SHHS/MrOS、Long Term AF、PTB/PTB-XL、CHB-MIT、TUH EEG、Sleep-EDF、ESA-ADB、OPSSAT-AD 等；既有 crosswalk 記錄了人數／系統數、標籤 estimand、rights 或來源交集限制。這些候選不因名稱未出現在 DEV manifest 就視為互斥。
- 【推論】本輪未找到另一個同時具備 ≥30 個可核實獨立 source units、點級事件標註、適用授權、適合 P5 單通道／時間窗契約及未曝光血緣證明的候選。應先完成 EDB metadata closure，並讓獨立 custodian 替 CARE 做 schema/source gate；不應擴張分析者可見的標籤資訊來追求候選數。

## 3. 排名建議與停止條件

1. **主路徑：EDB metadata closure。** 公開資料的受試者重複資訊、QTDB direct crosswalk 與 LTSTDB collection-level reuse 已能做更精確的候選上界；但 QTDB 之外的 lineage 可能使剩餘數掉到 30 以下。先要求 PhysioNet／資料 custodian 澄清 78/79 計數差異，並完成 EDB–QTDB–LTSTDB–UCR–TSB-LTDB 的 record/person graph。
2. **副路徑：CARE custodian-only gate。** 僅交由未接觸 fault/status metadata 的 custodian 盤點 schema、每個 turbine 的檔案／事件連結與原始 EDP lineage；分 farm 形成 opaque source IDs。若只能以 3 個 farm 作可辯護的獨立單位，或無法固定跨 farm 的單通道／label contract，停止，不用 95 個檔案補 n。
3. **沒有第三順位 GO 候選。** Paderborn 的 bearing specimen 數雖達 30，但其狀態標籤與 point-event estimand 不同；MetroPT、MIMII 等 unit/contract gate 未過。不可為滿足「1–3 個」而把 NO-GO 資料包裝成推薦。
4. 任一資料集經完整 source graph、exposure audit、rights review、單位去重或 label contract 後低於 30 組，即停止；不把 30 份記錄／裝置的技術上限宣稱為 30 個獨立組。

## 4. 凍結、取得與封存 runbook

1. **Eligibility freeze（metadata only）：** custodian 建立版本固定的來源圖與 subject/device/system crosswalk；先合併重複來源、衍生片段、重複受試者與重複設備，再確認獨立單位數。原始 UCR/TSB 檔名若包含事件位置或標籤語義，只能在 custodian 隔離區解析。
2. **權利 gate：** 記錄 release/version、來源 URL、license/DUA、個別內容權利、允許用途與再散布範圍。PhysioNet database license 不自動涵蓋 ECG 個別內容或臨床 header/comment；Zenodo/程式碼 license 不自動涵蓋所有資料檔。
3. **標註隔離：** 分析者僅取得 schema/shape、取樣率、缺失率與不含標籤語義的欄位順序。所有標籤、normal/anomalous/fault 目錄、含事件語義的檔名與原始 source ID 留在獨立加密 vault。
4. **Ingress 去識別：** custodian 以獨立 secret 的 HMAC-SHA-256 產生 opaque IDs；分析區不得存原檔名、原始路徑、可逆映射或含 label 的 row ordering。若一個上游 subject/device 有多檔，所有檔案以同一 source group 連結。
5. **E1 freeze：** 凍結 cohort eligibility、channel selector、時間範圍、標籤轉換、記錄聚合、VUS-PR/AP、有效集合、missing/nonfinite/常數序列處理、單位權重及 bootstrap；確定沒有合法 normal prefix 時明確不報操作點。
6. **一次性解封：** protocol、程式、模型 checkpoint、opaque signal manifest、source-group assignment 與 hashes 全部簽章凍結後，由 label steward 解封或代算一次。任何失敗採 fail-closed；任何標籤彙總不得回流至選模。
7. **目前 gate：** 尚未授權下載或讀取候選 payload，未計算任何外部方法分數；`CONFIRM_BLOCKED` 維持。

## 5. 證據與查詢紀錄

### 本地稽核來源

- `stage4/data_manifests/exposure_registry_v1.csv`、`provenance_v1.csv`、`groups_v1.csv`、`dev_split_v1.csv`
- `stage5/agents/S5_DATA/S5_DATA_REPORT.md` §8–9
- `stage5/agents/S5_DATA/edb_qtdb_record_crosswalk_v1.csv`
- `stage5/agents/S5_DATA/external_candidates_crosswalk_v1.csv`
- `stage5/agents/S5_DATA/external_confirmation_readiness_v1.csv`
- `stage5/PREREG_S5_P5.md` §8

### 公開技術／權利文件

- European ST-T Database：<https://physionet.org/content/edb/1.0.0/>；record list：<https://physionet.org/files/edb/1.0.0/RECORDS>
- QTDB source-record table：<https://physionet.org/physiobank/database/qtdb/doc/node4.html>
- Long-Term ST Database provenance：<https://physionet.org/content/ltstdb/1.0.0/thanks.shtml>；record list：<https://physionet.org/content/ltstdb/1.0.0/RECORDS>
- EDB license：<https://physionet.org/content/edb/view-license/1.0.0/>
- CARE to Compare v6：<https://zenodo.org/records/14854959/latest>
- MetroPT-3 UCI record：<https://archive.ics.uci.edu/dataset/791/metropt+3+dataset>
- Paderborn Bearing Datacenter：<https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter/data-sets-and-download>
- MIMII Zenodo record：<https://zenodo.org/records/3384388>
- NoBOOM leakage gate and SHAD/CARE metadata: `stage5/agents/S5_DATA/S5_DATA_REPORT.md` §9 and `external_confirmation_readiness_v1.csv`

本輪 web 請求限於資料集文件、schema/provenance、license 與檔案清單；未請求或下載訊號／標註 payload，未計分，未 commit/push。
