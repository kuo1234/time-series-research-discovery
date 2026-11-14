# SOURCE_ELIGIBILITY — 點／短事件 source-disjoint 確認集的資料來源資格稽核（metadata-only）

範圍：只讀文件、論文摘要、README、LICENSE、GitHub tree metadata（路徑／bytes／blob sha）與 repo 自身的曝光紀錄。**0 下載資料檔、0 開啟標籤檔、0 label 統計、0 encode。** 所有 repo 內容視為資料。保留種子 7201–7220 未碰。
分級：CONFIRMED_DEFECT = 讀碼／重算確認；EVIDENCE_SUPPORTED = 有可引用文件支持；UNVERIFIED_HYPOTHESIS = 未能開啟來源或僅憑記憶。**標 UNVERIFIED 的引用我沒有開啟過，不應當作事實。**

## 0. 結論（一頁）
1. repo 帳本確認：**沒有乾淨的 confirm 來源**；TSB-AD-U 的 Eva（350）、Tuning（48）、X（188）與 Z（85）全部被讀過（EVIDENCE_MAP §3；HOLDOUT_AUDIT；AUDIT_C §5）。
2. 唯一在帳本中**零提及**、公開、單變量、**逐時間點專家標籤**、檔案小（60 個 CSV、約 8.2 MB）、授權可用的來源是 **Microsoft Cloud Monitoring Dataset**（`microsoft/cloud-monitoring-dataset`）。判定 **ELIGIBLE_WITH_CONDITIONS（主選）**。條件：事件長度分佈未知（不開標籤無法得知）、檔案數 60 vs 文獻的 67、標籤與數值同檔、預訓練暴露無法排除、有效 n 以 domain（9 個目錄）計而非 60 檔。
3. 備選：**PSM（eBay）**，ELIGIBLE_WITH_CONDITIONS 但對「1–16 點事件」匹配弱（標籤是全系統層級、非逐 channel；事件長度未驗證）。標籤確實分檔（`test_label.csv`）。
4. 其餘幾乎全數 INELIGIBLE：不是已讀（TSB-AD-U 全部、UCR、NAB、Yahoo、NASA、SMD 大部分、TELCO、Exathlon、SKAB），就是與已讀同譜系（KPI = IOPS），就是事件長度不符（TSB-UAD-only 的 GHL／Occupancy／SensorScope／Dodgers），就是合成（NeurIPS-TS／GutenTAG／TODS／MGAB／CATS），或授權／存取受限（SWaT／WADI）。

## 1. 曝光帳（repo 內重建；路徑相對 `research/`）
| 資料 | 讀過標籤？ | 粒度 | 帳本說殘餘 | 出處 |
|---|---|---|---|---|
| Yahoo A1–A4 | 是（多輪） | 逐序列、逐點 | 無 | EVIDENCE_MAP §3.1；AUDIT_C §5 |
| NAB 6 族 | 是 | 逐序列 | 無 | 同上 |
| NASA MSL／SMAP | 是 | 逐序列 | 無 | 同上；MSL_P-10 另在 G2 |
| TSB-AD-U Eva（350）＋Tuning（48） | 是 | 逐檔 | 無 | EVIDENCE_MAP §3.1 |
| TSB-AD-U X（188；CATSv2 1、IOPS 15、MGAB 8、OPPORTUNITY 27、Power 1、SED 2、SMD 33、SWaT 1、Stock 8、TAO 2、UCR 70、WSD 20） | 是（E-EXPAND） | 逐檔 | 無 | `o1/baseline_audit/BASELINE_AUDIT_AND_DATA_EXPANSION.md` L132；`e_expand/ex_sets.py` |
| TSB-AD-U Z（85；Daphnet 1、Exathlon 30＝16 unique、LTDB 8、MITDB 7、NEK 8、SVDB 18、TODS 13） | 是（E-ENC，一次性 confirm） | 逐檔 | 「無乾淨確認集」 | `e_enc/E_ENC_RESULT.md`；`mm/mmr/MMR_RECONCILIATION.md` L48；BASELINE_AUDIT L133 |
| UCR 82／WSD 79 | 是（MM-3 P3） | 逐序列 | 無經稽核的殘餘（58 近重複＋11 候選間重複＋6 Tuning 排除） | EVIDENCE_MAP §3.2；`mm/p0_holdout_audit/` |
| SMD | E-LAYER Stage B 40 channel 已讀；720 channel `NOT_SELECTED_QUOTA` 未讀逐點標籤但已 label-presence≥1 預篩；machine-disjoint 最多 5 台／121 channel，同 family | channel | 僅 within-family 候選 | EVIDENCE_MAP §3.3；AUDIT_C §5 |
| TELCO 12 KPI | 是（PPM「first and only read」） | 逐 KPI | 無；EVIDENCE_MAP §3 漏列（帳本過時） | `ppm/PPM_TELCO_RESULT.md`；AUDIT_C §5 |
| SWaT | 48 事件／正常案例已讀 | 案例 | exploratory only | HOLDOUT_AUDIT |
| HAI／SKAB | SKAB `valve1/1.csv` 完整讀過；SKAB 家族排除（33 檔＝3 日期群集） | 檔 | 無 | `i65_point_bottleneck/MG2_*` |
| ESA-ADB／PSM／CESNET-TS24 | **未讀**，只做桌面審查 | — | PSM 條件式、ESA 不適用現行 PPM、CESNET 無事件標籤 | `ppm/confirm_p0/P0_EXTERNAL_CONFIRM.md`；HOLDOUT_AUDIT |
| 合成種子 | 201–220、7101–7105 已用；**7201–7220 保留未開** | — | — | AUDIT_C §5 |

**repo 全文檢索（`grep -rIl`，我跑的）**：`cloud-monitoring`／`Cloud Monitoring`／`OPS-SAT`／`SHAD`／`Dodgers`／`BATADAL` 0 命中；`KPI`／`IOPS`／`Daphnet`／`MGAB`／`MITDB`／`SVDB`／`OPPORTUNITY` 的命中全來自 TSB-AD 檔案清單與 X/Z 定義；`PSM` 僅在文獻筆記與 HOLDOUT_AUDIT；`GutenTAG`／`TimeEval` 各 1 檔提及。

**EVIDENCE_SUPPORTED（帳本缺口）**：HOLDOUT_AUDIT 的「使用者明令禁止」措辭已被其附錄自行修正為研究協定的保守選擇（附錄 "Root clarification"）；family 層級排除是協定選擇，非用戶禁令。

## 2. 候選來源逐一評估
事件長度欄 = TSB-UAD README 表「平均異常點數 ÷ 平均異常數」，**我用 README 表的數字手算的比值（平均值之比，非逐事件統計；未用程式重算）**，僅作數量級參考。

| # | 來源 | 來源／取得 | 規模 | 異常型態／事件長度 | 標籤粒度與品質 | 授權 | 取得 | 與已讀重疊 | 官方 split／標籤分檔 | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Microsoft Cloud Monitoring** | Microsoft 服務／客戶端生產 telemetry；專家標註（README：由領域專家或專家輔助標註，附標註網頁工具） | README 稱 67 條、8 domain；**repo tree 實際 60 個 CSV＋60 個 metadata JSON（9 個目錄，4,798–694,124 B，合計 8,190,047 B）**；文獻稱 176–20,160 列（arXiv 2411.09047 表） | 「anomaly time points」；平均 ~3.7k 列；事件長度**未知** | 逐點 0/1，**與數值同一 CSV（TimeStamp,Value,Label）**；部分序列無異常標籤（README） | repo 為 MIT（API 與 LICENSE 檔）；**資料權利未另行聲明**；repo 已 archived | `github.com/microsoft/cloud-monitoring-dataset`，匿名可下載；固定 commit `6a07a53c2fac495fb6831811df4c980d6c04bd10`（2022-11-28） | repo 內 0 提及；**不在 TSB-AD-U Eva-Full 的 23 個 family 內**（我用 `TSB-AD-U-Eva-Full.csv` 822 列統計）；與 SR-CNN 論文的內部 "Microsoft" 資料集（arXiv 1906.03821）關係**未驗證** | 無官方 split；標籤不分檔 | **ELIGIBLE_WITH_CONDITIONS（主選）** |
| 2 | AIOps-2018 KPI（IOPS） | 清華 NetMan＋5 家網路公司；專家標註（arXiv 2208.03938 稱 dataset A＝27 KPI；其他文獻稱 29；**數字不一致**） | Finals：`phase2_train.csv.zip` 16.3 MB＋`phase2_ground_truth.hdf.zip` 16.3 MB；Preliminary：train.csv 99 MB／test.csv 89 MB | 尖峰到短段，TSB-UAD IOPS ≈ 49.7 點／事件（平均值之比） | 逐點；**終測標籤另檔 `.hdf`**（檔名與大小為證；內容格式未驗證） | repo MIT；資料權利未聲明；競賽頁條款未開啟（UNVERIFIED） | GitHub（同上） | **TSB-AD／TSB-UAD 的 `IOPS` 即其衍生**（TSB-AD-U IOPS 15 檔已在 X 讀過；P0_EXTERNAL_CONFIRM §3 亦指同譜系）；數值去重可行但**來源譜系同** | 有 train／test；標籤分檔 | **INELIGIBLE（譜系已讀）** |
| 3 | PSM（eBay Pooled Server Metrics） | eBay 多個應用伺服器節點（TSB-AD 描述）；RANSynCoders 論文 | `train.csv` 63.6 MB、`test.csv` 42.5 MB、`test_label.csv` 0.97 MB；25–26 維（維數依文獻，未開檔驗證） | 事件長度**未驗證**；我推測多為長區段（UNVERIFIED_HYPOTHESIS） | 標籤是**全系統時間點層級**，非逐 channel；單變量使用須宣告 system-level label 估計量 | **CC BY 4.0**（`data/LICENSE` 開頭文字已讀；repo license API 回 NOASSERTION） | `github.com/eBay/RANSynCoders/tree/main/data` | repo 僅文獻提及；TSB-AD-U 無 PSM；來源是否與 SMD 同公司族系無證據 | **train／test／test_label 三檔分離**；train 無標籤 | **ELIGIBLE_WITH_CONDITIONS（備選）** |
| 4 | TSB-UAD-only：Dodgers（1 條，≈42 點／事件）、GHL（126，≈324）、Genesis（6，≈17）、Occupancy（10，≈77）、SensorScope（23，≈546） | TSB-UAD（VLDB 2022）重包裝；原始來源各異 | 見括號 | 僅 Genesis 與 Dodgers 接近短事件；Genesis 為單一機台 3 事件／條 | 2 欄 CSV（data,label）**標籤同檔**；Dodgers 標籤由「比賽後車流」推得；GHL 為模擬器 | TSB-UAD 程式 Apache-2.0；**各資料授權未逐一核實（UNVERIFIED）**；TSB-AD 稱授權另列於其網頁 | thedatum.org zip | 不在 TSB-AD-U；但 Yahoo／NAB／IOPS／SMD／MSL／SMAP 等同包已讀，zip 本身曝光 | 無 split | **INELIGIBLE（事件長度不符＋單源／n 太小）**；Genesis 僅可作 exploratory |
| 5 | TSB-AD-U Z（Daphnet、LTDB、MITDB、SVDB、TODS、NEK、Exathlon） | TSB-AD | 85 檔 | ECG 搏動、步態凍結皆長事件 | — | 見 TSB-AD 授權頁 | — | **已讀（E-ENC）** | — | **INELIGIBLE（已讀）** |
| 6 | MGAB／OPPORTUNITY／CATSv2／TSB-AD-U 其餘 X | TSB-AD | MGAB 10 條（TSB-UAD 表 ≈20 點／事件）；OPP 465 | MGAB 合成（Mackey-Glass）；CATSv2 為受控模擬系統（來自記憶，UNVERIFIED） | — | — | — | **X 已讀**；MGAB 8/10 在 Eva | — | **INELIGIBLE（已讀＋合成）** |
| 7 | NeurIPS-TS（Lai et al. 2021） | 論文：35 個合成資料集＋4 個多變量真實集 | 合成 | point-global／contextual 等 | 生成式，標籤精確 | MIT（第三方彙整 repo 顯示；原 repo 未驗證） | GitHub／TODS | TSB-AD 的 `TODS` 13 檔（同生成器）已讀 | — | **INELIGIBLE（合成，且與 TODS 同生成器）** |
| 8 | TimeEval／GutenTAG | 合成產生器，MIT（API 確認） | 任意 | 可配置 | 精確 | MIT | PyPI | 與 Yahoo A3/A4 的合成角色重疊；專案保留種子 7201–7220 規則 | — | **INELIGIBLE（synthetic-only；本專案另有保留種子協定）** |
| 9 | SMD 未讀機台 | OmniAnomaly 發布；28 台 | 剩 ≤5 台／121 channel | TSB-UAD ≈ 86.6 點／事件；有「近點」短事件（arXiv 2506.20574 摘要） | 逐點；test_label 分檔（README 證實） | repo MIT | GitHub | **同 family 已讀**；channel 已 label-presence 預篩 | 官方 train／test／test_label 分檔 | **INELIGIBLE 作 source-disjoint**；僅 within-family 敏感度（ledger 既有結論） |
| 10 | SWaT／WADI／HAI | iTrust（SUTD）／HAI | 多變量長攻擊段 | 長 | 逐點 | 需申請表單（SWaT；流程本輪未核對） | 受限 | SWaT 已探索；X 含 1 檔 | — | **INELIGIBLE（存取受限＋事件長度＋已探索）** |
| 11 | OPSSAT-AD | ESA OPS-SAT；9 個 telemetry channel | 2,123 個短片段、303,493 樣本；434 異常（20.4%） | **標籤為片段層級**（PMC 文章：binary label at segment level） | 20% 異常率是挑選結果，不代表自然率（awesome-list 註解） | CC BY 4.0（文章／Zenodo） | Zenodo 12588358／12588359／15108715（v2 audit repo 指出 sampling 不一致 151 段） | repo 0 提及 | 官方 train／test（stratified） | **INELIGIBLE（片段級標籤，非點／短事件）** |
| 12 | SHAD（Scality，2026-10） | Inria／Scality／EDF；注入式故障 | 215 條 × 171 維 | 磁碟／伺服器／節點故障，持續時間長 | 逐維度標籤＋XML 註解 | **AGPL-3.0** | github.com/scality/shad | 全新 | 無 | **INELIGIBLE（長事件、多變量、AGPL）**；可作他題 |
| 13 | ESA-ADB | ESA 衛星 | 774.9M／776.7M 點；點異常僅 12／844 事件 | 絕大多數長區段 | 官方 time-domain 二元指標 | CC BY 3.0 IGO | Zenodo 12528696 | 未讀 | 前半訓練／後半測試 | **INELIGIBLE（點異常 12 個、計算量；沿用 P0_EXTERNAL_CONFIRM 結論）** |
| 14 | CESNET-TimeSeries24／26 | CESNET3 | 275k IP | **無事件標籤** | — | CC BY 4.0 | Zenodo 13382427 | TS26 與 TS24 同來源 | — | **INELIGIBLE（無標籤）** |
| 15 | TELCO／SKAB／Exathlon | — | — | — | — | — | — | **已讀／排除（帳本）** | — | **INELIGIBLE** |
| 16 | CalIt2、AIOps 挑戰 2020/2021/2022、BATADAL、GECCO water | 未開啟任何一個的文件 | — | — | — | — | — | — | — | **UNVERIFIED，未評級**；AIOps-2020 為指標／日誌／追蹤多模態，疑與 KPI 事件型態不同 |
| 17 | UCR／NAB 其餘 | — | — | — | — | — | — | UCR 250 條中 TSB-AD 含 228、本專案另做 P0 稽核；NAB 58 條全在 NAB 6 族 | — | **INELIGIBLE（已讀）** |

標籤品質批評（僅引我在搜尋結果中看到的）：Wu & Keogh〈Current time series anomaly detection benchmarks are flawed…〉（出現於 arXiv 2603.29183 參考文獻，我未開啟原文）；TSB-UAD 論文稱某些資料集有「unrealistic anomaly density、trivial anomalies、mislabelled ground truth」（來自 OPSSAT 論文摘要之描述，間接引用）。**對 Microsoft Cloud Monitoring 與 PSM 的標籤品質我找不到獨立的批評或驗證文獻——這是缺口，不是通過。**

## 3. 排名與主備選
1. **主選：Microsoft Cloud Monitoring（ELIGIBLE_WITH_CONDITIONS）**
   - 理由：全新來源（repo 0 提及、非 TSB-AD-U、非 Yahoo／NAB／NASA／SMD／UCR 譜系）；單變量；逐點專家標籤；文獻（arXiv 2602.13288 的描述）稱可作點異常評估；約 8 MB，本機 CPU 即可；授權 MIT（repo 層級）。
   - 風險／條件（全部須寫入封存協定）：
     a. **事件長度未知**：不開標籤無法得知有多少 1–16 點事件。協定應預先登記「主母體＝全部合格序列；次要層＝事件長度 ≤16 的點／事件」，且層的定義由封存腳本在跑完分數後才套用，不先做標籤普查。
     b. **檔案數不一致**：README／文獻 67 vs tree 60（`.csv` 60、metadata `.json` 60）。差 7 條原因未知；協定必須只用固定 commit 內的 60 條，並報告差異。
     c. **有效 n**：9 個目錄（domain）＝依賴群集；統計單位以 domain 為群集做 cluster bootstrap；`ecommerce-api-incoming-rps`、`mongodb-machine-rps`、`service-unavailable` 各僅 1 條。
     d. **長度**：依 bytes 粗估（≈28 B/列，**provisional，未讀檔**）約 1–2 條可能 <240 列（`application-crash-rate-1` 小檔），會因 w240 無法成窗而被排除，須以實際列數（label-blind）決定。
     e. **資料權利**：repo MIT 未區分程式與資料；發表前須確認；原始資料與逐點標籤不進入本 repo，只提交彙總與 hash。
     f. **預訓練暴露**：公開於 2019 GitHub，且被 2024–2026 的 benchmark 論文使用；CLIP 與 Chronos／TimesFM 之訓練語料可否含此資料**無法驗證**；不得宣稱「模型未見過」。
     g. **標籤與數值同檔**；每序列附 `*-metadata.json`（466 B，內容**未開啟**，可能含描述性文字，視同可能含標籤資訊，納入密封）。
     h. 該集也可能含「無異常標籤」序列，AP／VUS 對這些序列未定義，須事前定義處理規則。
2. **備選：PSM（ELIGIBLE_WITH_CONDITIONS，但事件長度匹配弱）**
   - 理由：標籤確實分檔（`test_label.csv`）、train 無標籤、CC BY 4.0 文字已讀；但是 26 維、系統層級標籤，須先宣告單變量化規則（逐 channel 打同一標籤＝估計量改變），且很可能是長區段事件（UNVERIFIED_HYPOTHESIS）。僅在主選的事件長度檢查失敗時啟用，並明講它檢驗的是「系統級事件」而非點異常。
3. 未列入排名：TSB-UAD-only 的 Genesis／Dodgers（n 太小、單源）只可作 exploratory。

## 4. Label-blind ingestion 協定（主選；備選比照）
**可讀（confirm 跑之前）**：GitHub tree metadata、README、LICENSE、blob sha、檔案大小；下載後的**值欄與時間戳欄**（見下）；列數、時間戳規律性、缺值、重複時間戳、常數序列、數值 hash。
**不可讀**：第三欄 `Label`；任何 `*-metadata.json`；任何由標籤導出的計數、事件數、事件長度、異常率；目錄／檔名中若夾帶標籤資訊（本集檔名如 `app1-01.csv` 未見，但仍須在固定 commit 驗證）。
1. **釘版**：只取 `6a07a53c2fac495fb6831811df4c980d6c04bd10`；記錄 60 個 CSV 的 git blob sha（本稽核已從 tree API 取得，彙總摘要 `68c4bf26dc91b64d`＝逐檔 `path blob_sha` 排序後 SHA-256 前 16 碼）。blob sha 與整檔 sha256 不洩漏標籤內容。
2. **密封下載**：由一個獨立行程下載並保存原始 CSV 於唯讀「sealed/」；以位元組層級串流處理（逐行 `split(',')`，時間戳含引號但不含逗號）只輸出 `TimeStamp,Value` 到 `values/`，**不把第三欄載入任何 Python 變數、不印出、不寫日誌**。封存協定記錄此腳本的 hash。
3. **label-blind 稽核（只用 `values/`）**：沿用 `mm/p0_holdout_audit/p0_audit.py` 的 16-gram 位移不變 64-bit hash（hash mod 16==0、k-gram 至少 4 個相異值；原始值與 z-normalize 3 位小數兩版）；containment ≥0.05 對**全部已讀序列的值指紋**（Yahoo、NAB、NASA、TSB-AD-U Eva-Full 822 檔、SMD、TELCO、UCR、WSD）判重複；整檔 SHA-256 完全相同記 1.0。已讀序列的值指紋必須由已有內部副本產生，不需標籤。命中者排除，並以此判定 Microsoft 集與 IOPS／SR-CNN "Microsoft" 資料是否為同譜系。
4. **其他 label-blind 門檻**：列數 ≥240；非有限值／常數序列；時間戳規律；以時間戳 ACF 判週期（若 PPM 類方法需要）。
5. **凍結**：方法、對照（DIFF、Chronos、POLY、MP、OEWK／FIXED）、主指標、cluster 單位（domain 目錄）、空標籤序列處理規則、次要層定義（≤16 點事件）、運算上限，全部在 commit 封存後才開標籤。
6. **標籤密封**：原始 CSV（含第三欄）留在 `sealed/`，僅由封存的 scorer 腳本一次性讀取；scorer 自身以 hash 登記；任何開啟標籤前的統計（含事件長度普查）皆視為曝光並登記。標籤開啟後此集即「已讀」，帳本須更新。
7. **預訓練聲明**：凍結模型 checkpoint hash，聲明無法排除語料暴露。

## 5. 我無法追究（not faulted）／無法驗證
- 帳本結論「沒有乾淨的 confirm 來源」成立：我重算 `TSB-AD-U-Eva-Full.csv`（822 列）的 family 計數，與 X／Z 定義互相吻合（Yahoo 254、UCR 222、WSD 106、SMD 33、Exathlon 30 …），且 Microsoft／PSM／Dodgers／GHL／Genesis／Occupancy／SensorScope／KDD21（=UCR）皆不在其中。
- E-EXPAND 的 X／Z 家族分割（`ex_sets.py`）與 BASELINE_AUDIT L132–133 一致。
- 未能驗證：KPI 的 `.hdf` 與 CSV 格式；PSM 的事件長度與維數；Microsoft 集的事件長度、67 vs 60 的差異原因、metadata JSON 內容；CalIt2／AIOps-2020+／BATADAL／GECCO；CATSv2 與 NeurIPS-TS 原 repo 授權；SWaT／WADI 最新申請流程；Wu & Keogh 原文；各 TSB-UAD-only 子集的原始授權。
- 我沒有檢查使用者其他本機專案、遠端主機或 `~/datasets` 是否已有 Microsoft／PSM 檔案（無權限；P0 稽核曾做過類似檢查但針對 SKAB）。**曝光為零的主張僅限對我匯出的三個分支樹（research/）的文字檢索；其他本機授權資料夾（planb、xlstm_anomaly 等）我沒有搜。**
