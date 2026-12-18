# SCOUT9｜一次確認的公開資料候選（2026-12-18）

**偏離與限制**：按 PLAN 僅桌面調查。未取訊號或標註、未讀標籤陣列、未進封存區、未跑方法或 GPU。文獻彙總不能證明來源互斥、有效事件組數或前綴純度。下列是由多通道固定取一通道的候選；臨床事件未必能由該通道辨識。成本與檢出力是規劃估算。沒有新增模型結果，故無新 LOGO、分層或五口徑估計。

**直接 GO：0。建議先保留開標機會。** 若正常前綴為硬要求，五者均不宜開標。若 Owner 願另訂「自然起始段校準」的單領域轉移問題，優先核 MGH；只有它名目人數足以檢出 +1.86 pp。Helsinki 可做較小的外部轉移，不能替代足量確認。另三者目前降優先，重審條件見下。不可逐庫試到顯著。

## 候選表（依序；版本連結見同號證據）

條數為固定單通道後、未做完整性或重疊篩選的上限。通道缺失即記缺，不按標籤、分數、訊號品質或表現換導程。公開均可依所列條款直接取得，仍須保留歸屬與適用的相同方式分享義務。末兩欄為全部原生發布長度的估計，僅計共享編碼。

|來源|取得／授權|領域|獨立單位|條|固定通道|長度與頻率|約窗|約小時|
|---|---|---|---|---:|---|---|---:|---:|
|MGH CinC18|公開 ODC-By 1.0|睡眠 PSG|公開 training 994 人按人|994|C3-M2|200 Hz 床上 7.5±0.67 h 約 540 萬點|89460000|484.48|
|Helsinki NICU|公開 CC BY 4.0|新生兒 EEG|79 嬰各一組|79|原始 C3|256 Hz 中位 74 min IQR 64–96 約 114 萬點|1720320|9.32|
|CARE|公開 CC BY-SA 4.0|風機 SCADA|36 台按場與資產合併；3 場|95|有功功率平均值|10 min 一年加 4–98 日 約 5.31–6.67 萬點含缺口前|77964|0.42|
|SHDB-AF|公開 ODC-By 1.0|Holter ECG|有節律標記子集 93 人按人|98|modified CC5|原 125 Hz 發布 200 Hz 約 24 h 1728 萬點|28224000|152.85|
|LTAFDB|公開 ODC-By 1.0|Holter ECG|文獻 84 人按人須覆核|84|物理通道索引 0|128 Hz 通常 24–25 h 約 1106–1152 萬點|15805440|85.60|

|來源|標註與語意|品質限制|文件比例|前綴|血緣風險|本次建議|
|---|---|---|---|---|---|---|
|MGH CinC18|MGH 認證技師逐點目標覺醒連段|單夜單評者且邊界擴張與未評區|平均 4.88% 點|無保證 P|MGH 睡眠室；核 UCR apneaecg/BIDMC/呼吸來源|有條件：足量但須改前綴與長度契約|
|Helsinki NICU|三專家逐秒癲癇發作取多數連段|讀者分歧且局灶可能不在 C3|39/79 一致有發作；非點率|無保證 P|赫爾辛基新生兒；查 UCR 未明生醫來源|有條件：成本低但僅次級轉移|
|CARE|作者依故障簿與專家判定故障前區間|A 起點推估且同機檔可重疊|45/95 檔；非點率|官方 train 邊界但未保證純正常|葡 EDP 與德國兩場；核 Power 及 UCR|不行：群聚與 K=1 風險|
|SHDB-AF|心臟科醫師逐搏 AFIB 節律轉區間|非目標節律未完整標記且持續 AF|論文平均 AF 負荷 19.5±27.6%|無保證 P|日本埼玉 2019–23；核 UCR ECG 與舊 Holter|不行：過長且組數不足|
|LTAFDB|PocketECG 初標技師覆核 atr 的 AFIB 節律區間|持續 AF 可能全段異常；qrs 不可替代|二手 33/84 負荷≥95%；非總點率|無保證 P|Northwestern；AF Termination 同源且核 LTDB/UCR|不行：高負荷且過長|

**P（建議，未實施）**：在最終固定時間軸上設 `train_end=60*floor(T/600)`（前約 10%）；只看長度。這段可能含事件，禁止依首事件後移、挑乾淨段或開標後剔除污染者；若要保證正常，需額外取得採集協議保證的正常基線，否則停。未列整體點率者未找到可直接套用於所擬標籤定義的可靠比例，不能以陽性檔率代替。

### 證據及判斷

1. [CinC 2018 v1.0.0](https://physionet.org/content/challenge-2018/1.0.0/)｜[床上時間](https://moody-challenge.physionet.org/2018/data)｜[評者](https://archive.physionet.org/challenge/2018/papers/CinC2018-049.pdf)｜[點率](https://archive.physionet.org/challenge/2018/papers/CinC2018-050.pdf)｜[通道](https://nemar.org/dataset/nm000225)。只取公開 training，無需官方隱藏測試。RERA 前擴 2 秒、後擴 10 秒，其他合資格覺醒前後各 2 秒。建議以官方 +1 最大連段為事件，−1 未評段不當正常；選窗與 K 完全看不到遮罩，另報落入未評段的預算、不得重選。床上時間只是檔長代理。若另訂縮短方案，可預先固定每人取原速起始 min(T,900000) 點（最多 75 分鐘、共約 1,491 萬窗），會偏向入睡期且無法預知有效人數；不能再回頭選整夜。另一選擇是保留整夜並先解決長序列讀出成本。兩者須在取得前擇一。
2. [Helsinki 固定版](https://doi.org/10.5281/zenodo.4940267)｜[資料論文](https://doi.org/10.1038/sdata.2019.39)｜[總長約 112 h](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711471/)。22 位一致無發作；39 人是三人共識描述，不能當作多數決後的測試組數。若選用，可事前固定抗混疊後 64 Hz（約 43 萬窗；最長約 257 分鐘仍可能超界），逐秒多數決映至半開時段。此轉換改變 240 點涵蓋秒數，須另凍結。
3. [CARE 固定版](https://doi.org/10.5281/zenodo.15846963)｜[論文 §3](https://arxiv.org/html/2404.10320v2)。依新版摘要 45/95，舊文為 44。以總 89 turbine-years 粗估，有缺測；每檔用官方 train/prediction 交界，不能用狀態標籤洗前綴。風場間須先證實同一物理量與欄位；匿名時間平移使同機重疊難查。TEST 少於 6,240 點不可能有第二席（約 43.3 日）；故障前長區間也可能近乎必命中。待新增獨立風場、原時間去重證據與足夠長測試段才重審。
4. [SHDB-AF v1.0.1](https://physionet.org/content/shdb-af/1.0.1/)｜[論文](https://doi.org/10.1038/s41597-025-04777-4)。按 Methods 的 98/93，排除另 30 筆無節律註記者，不用整庫人數（頁面與 README 口徑有差）。須由保管人按標註可用性清單分離，不以 AF 陽性選人。
5. [LTAFDB v1.0.0](https://physionet.org/content/ltafdb/1.0.0/)｜[人數](https://www.nature.com/articles/s41598-021-97308-1)｜[負荷分布，二手](https://vajira.info/ECGBench/datasets/long-term-af-database-ltafdb.html)。原始採集與 BIDMC 數位化分開查。兩個 AF 庫均擬用 AFIB 起至下一非 AFIB 節律或記錄終點；確認註記語法與未標段含義後才可用。長發作容易被任一窗碰到。需新增獨立病人、可證正常前綴與原速長序列成本核可才重審；切片不增 n。

## 排除帳與來源稽核

核 S4 `data_manifests/README.md`、`groups/dev_series/provenance/exposure_registry` 各 v1 與指定 S4/S5 偵察、取得報告。870 條實際 family 全排：CATSv2、Daphnet、Exathlon、IOPS、LTDB、MGAB、MITDB、MSL、NAB、NEK、OPPORTUNITY、Power、SED、SMAP、SMD、SVDB、SWaT、Stock、TAO、TODS、UCR、WSD、YAHOO。另排 UCR2021 全 250（含 apneaecg、sddb、Fantasia、BIDMC、CHARIS、STAFFIII、ECG、resperation 等衍生與加噪版），1,890 列名冊另含 SKAB、Seagate Soft Sensing、TELCO、Yahoo A1–A4 等；INCART、MCM、PSM、EDB、QTDB 與所有同源改版禁用。五候選均未見名冊同名命中。S4/S5 已查 CARE 和兩 AF 庫的文件；僅 metadata 接觸不代表資料曝光，也不保證乾淨。S4 provenance 已將 Power 指向荷蘭設施 1997 需求，降低 CARE 同源疑慮，UCR 泛名仍待查。

- [AFDB](https://physionet.org/content/afdb/1.0.0/) 25 筆僅 23 有波形；[VFDB](https://physionet.org/content/vfdb/1.0.0/) 22 筆；[CUDB](https://physionet.org/content/cudb/1.0.0/) 35 筆但 VF 起始僅近似、無可靠完整區間保證；[CHB-MIT](https://physionet.org/content/chbmit/1.0.0/) 原 23 cases 僅 22 人，後加 case 仍不足。無須冒舊 ECG 血緣或重複個案風險。
- [ESA-ADB](https://doi.org/10.5281/zenodo.12528696) 至多 3 任務且含 rare nominal；[TSB-UAD](https://tsb-uad.readthedocs.io/en/latest/evaluation/datasets.html) 扣曝光家族後，Dodgers 單匝道、ECG 同一長記錄切片、SensorScope 23 條、GHL 單迴路、Genesis 單示範設備、Occupancy 房間分類均不足。新 [TAB](https://arxiv.org/abs/2506.18046) 是彙編，不能整包認作新來源。依 S5 排除 NoBOOM 路徑洩漏、ChronoGraph 共平台。沿用 [Wu & Keogh](https://arxiv.org/abs/2009.13807) 的末端偏差、標錯與過易風險作檢查項，未據此聲稱作者審過上述五庫。

## 成本及檢出力

依 `PREREG_S12_FUSE_V.md`、`S12_R/R01/{PLAN,REPORT}.md`：前綴有限分數校準與 p99；從 train_end 每 60 點取完整 240 點至絕對右界 `60 floor(T/60)`，K=ceil(N/100)，B0 先、L12 OM-PERM 偶數席，共用起點距離 <120 的 NMS，逐窗 float64 直接均值、缺值遮罩、同分早窗。K=1 時完全相同。相交算命中，無事件只算負擔。保留 R01 的正常點聯集及分段負擔（DEV 曾增加約 18% 正常超標點）。

`R01/index.csv` E0 實跑 T=1,000–900,000，按每條 `floor(T/60)−3` 共 489,018 視圖；`S12_FUSE/V/{COST,RESULTS}.md` 編碼 9,534 秒、全程 50,720 秒，長例 14,997 窗用約 458–479 秒。表用總點/60 × 0.01950 秒，總點假設見 `tables.py`；長例可達約 0.032 秒/窗。R1 不需第二次編碼，但近鄰讀出、記憶體與 I/O 不能按此線性外推。實跑上界非硬上限。

**已曝光資料上的探索，僅作設計先驗**：559 條、226 組，召回有效 558 條、225 組。用 R01 組等權 bootstrap 95% [0.557,3.291] pp 的寬度近似常態 SE，`SD≈√225×(3.291−0.557)/3.92=10.46 pp`。固定一次配對比較，獨立同分布、等權、同變異、雙側 α=.05、80% power，`ceil(((1.960+0.842)×SD/δ)^2)`（程式用未捨入分位數）：δ=1.86 pp 需 **249 組**，縮至 1 pp 需 **860 組**。前者若僅半數有測試事件約需招募 498 組。30–40 組只是偵察門檻。百分位區間不對稱、既有選擇樂觀偏差、異質性與同場相關均可能使估算失準；不是保證通過所有研究判準。

## 第二階段建議，未執行

1. Owner 先決定正常前綴要求、唯一來源與轉換、有效組不足的處理；凍結通道、版本、身分分組、切點、缺值、重採樣、跨界事件、未評遮罩、成本上限與一次判讀。預先承諾全數納入規則，不按事件挑檔。
2. 獨立保管人核授權、上游原始記錄與病人／設備交叉表。僅放行無標籤 x、匿名組、時間軸與 train_end；混檔隔離按白名單抽取，移除可洩漏檔名、診斷、狀態及註記。標籤、對照鍵、原包加密分權封存，記 SHA、存取紀錄；不能安全分離即停。
3. 依既有序列化規格驗證雜湊測試向量，原始及轉換後分別核 T、缺值、時間戳、數值 SHA-256 與標準化 SHA。逐一對 S4 `groups_v1.raw_sha256`、`dev_series_v1.sha256/z_sha256` 的 1,120 條及 R01 `index.input_sha` 的 559 條雙查（是子集，非相加）。另查內部重複、滑動片段、比例平移、重採樣與上游 ID；整組隔離疑似同源，未解即停，無 hash 命中不能證明互斥。
4. 核可後才做無標籤長例成本與格點檢查；同硬體凍結 B0/R1 全部窗、K、負擔所需分數、程式與指紋。再由保管人一次評估，組內先平均、組間等權、按組重抽 10,000 次，報有效組、事件可覆蓋率、無事件與負擔、同分敏感度；不回調、不增臂、不改資料。
