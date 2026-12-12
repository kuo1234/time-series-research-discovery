# S3_DATA_REPORT｜CONF3 封存確認資料建構

## 摘要（≤15 行）
- 實際模型：`openai/gpt-6-luna`；執行環境未揭露 variant，故不宣稱 xhigh。
- 狀態：依本任務明確授權覆寫 Brief §3 的主模型專屬生成條款；資料已封存於遠端，未評估。
- CONF3_SEMI：6 bases、174 條件、3654 views。
- CONF3_UCR：29 bases、58 條件、1218 views；32 個 label-free 抽樣候選中 3 個幾何／降採樣不合格，未補抽。
- 合計：232 條件、4872 views（上限 5,700）；未來預計 encode 4872 views。
- Seed：`S3:CONF3:v1`；SEMI `202712060001–006`；UCR 抽樣／裁切 `202712060101`。
- 可見性：SEMI 222/222；UCR 29/29；全部通過。
- 執行配額：本代理 encode=0；未執行 detector、score、kNN、matrix profile 或方法結果讀取。
- UCR 外層 ZIP SHA-256：`ac4b991c701e620ae9cc5ebd57ae45593a36cc9c0b6ed5e3c4b7e466cf4783d4`；SEMI NPZ SHA-256：`f65a7117d7c3221675cfc236ebf450fa1012208987a952cbf128fab7ead94f08`；UCR NPZ SHA-256：`6780a98dcea53b087f816698fb8cc8c9cfc15b56e7855955336491775eeadc97`。

## 來源與授權

- **Seagate Soft Sensing**：遠端 `~/datasets/seagate_softsensing`；README 說明資料來自 Seagate wafer manufacturing data lake，並有匿名化說明；附 `LICENSE` 為 Apache-2.0。本次只讀 `sensor_data/anonymized.csv` 的 `s_1..s_329` 欄位，不讀 `measurement`、`label` 或類別欄位。
- **UCR Time Series Anomaly Archive 2021**：官方頁面 [UCR archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/) 連結資料 ZIP；引用 Wu & Keogh, *Current Time Series Anomaly Detection Benchmarks are Flawed...*, DOI `10.1109/TKDE.2021.3112126`。關聯 [Figshare 記錄](https://figshare.com/articles/dataset/UCR_Time_Series_Anomaly_Detection_datasets_2021_/26410744)標示 CC BY 4.0；下載壓縮檔內沒有 README/LICENSE，故授權依該記錄標示並保留此限制。
- PHM2018 Ionmill、Voraus-AD、SECOM 未使用（授權／時間序列適用性未確認）。未使用 NAB 或 Yahoo。

## 事先固定的 label-free 規則

1. **不讀標籤／方法結果**：Seagate 選段不讀 `label`、`measurement`；UCR 檔案抽樣在解析異常 start/end 前完成。只用缺值、有限值、非退化 robust range、ACF、線性趨勢比例與固定 seed；無偵測器或方法分數參與選擇。
2. **Seagate 動態代表**：只在第一個 1440 點視窗排序通道，要求 finite、robust detrended range >`1e-12`、robust/full detrended range ≥0.10。相關／週期樣通道選 ACF(24–240) 峰值最高且 ≥0.20；另一通道選線性趨勢 excursion/std ≥0.35、ACF 峰 <0.20 者中趨勢比最高。N0 固定為首窗；N1 為同通道後續固定 1440 格點中最早符合 finite/robust range 的片段。
3. **UCR ACF 與降採樣**：只在訓練前綴估計 ACF。取 lag≥24 且 ACF≥0.15 的第一個局部最大；若沒有，取 lag 24–240 最大值。估計 period >240 時，固定整數因子 `round(period/120)`，否則因子 1；以 `x[::factor]` 取樣。UCR 事件若降採樣後消失則跳過。
4. **CONF3_SEMI UCR**：以 seed 202712060001 對檔名排序後排列；只接受 train cut ≥2880、train 前綴 finite、ACF/降採樣後仍有 ≥2880 點的檔案。N0/N1 從 train 前綴以 base seed 固定抽取、互不重疊；不使用測試區數值或標註。
5. **CONF3_UCR**：排除所有 SEMI 用過的 UCR 檔，將剩餘檔名排序後以 seed 202712060101 排列；最多取前 32 個符合 train cut ≥1440、train finite、ACF/降採樣後 train ≥1440 的檔案。固定 32 個候選後才讀異常界線；僅為裁切而用，要求全異常區間位於 test-only 1440 片段內且距兩端各 ≥120 點，不可行者不補抽。
6. **N0/N1 正常段**：Seagate 及 UCR train 前綴中切出的段落皆按上述 label-free 完整性／動態規則，不依標註排除。UCR 的 N0 僅用 train 區；UCR 異常 case 僅用 test 區。
7. **事件／振幅**：核心條件及 `R_b` detrend 後 0.5%–99.5% 分位距沿用 v2；位置採 namespace seed stream。CTXPHASE96 依該 base ACF 期估算，以同序列半週期錯相位片段仿射匹配局部均值／尺度；CTXFLAT64 以局部均值加 0.15 倍原殘差替換，並限制於 base robust quantile 範圍。
8. **Seed disjointness**：核對 v2 `verify_known_seed_disjointness()` 所列 15 個已知範圍，並額外併入 CONF2 `202701010001–012`；SEMI `202712060001–006` 與這 16 組範圍交集為空。

## CONF3_SEMI base 清單

| Base / seed | 來源／通道 | 因子 | N0 原始索引範圍 `[start,end)` | N1 原始索引範圍 `[start,end)` | ACF 期／規則 |
|---|---|---:|---:|---:|---|
| `SEAGATE_s_147_202712060001` | /home/p76141495/datasets/seagate_softsensing/sensor_data/anonymized.csv / s_147 | 1 | `[0, 1440]` | `[1440, 2880]` | 24 / first_local_max_acf_ge_0.15_lag24_to_max (ACF=0.244) |
| `SEAGATE_s_242_202712060002` | /home/p76141495/datasets/seagate_softsensing/sensor_data/anonymized.csv / s_242 | 1 | `[0, 1440]` | `[1440, 2880]` | 74 / fallback_max_acf_lag24_240 (ACF=0.102) |
| `UCRTRAIN_005_UCR_Anomaly_DISTORTEDCIMIS44AirTemperature1_4000_5391_5392_202712060003` | 005_UCR_Anomaly_DISTORTEDCIMIS44AirTemperature1_4000_5391_5392.txt  | 1 | `[466, 1906]` | `[1953, 3393]` | 24 / first_local_max_acf_ge_0.15_lag24_to_max (ACF=0.825) |
| `UCRTRAIN_138_UCR_Anomaly_InternalBleeding19_3000_4187_4197_202712060004` | 138_UCR_Anomaly_InternalBleeding19_3000_4187_4197.txt  | 1 | `[65, 1505]` | `[1507, 2947]` | 183 / first_local_max_acf_ge_0.15_lag24_to_max (ACF=0.919) |
| `UCRTRAIN_218_UCR_Anomaly_STAFFIIIDatabase_41117_210720_211370_202712060005` | 218_UCR_Anomaly_STAFFIIIDatabase_41117_210720_211370.txt  | 7 | `[12950, 23030]` | `[28532, 38612]` | 864 / first_local_max_acf_ge_0.15_lag24_to_max (ACF=0.698) |
| `UCRTRAIN_116_UCR_Anomaly_CIMIS44AirTemperature4_4000_5549_5597_202712060006` | 116_UCR_Anomaly_CIMIS44AirTemperature4_4000_5549_5597.txt  | 1 | `[917, 2357]` | `[2363, 3803]` | 24 / first_local_max_acf_ge_0.15_lag24_to_max (ACF=0.827) |

## CONF3_UCR base 清單

下表範圍為原始序列座標的下採樣索引 envelope；異常註記區間取 UCR 檔名界線 `[start,end)`，事件 span 是輸出 1440 點 UCR case 的相對索引。

| Base / UCR 檔案 | 因子 | N0 train 原始範圍 | UCR test crop 原始範圍 | 原始異常界線／長度 | 輸出異常 span／長度／類別 |
|---|---:|---:|---:|---:|---:|
| `214_UCR_Anomaly_STAFFIIIDatabase_34211_125720_126370.txt` | 7 | `[16779, 26853]` | `[124369, 134443]` | `[125720, 126370]` / 650 | `[193, 286]` / 93 / strong |
| `232_UCR_Anomaly_mit14134longtermecg_8763_57530_57790.txt` | 1 | `[3611, 5051]` | `[56796, 58236]` | `[57530, 57790]` / 260 | `[734, 994]` / 260 / strong |
| `111_UCR_Anomaly_3sddb40_35000_46600_46900.txt` | 1 | `[1096, 2536]` | `[45936, 47376]` | `[46600, 46900]` / 300 | `[664, 964]` / 300 / strong |
| `093_UCR_Anomaly_NOISE1sddb40_35000_52000_52620.txt` | 1 | `[10663, 12103]` | `[51652, 53092]` | `[52000, 52620]` / 620 | `[348, 968]` / 620 / strong |
| `144_UCR_Anomaly_InternalBleeding9_4200_6599_6681.txt` | 1 | `[871, 2311]` | `[5891, 7331]` | `[6599, 6681]` / 82 | `[708, 790]` / 82 / strong |
| `171_UCR_Anomaly_gaitHunt2_18500_31200_31850.txt` | 3 | `[2394, 6712]` | `[30726, 35044]` | `[31200, 31850]` / 650 | `[158, 375]` / 217 / strong |
| `203_UCR_Anomaly_CHARISfive_10500_10995_11028.txt` | 1 | `[1132, 2572]` | `[10735, 12175]` | `[10995, 11028]` / 33 | `[260, 293]` / 33 / weak |
| `087_UCR_Anomaly_DISTORTEDsel840mECG1_17000_51370_51740.txt` | 1 | `[4071, 5511]` | `[51125, 52565]` | `[51370, 51740]` / 370 | `[245, 615]` / 370 / strong |
| `133_UCR_Anomaly_InternalBleeding14_2800_5607_5634.txt` | 1 | `[666, 2106]` | `[5159, 6599]` | `[5607, 5634]` / 27 | `[448, 475]` / 27 / weak |
| `181_UCR_Anomaly_park3m_60000_72150_72495.txt` | 3 | `[40458, 44776]` | `[71331, 75649]` | `[72150, 72495]` / 345 | `[273, 388]` / 115 / strong |
| `223_UCR_Anomaly_mit14046longtermecg_74123_131200_131700.txt` | 1 | `[5789, 7229]` | `[131054, 132494]` | `[131200, 131700]` / 500 | `[146, 646]` / 500 / strong |
| `110_UCR_Anomaly_2sddb40_35000_56600_56900.txt` | 1 | `[26333, 27773]` | `[56138, 57578]` | `[56600, 56900]` / 300 | `[462, 762]` / 300 / strong |
| `026_UCR_Anomaly_DISTORTEDInternalBleeding15_1700_5684_5854.txt` | 1 | `[144, 1584]` | `[4828, 6268]` | `[5684, 5854]` / 170 | `[856, 1026]` / 170 / strong |
| `088_UCR_Anomaly_DISTORTEDsel840mECG2_20000_49370_49740.txt` | 1 | `[11809, 13249]` | `[48543, 49983]` | `[49370, 49740]` / 370 | `[827, 1197]` / 370 / strong |
| `163_UCR_Anomaly_apneaecg2_10000_20950_21100.txt` | 1 | `[7259, 8699]` | `[20680, 22120]` | `[20950, 21100]` / 150 | `[270, 420]` / 150 / strong |
| `234_UCR_Anomaly_mit14157longtermecg_18913_24600_24601.txt` | 1 | `[12621, 14061]` | `[23395, 24835]` | `[24600, 24601]` / 1 | `[1205, 1206]` / 1 / weak |
| `147_UCR_Anomaly_Lab2Cmac011215EPG3_5000_16390_16420.txt` | 1 | `[3491, 4931]` | `[16148, 17588]` | `[16390, 16420]` / 30 | `[242, 272]` / 30 / weak |
| `119_UCR_Anomaly_ECG1_10000_11800_12100.txt` | 1 | `[2208, 3648]` | `[11412, 12852]` | `[11800, 12100]` / 300 | `[388, 688]` / 300 / strong |
| `205_UCR_Anomaly_CHARISfive_9812_28995_29085.txt` | 1 | `[3149, 4589]` | `[28444, 29884]` | `[28995, 29085]` / 90 | `[551, 641]` / 90 / strong |
| `069_UCR_Anomaly_DISTORTEDinsectEPG5_3200_8500_8501.txt` | 1 | `[1087, 2527]` | `[7819, 9259]` | `[8500, 8501]` / 1 | `[681, 682]` / 1 / weak |
| `186_UCR_Anomaly_resperation1_100000_110260_110412.txt` | 4 | `[67684, 73441]` | `[105772, 111529]` | `[110260, 110412]` / 152 | `[1122, 1160]` / 38 / weak |
| `244_UCR_Anomaly_tilt12754table_100013_104630_104890.txt` | 1 | `[70826, 72266]` | `[103779, 105219]` | `[104630, 104890]` / 260 | `[851, 1111]` / 260 / strong |
| `231_UCR_Anomaly_mit14134longtermecg_8763_47530_47790.txt` | 1 | `[1425, 2865]` | `[47131, 48571]` | `[47530, 47790]` / 260 | `[399, 659]` / 260 / strong |
| `114_UCR_Anomaly_CIMIS44AirTemperature2_4000_5703_5727.txt` | 1 | `[1488, 2928]` | `[4752, 6192]` | `[5703, 5727]` / 24 | `[951, 975]` / 24 / weak |
| `016_UCR_Anomaly_DISTORTEDECG4_5000_16900_17100.txt` | 1 | `[2406, 3846]` | `[15950, 17390]` | `[16900, 17100]` / 200 | `[950, 1150]` / 200 / strong |
| `180_UCR_Anomaly_ltstdbs30791ES_20000_52600_52800.txt` | 1 | `[8981, 10421]` | `[51795, 53235]` | `[52600, 52800]` / 200 | `[805, 1005]` / 200 / strong |
| `236_UCR_Anomaly_mit14157longtermecg_19313_46350_46390.txt` | 1 | `[1618, 3058]` | `[45916, 47356]` | `[46350, 46390]` / 40 | `[434, 474]` / 40 / weak |
| `024_UCR_Anomaly_DISTORTEDInternalBleeding10_3200_4526_4556.txt` | 1 | `[386, 1826]` | `[4051, 5491]` | `[4526, 4556]` / 30 | `[475, 505]` / 30 / weak |
| `215_UCR_Anomaly_STAFFIIIDatabase_36276_106720_107370.txt` | 1 | `[3277, 4717]` | `[106485, 107925]` | `[106720, 107370]` / 650 | `[235, 885]` / 650 / strong |

## 條件、可見性與驗證

- **SEMI 每 base 29 條件**：N0、N1、BEN_LVL、BEN_AMP；W×2 (`SPIKE4_a0.4`, `SHIFT32_a0.4`)；S×6 (`SPIKE4_a5`, `SHIFT128_a3` × SAME/NEAR/FAR)；WS×12；scope W×3 (`BUMP16_a0.5`, `VAR64_a0.06`, `FREQ96_a0.1`)；另加 `CTXPHASE96`、`CTXFLAT64`。共 6×29=174 條件。
- **UCR 每 base 2 條件**：N0、UCR；輸出 29 bases ×2=58 條件。UCR 事件長度以降採樣後點數判類：≤40 weak，否則 strong；type 含原始檔名及原始／下採樣長度。
- i94 renderer `Own` + `draw`（renderer SHA-256 `ac1d3472c357f0cb6c59ed53e91f2f8d293aae316b3c3b6d1305569ad8c1128c`）生成 21 張 240×240 灰階 view；每條件 raw SHA-256 與 21 個 pixel SHA-256 均列在各 manifest。
- 可見性檢查：SEMI 222/222 個事件至少一個 view 的事件欄像素與該 base N0 不同；UCR 29/29 通過。
- `test_fixture_v3.py` 3 項單元測試通過；`test_built_data.py` 檢查 NPZ dtype/shape、條件數、raw hash、manifest 對齊、事件範圍／可見性、UCR 檔案互斥及 ≤5,700 views，全部通過。測試不含 detector／score。

## 遠端產物與 SHA-256

| 產物 | 遠端路徑 | SHA-256 |
|---|---|---|
| UCR 外層 ZIP | `~/core2612/S3_DATA/ucr_raw/UCR_TimeSeriesAnomalyDatasets2021.zip` | `ac4b991c701e620ae9cc5ebd57ae45593a36cc9c0b6ed5e3c4b7e466cf4783d4` |
| UCR 內層 ZIP | 外層 ZIP 內 `UCR_TimeSeriesAnomalyDatasets2021.zip` | `5922fa2179f0578963225247762af339a282770ff71932b80293fb482089aac2` |
| Seagate CSV | `~/datasets/seagate_softsensing/sensor_data/anonymized.csv` | `9da3814aaa94d7f9be9d605227ea434aa079556b0870e9b52bba86788286e118` |
| CONF3_SEMI NPZ | `~/core2612/S3_DATA/conf3_semi/cases.npz` | `f65a7117d7c3221675cfc236ebf450fa1012208987a952cbf128fab7ead94f08` |
| CONF3_UCR NPZ | `~/core2612/S3_DATA/conf3_ucr/cases.npz` | `6780a98dcea53b087f816698fb8cc8c9cfc15b56e7855955336491775eeadc97` |
| CONF3_SEMI manifest | 本地 `manifest_conf3_semi.json` | `0261275ccce45791a537972e6e66a73b10b9b540bb55a47ff3d4318bfa88cf2e` |
| CONF3_UCR manifest | 本地 `manifest_conf3_ucr.json` | `b50b46e2ea7c7bbf4d4bc1331e4c8fac2107090582e6a2ea0a761987f3007af4` |

每份 manifest 的 `cases` 陣列包含每個條件的 raw SHA-256 與 21 個 view pixel SHA-256；manifest 本身及兩個 NPZ 均留在遠端，manifest 副本在本機 `stage3/agents/S3_DATA/`。

| 本機程式 | SHA-256 |
|---|---|
| `fixture_v3.py` | `366fe177e9097b0c3dffca0e271343cc7adc208d310dfd30fc195aec4501957e` |
| `build_conf3.py` | `07cf9e3de3e827ffa8554eb45b6aa01a0ac9ffc8379f19c72b311bfcfb0857e9` |
| `build_ucr.py` | `8b5f489da323ec198ce2f0d94a481607917221eeca1f66c857f057752b431aea` |
| `test_fixture_v3.py` | `db4d9579722443d9bd025e0a9cb34d35dd4fe09fec4024300778448fcfff897d` |
| `test_built_data.py` | `803652d2b8d66f1367d7cc7697abf25be89ecf2966cdde608be6e5e1a2223799` |
| `make_report.py` | `05a172c4ed2d75081512c9c6a33ac3cbca74743dcf7319295186d8e90e225ad4` |

## 執行環境、限制與隔離

- Python `3.12.3`、NumPy `1.26.4`、Matplotlib `3.10.7`、SciPy `1.16.3`、pandas `2.3.3`；指定 `~/vlm4ts_phase_r/venv/bin/python3` 執行。Renderer source SHA 已記於 manifest。
- 實際來源限制：Seagate CSV 沒有使用 timestamp，按原始 CSV row order 視為序列；選段未使用任何 `label`，因此不能聲稱標註意義上的完全正常。UCR train prefix 依 archive protocol 視為正常。
- 降採樣為固定整數點取樣 `x[::factor]`，未做 anti-alias 濾波；週期估計僅是 label-free ACF 描述量，不宣稱是唯一真週期。
- UCR 32 個固定候選中 2 個單點異常在降採樣格點上消失，另 1 個異常太長而無法留足兩端 120 點；三者均依預定幾何條件跳過且未補抽，最終 29 bases。
- UCR 異常端點以檔名 `[start,end)` 解讀；這是本建構的明確座標慣例。UCR 壓縮檔不含授權文字，CC BY 4.0 依 Figshare 對應資料集記錄。
- 透明揭露：前期資料盤點曾以 `head -5` 顯示 Seagate CSV 前五列，終端輸出因此短暫包含 label 欄。未據此挑選或分析片段；後續建構器僅用 `usecols=s_1..s_329`，不讀標籤欄。
- 本代理只讀來源、依 label-free 規則取段、注入事件、使用 i94 renderer 繪圖、做像素可見性檢查及雜湊。未執行任何偵測器、分數、kNN、matrix profile、ViT encode，未讀取任何方法結果；encode quota 使用 0。未 git commit。
