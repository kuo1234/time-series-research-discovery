# P1b：SWaT 優先的資料集適配性審查

> 後續owner決定（2026-10-23）：先使用Kaggle版本。已採 `yeeeaten/swat-a1` v1並取得兩個指定檔、核對header；詳見 [來源決定與取得紀錄](SWaT_kaggle_source_decision.md)。下文保留先前P1b審查原貌；等待官方申請已不再是owner選用Kaggle的工作流程阻擋。官方等價性與完整label/data gate仍未證明。

查核日：2026-10-23（Asia/Taipei）。依 [PR #14 review 5628055465](https://github.com/kuo1234/time-series-research-discovery/pull/14#pullrequestreview-5628055465) 與 [Issue #13 任務](https://github.com/kuo1234/time-series-research-discovery/issues/13#issuecomment-6364631343)，只查公開頁面、官方 README／summary／LFS pointers 及 Kaggle metadata；未下載 SWaT/HAI/SKAB 原始資料，未做模型、GPU、訓練或付費 API。

## 唯一判定與選擇規則

**`P1B_DATASET_SOURCE_OR_LABEL_BLOCKED`**。唯一主要提案是 **官方 SWaT A1/A2 Dec 2015 physical historian（Normal v1 + Attack v0）**，但本工作尚無可核實的申請核准／授權檔案清單、binary hash、實際 row/schema/point-label 對齊。Kaggle 鏡像均為 `UNVERIFIED`，不能據此啟動新 preflight。此結果不表示 SWaT 不適用，也不表示所有備選都不可得。

本輪採 metadata 準則依序判斷：①可追溯版本與使用條款；②獨立 normal history 與 timestamp/point labels；③物理關係與非重複 channel pair；④fit/calibration 完整窗口與全評估期間；⑤可核准的下載／運算預算。SWaT 是任務指定首選；不合格時**報阻擋**，不根據模型成績移到另一資料集。HAI 是來源較清楚、值得 owner 選用的備選；SKAB 的短檔與授權表述需再核對。本文只凍結 SWaT 的一份新設計，不平行建立三套 pilot。

舊 P1 `P1_CPU_PREFLIGHT_BLOCKED`、pair [34,35]、manifest、裁切與無事件結果保持原樣。SMD interpretation 索引未知只阻擋 affected-channel coverage／關係歸因；有經驗證 point labels 的一般窗口異常 quality–compute 研究仍可成立。**本輪不提升舊 P1，不重調 SMD，不宣稱 CLIP 陰性性能。**

## 1. 官方與鏡像來源

### SWaT：已核查與仍缺的證據

[iTrust SWaT characteristics](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/) 明列 A1_Dec 2015：7天正常＋4天攻擊、51 sensors/actuators、normal/abnormal labels、41次 launched attacks；不把41直接當作有效可見事件數或純關係事件。A2更新說明 Normal v1 從 v0 刪除開頭30分鐘排水維護，LIT101在該段的變化並非正常水流。此版本差異不能靠檔名猜測已套用。[官方版本清單](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/summary-of-available-datasets/) 另有2017/2019/2023/2026版本，不能混進A1；100-hour normal run亦不能代替4天攻擊集。

[官方條款](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/terms-of-usage/) 要求 credit、出版後通知，且禁止私下／公開分享資料；[申請頁](https://www.sutd.edu.sg/itrust/request-for-datasets/) 需姓名、機構及機構email，並要求個資同意。未代用戶填表／同意或寄信。核准紀錄目前 `NOT PROVIDED`；這是本工作未確認，不能推斷用戶從未取得。原始檔不進Git，連未來抽取的raw rows／原始曲線圖是否可分享亦須符合實際授權，不能預設轉成PNG就可公開。

官方公開頁未列A1檔案bytes、SHA或確切rows，也未在該條目明列取樣率。1秒取樣是常見論文描述，**需未來用授權原件timestamp驗證**；本輪不把文獻中的495,000／496,800 normal rows、449,919 attack rows當作官方清單。僅duration足以顯示W224在量級上可行，不能證明沒有缺口或足夠可辨識事件。attack scenario PDF／tag dictionary應隨授權版本核對；目前未確認可存取變體具相同欄位、事件表與對齊規則。

### Kaggle：實際 public API metadata（非binary驗證）

2026-10-23查閱 `https://www.kaggle.com/api/v1/datasets/view/{owner}/{slug}` 及 `.../datasets/list/{owner}/{slug}`。保存選取欄位、endpoint、回應byte數及回應SHA-256於 [sources/](../experiments/frozen_clip_p1b/sources/)；檔案清單無分頁遺漏（hasNextPageToken=false）。**回應hash不是資料檔hash**；metadata未提供可對照官方binary的checksum。

| 鏡像 owner/slug | 版本／API總bytes | 檔案（bytes） | 平台license／資格 |
|---|---|---|---|
| [vishala28/swat-dataset-secure-water-treatment-system](https://www.kaggle.com/datasets/vishala28/swat-dataset-secure-water-treatment-system) | v3；844,392,461 | attack.csv 15,162,438；merged.csv 426,855,390；normal.csv 402,374,633 | CC0；`UNVERIFIED`。CSV命名／體積不能證明A1等價。 |
| [yeeeaten/swat-a1](https://www.kaggle.com/datasets/yeeeaten/swat-a1) | v1；377,576,958 | SWaT_Dataset_Attack_v0.xlsx 116,016,616；Normal_v0.xlsx 130,993,435；Normal_v1.xlsx 130,566,907（後兩者完整prefix均為SWaT_Dataset_） | Other (specified in description)；`UNVERIFIED`。僅attack＋normalv1已246,583,523 bytes，遠超25MiB。 |
| [meera0405/swat-dataset](https://www.kaggle.com/datasets/meera0405/swat-dataset) | v2；310,536,674 | SWaT_Data_100Hrs.xlsx 159,381,587；preprocessed_dataset.csv 151,155,087 | MIT；`UNVERIFIED`。100Hrs命名不證明是A1 attack set。 |

三者都沒有核實iTrust再散布許可、原件hash相等、schema或label完整性。上傳者選CC0/MIT不能覆蓋上游條款。另查 `vishala28/swat-dataset-logs-for-anomaly-detection` 在web工具回404；不能據此說Kaggle沒有SWaT，故另用上表實際可查API。鏡像可作檔案庫存線索，**不作授權繞道**。

## 2. HAI / SKAB：只作備選適配比較

| 候選／固定版本 | labels / split / physical task | 大小、窗口、限制 |
|---|---|---|
| [HAI 22.04，commit 2a814cebc9a66b06c9e5cd545e2d72e65d383737](https://github.com/icsdataset/hai/tree/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai-22.04) | 官方train/test分開；summary列train1正常26h、test1 24h/7 attacks；86 tags＋timestamp＋Attack（88欄）。22.04已取消attack_p1/p2/p3；attack不是逐通道因果標籤。flow/pressure如P1_FT03/P1_PIT01有工業意義，但同一物理連接與正常模式須依manual核對 | LFS pointer train1=53,190,281 B、test1=50,536,532 B，合103,726,813 B。133-byte pointer不等於資料大小。官方continuous timestamps與summary支持1Hz長度量級，未下載驗證確切rows／eligible事件數。normal歷史足夠Q20的1288點量級。 |
| [SKAB v0.9.0，commit 80bac4a00d9cd2a277a6fda8f6a6d5936b892bd2](https://github.com/waico/SKAB/tree/80bac4a00d9cd2a277a6fda8f6a6d5936b892bd2) | 8 signals，逐列anomaly/changepoint，另有anomaly-free.csv；Pressure/RateRMS為pump後壓力／循環流量。沒有固定官方train/test分法，不能按看過異常後裁normal prefix | tree列anomaly-free.csv=814,703 B、valve1/1.csv=110,330 B；bytes不證明rows/取樣率。短實驗檔不保證R32/Q20隔離可行；未直接讀檔驗證，不能宣稱每檔都太短或已可用。 |

HAI的 [README](https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/README.md) **內部表述不一致**：License段寫CC BY-SA 4.0，schema.org metadata寫CC BY 4.0。保守記錄兩者，不能只挑較寬鬆者；暫以更嚴格BY-SA作規劃、正式散布仍需確認。來源由原作者直接提供，無需使用不明鏡像。詳見 [train1 summary](https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai-22.04/summary/summary%28train1.csv%29.txt)、[test1 summary](https://github.com/icsdataset/hai/blob/2a814cebc9a66b06c9e5cd545e2d72e65d383737/hai-22.04/summary/summary%28test1.csv%29.txt)。

SKAB [repository README/license](https://github.com/waico/SKAB/blob/80bac4a00d9cd2a277a6fda8f6a6d5936b892bd2/README.md) 宣告GPL-3.0；[作者Kaggle版本](https://doi.org/10.34740/KAGGLE/DSV/1693952) 有AGPL-3.0表述，需區分程式與資料適用範圍後再散布。README把34個anomaly datasets與35個含normal資料檔分開計數，不能當成35個獨立攻擊case。

**取捨**：SWaT有指定優先性、process tags與長normal/attack episodes，適合先完成來源gate；HAI在直接官方取用與summary方面更容易核實，若owner決定放棄等待SWaT，可另核准HAI，不需要等CLIP失敗才改資料。SKAB適合小型幾何/CP任務，不能因低bytes就認定符合本窗口protocol。三者都沒有「只改關係而所有單變量線索不變」的獨立真值。

## 3. 唯一新資料＋評估設計（待另案核准）

**命名 `SWAT_PAIR_WINDOW_V1_DESIGN`，設計凍結於本次commit；未執行／未宣稱可用。** 任一來源、schema、pair、normal history失敗即停止，不自動換鏡像／pair／版本。

1. **來源gate**：取得授權A1/A2 physical inventory與Normal_v1/Attack_v0，記錄原始bytes/SHA-256、sheet/header/decimal/date parsing、原生units與scenario表版本。normalv1已移除的30分鐘不得再刪一次。禁止用讀attack值／標籤決定修正parser；parser對齊以文件與timestamp不變量核對。預期51tag、唯一時間戳／1s步距不符即報差異。遇missing/gap拆成完整連續段，不跨gap補值／造label。
2. **pair先於attack labels**：唯一物理候選FIT101（流入）與LIT101（tank level）。來源dictionary必須證實tag與units；這是流入影響水位變化的候選，不是兩曲線應同形或完整質量守恆。排水／泵浦等未觀測量會破壞簡單關係，因此不推因果根因。fit內檢查finite/nonconstant及normal差分動態；若每通道normal標準差為0，或兩通道fit Pearson |r|≥.995（near-duplicate guard），停止本pair，不換下一對。這些篩選只用normal資料，不使用scenario受攻擊通道。
3. **fit/calibration**：Normal_v1按原始順序前80% fit、後20% cal；W224/S56，各split與連續段獨立grid。R32、Q20用時間均勻索引floor(j(M-1)/(count-1))，raw support完全落各split。fit至少1960連續點、cal至少1288連續點才有32/20窗口；實際更多並不等於可泛化。任何原件／scaler／reference／grid／演算法變更均產生新protocol，而非改舊manifest。
4. **新scaling（不是修舊SMD）**：每通道fit-only q01/q99，numpy線性quantile。中心c=(q01+q99)/2、半寬h=(q99-q01)/2，圖中y=tanh((x-c)/h)。h≤0停止。雙列／獨立圖同映射、相同x軸、無per-window autoscale；原units與c/h保存。沒有硬裁切，但tanh會壓縮幅度，**不可宣稱無失真**。逐split報raw超[q01,q99]比例、|z|>2/4比例、|y|>.99飽和率、端點量化碰撞、導數sech²(z)/h與raw幅度；不依test重估quantiles。這是允許overflow的顯式新政策：test saturation>.99超20%或normal cal超5%即停止；各通道與所有split都報，未達門檻也不代表細節保留。
5. **prospective horizon**：評估涵蓋授權Attack_v0完整期間，以首末timestamp把horizon切為4個等時間長度區塊（不假定原件恰有4個24h日）；前2塊僅feasibility、後2塊held-out，進held-out前不得用前兩塊調參。每塊從**全部完整連續W224/S56窗口**以均勻索引選24個，總N=96；窗口不得跨block，grid從每個block／連續段首筆起算，不讀label挑窗。每塊不足24窗即停止，不換期間。所有grid起點、選取IDs與support在模型／GT前鎖定，之後由獨立label audit計數。整段只是horizon，不代表96窗足以覆蓋所有事件。
6. **label audit與可用性**：按timestamp核對Normal/Attack欄與scenario時間；endpoint convention依原件文件，無法定義則保留歧義。41 launched attacks不強制等於contiguous正label spans；逐項報差異，不回填「成功攻擊」。報完整全期間事件數、前後半獨立事件數、完整grid幾何eligible數、sampled-window eligible數、normal/abnormal窗口數與pair受影響coverage（只在tag/scenario有根據時）；relation-only recall始終不可由attack label推出。若任何半部sampled eligible事件少於3或沒有normal窗口，標 `PILOT_INCONCLUSIVE_INSUFFICIENT_COVERAGE`，不擴N或移到攻擊旁；三事件仍只屬feasibility，非統計power證明。
7. **matched comparison**：同pair、same input history、same R/Q/N、same scaler/time grid，比2張224²單圖與1張224²雙列圖；另有半高單圖control、獨立reference-min scorer（同features重用，不額外encode）、交替單通道/單圖control（window ordinal parity，揭露coverage損失）。保留窗口級tuple距離；panel pooling移除明確時間位置，可能不敏感於lag。只要numeric/independent controls同等便宜就停止視覺關係主張。
8. **numeric-only**：raw物理units另存，使用fit z-score（非tanh）建立normal-only ridge ARX，預測ΔLIT101：自身差分與FIT101 lag0..8；ridge=1e-3，截距不罰，fit內前/後半選lag後全fit refit，兩臂資訊只有同pair。另列univariate AR消融。這是未來baseline fitting成本，本輪沒有擬合。calibration決定固定99% threshold、Q20可行性不足時停止；比較window RMS residual、window AP、false proposals、每事件rank/win/loss，不以numeric residual直接宣稱根因。
9. **評估範圍**：sampled窗AP只針對抽到的窗，不稱完整序列AP；未抽到的窗沒有model score，不填零。event one-to-one最大匹配，IoU≥.1（.3僅附表），full分母與sampled eligible分母並列，所有未覆蓋事件透明列出。候選不重疊、每4096點block上限K8；稀疏96窗下K通常不binding，也需報實際候選。normal false proposals除以**被評分窗口支持域聯集**中的normal點，另報整段未評分比例。Event-F1退步.02只供owner後續目標，不據少數case當統計STOP。前/後半、daily case得失與描述性不確定性均報；不能把重疊窗當獨立樣本做CI。

此設計選一般異常品質／成本，不保證relation-only成績；所謂獨立held-out cases是不同後段episodes，不是不同工廠或不同資料分布。attack labels可有延遲與物理後效，不用事後擴padding救召回。

## 4. 完整成本帳：估計不等於授權

### 資料／CPU新預檢的提案預算

本輪沒有data input transfer，只有小型metadata/source查閱；新來源檢查應先顯示file inventory、申請/條款及bytes，再另核准**總下載≤512MiB、raw+解包暫存≤2GiB、CPU wall≤30min、RSS≤2GiB、diagnostic≤64圖**。這不是已給的額度。以yeeeaten庫存作量級參考，兩個xlsx約235.16MiB，並不表示可合法使用該鏡像或官方原件同大小。超512MiB不得用切斷zip／換鏡像繞過；須重審預算。xlsx需本地逐row parser，網路Range不能保證抽header而不取大量archive。只取physical檔與必要label/schema，排除PCAP。SHA驗證、timestamp/gap、units、scaler、全fit/cal/test saturation掃描均算CPU成本；raw不進Git。

HAI train1/test1約98.92MiB，也超原25MiB額度；SKAB上述兩檔約0.88MiB，但不能從byte反推normal/abnormal窗口數。實際rows、normal/attack counts、每tag飽和量本輪均 `NOT MEASURED`，須合法來源gate後才計算，不能用典型論文數字代填。

### 未來tiny CLIP proposal（仍需另外批准）

令N=96 evaluation windows，R32、Q20：

| 臂 | 圖片／image-equivalent backbone encodes（cache一次） | 其他成本 |
|---|---:|---|
| same-pair獨立滿高單圖 | 2(N+R+Q)=296 | 2個圖renderer、reference/cache與NN search |
| joint雙列圖 | N+R+Q=148 | 一個renderer；兩個panel descriptor/tuple search |
| 半高單圖control | 296 | 相同兩通道、相同解析度，非少看通道 |
| 交替單通道control | N+Q+2R=180 | 只有半channel-time coverage，不能取代完整baseline |
| joint features獨立min-reference scorer | 0額外 | 重用148的features；額外NN與cal評分仍計時 |
| numeric AR/ARX | 0 | CPU正常fit/lag選擇/cal/scoring；不是零總成本 |
| 合計（單次各臂） | **920** | 不含重複／warmup，後者必須計入額度 |

未來模型上限提議≤1500 image-equivalents、GPU wall≤20min、0VLM/0tokens/0paidAPI/0neural training；warmup、失敗及任何重複都計入，不默默追加。端到端需分cold load與steady-state，分記render、transfer、encode、memory construction、NN、candidate selection、CPU RSS/cache及GPU peak allocated/reserved，用同步計時。現在GPU時間、訓練時間與quality全是 `NOT MEASURED`。

全4天如真的1Hz連續只是名義345,600點，N_full=floor((T-224)/56)+1≈6168；實際T與gaps未知。不能在920 encode預算中暗跑全部grid。2→1圖、51→2tag選擇、cache重用、transductive→prefix reference是四個獨立變因；296→148只比較同pair／同新protocol，不和官方全51通道雙pass相除當GPU加速。

## 5. 交付與停止位置

現已完成metadata/license/split-and-label審查與一份可否證設計。首選SWaT的來源與實體標籤對齊仍阻擋，因此唯一gate維持 **`P1B_DATASET_SOURCE_OR_LABEL_BLOCKED`**。必要下一輸入是可核查的官方使用資格與版本庫存，以及另行核准的data-only預算；不是直接跑CLIP。若owner不選擇取得SWaT，可依上述metadata理由另案選HAI，不能把它描述為F1救題。

不改任何舊P1/SMD evidence；PR #14保持Draft，PR #11歷史G0與Issue #9不變。沒有一般關係異常研究的新穎性通過、沒有模型效能結論，也沒有因資料可下載就推定已授權再散布。
