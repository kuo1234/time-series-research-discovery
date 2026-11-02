# P0.7 設計決策：局部突出度限制的單一分數融合

2026-10-25。**P07_DESIGN_CONDITIONAL_ACCEPT / EXECUTION_DRAFT_V2_AWAITING_REVIEW**。依 [PR27 review5641570645](https://github.com/kuo1234/time-series-research-discovery/pull/27#pullrequestreview-5641570645)，本次只提出設計、補文檔與來源核對；沒有新訓練、推論、分數、模型輸出、test-label再分析或P0.7實驗。P0.6保留`TRANSFER_FAIL/REFRAME`，Stage B保持停止，PR27 Draft、Issue26 open。

## 決策摘要

單一優先機制：**以局部突出度限制凍結conditional expert對local分數的混合權重**。先不加網路、不補訓練。比較相同兩份輸入、相同正常資訊與總警報預算的max、mean與hard gate；若簡單替代等效，即停止新增平滑gate。這是可否證假說，並非已觀察到有效或新穎性已證實。

原`full_head`含local＋global＋conditional七維特徵，稱為**凍結conditional expert F**，不冒稱interval-only head。再融合raw local可能重複使用局部資訊；沒有獨立point/interval互補性的既定證明。真正interval-only head與家族平衡重訓均屬另一份未授權協定。

## 1. 三個競爭假說與已知訓練資訊

| 家族 | P0.5訓練序列數 | 每序列正點 | 正標記點總數 |
|---|---:|---:|---:|
| point | 3 | 1 | **3** |
| level | 3 | 48 | 144 |
| inversion | 3 | 48 | 144 |
| frequency | 3 | 64 | 192 |
| repeated | 2 | 72 | 144 |
| omission | 2 | 32 | 64 |
| 合計 | 16 | — | **691** |

來源：`pointwise_fusion.py`的16個train seeds逐家族循環，`simulate.py`的固定標記長度；不是重新生成資料得到的實驗。模型訓練另有64條正常control，合計71,680點。Point占正點 **3/691≈0.434%**；balanced sample weights只平衡二元正負類別，不平衡異常家族。稀少監督是競爭解釋，不能直接當成已識別的失敗原因。

| 假說 | 預期可見訊號 | 可反駁它的情況／限制 |
|---|---|---|
| H1 家族／尖峰監督不足 | 在raw local仍能排序的episode，local-only HGB與full都失去尖峰排序 | 若local-only保留、僅full失去，純粹共同監督不足不能單獨解釋；確證仍需等資訊family-balanced訓練，不在本輪做 |
| H2 尖峰／背景難度改變 | P0.6按3–8×noise sigma注入且背景變動，raw local本身也退步；難episode連raw local都難命中 | 舊P0.5固定+5與P0.6不是同難度；按已曝露episode分層只能描述，不能隔離位置、強度、背景與calibration改動的因果效果 |
| H3 條件特徵／融合壓低局部排序 | 同episode中local-only或raw local排名較好，full排名／命中較差，且與局部突出度有對應 | 若raw local亦無訊號或兩個head同樣失敗，不能指認寬尺度壓制；full較複雜也可能有域外泛化問題，非單一因果證明 |

P0.6 full point AP .03161、raw local .19962、top1% hit 0與calibrated event recall .25都是既有結果，不將其改寫成「時頻融合本質破壞尖峰」。

## 2. 零訓練診斷計畫（未執行）

只讀已封存P0.6的12份`test_*_scores.npz`／JSON與manifest，先驗證SHA。全部episode、家族與方法保留，不挑有利子集；輸出另命名`P07_EXPOSED_DATA_DIAGNOSTIC`，永不當confirm。

- 現有`metrics.json`已提供九方法逐episode AP、top1%與固定alarm預算命中、precision／normal FPR。比較raw local、local-only HGB與full，同時保留其餘方法，觀察上述H1–H3的相容性。
- 從封存單點score及label取點的midrank：`1 + count(score>event_score) + 0.5*(count(score==event_score)-1)`，除以有效點數；另報ties及既有stable-index top1%定義，避免把tie-breaking改善當定位收益。
- 強度/noise metadata：noise sigma／背景參數在manifest；spike注入幅度可依已封存generator與injection seed的**純metadata抽樣規則**重建，不需模型推論。先固定報告連續欄位、noise=.08/.25及3–5.5／5.5–8 sigma兩層；只描述，不按結果改分層或挑gate。
- 既有score只有各方法最終值，無法識別「哪個原始feature壓低哪個點」。需要raw七維feature時，必須另提score-only diagnostic、封存source/hash和<=120秒CPU預算；即使模型不fit仍是新計算，**本次不執行**。
- 此診斷如後續獲授權：只讀artifact、<=60秒、4threads、0 fit/forward；不得用P0.6標籤選權重、門檻、window或新confirm split。無法取得原NPZ時記NOT_OBSERVABLE，不重訓／重跑替代。

## 3. 優先機制、單一輸出與共享總警報預算

### 3.1 固定的候選公式（提案，未編碼／執行）

L_raw為原29點median residual；F_raw為原七維full HGB的score。模型／feature extractor完全凍結。Reference2048、獨立scale-cal1024、獨立alarm-cal1024、query1024；方法同用一組資料與bank，無額外異常標籤。

**依第三輪審查改為新版本P07_MAD_REJECT_V2（只改P07提案，不回填P0.6）。** 對每分支以scale-cal共同880點求median、r=1.4826*MAD、q05/q95（linear）。若r<=max(1e-6,1e-3*(q95-q05))、非有限／統計overflow，或後續|z|>1e6，整份confirm記SCALE_NOT_ELIGIBLE / NOT_GO；不以floor放大、不fallback、不clip、不drop分支／episode。Eligible時b=(b_raw-median)/r；所有operators共用政策與normalization。F的原ties不會憑空恢復，需記unique fraction、max tie mass、scale與max|z|。先檢查全部24組normal scale/alarm calibration，一組不合格即不生成query。完整政策及手製數值邊界測試見[P07_EXECUTION_PROTOCOL.md](P07_EXECUTION_PROTOCOL.md)與[unit spec](P07_UNIT_TEST_SPEC.md)。這是尚待審核的新版本，可能因F正常分數大量ties而根本不適用；不將此風險當成已觀察結果。

在L的17點鄰域，排除中心，以其16個鄰點取median：

```text
D(t) = max(0, L(t) - median(concat(L[t-8:t], L[t+1:t+9])))
w(t) = 1 / (1 + D(t))
S(t) = (1 - w(t))*L(t) + w(t)*F(t)
```

局部突出的點讓L取得較大權重；不突出的區域仍主要使用F。固定17來自既有尺度集，這只是未來假說的先驗選擇，未從P0.6測試分數選參；不掃window或權重。**沒有任何全域point rank不退步的數學保證**：凸組合仍可能降AP，normal spikes與段落邊界也可能誤觸發，這些必須實測否證。

邊界：原feature有效中心64..T-65；突出度再trim左右8，所有方法共同以`[72,T-72)`評分（T1024時880點）。Scale-cal、alarm-cal、test均一致；公式使用Python半開切片表示，明確取左8＋右8共16個鄰點。L鄰點可使用原896點score，不能padding或讓不同方法用不同mask。新事件生成須落margin128內。使用未來鄰域，屬offline，不能報causal delay。

### 3.2 一個alpha，而不是兩支各拿alpha

只輸出一個S；用**獨立alarm-cal上S的99th quantile（higher）**作唯一門檻，嚴格`S>threshold`。沒有`alarm_L OR alarm_F`各1%的加法。每個比較方法亦用自己的單一score、同一組normal alarm-cal與同一alpha=.01。序列相依／分布改變下只作empirical budget，不宣稱test FPR有限樣本保證。

若後續改成雙branch alarm union，必須另封存alpha_L+alpha_F<=.01與共同校準；不得沿用本設計說自己仍是同alpha。P0.7不使用abstain、也不更新normal bank。

## 4. Must-beat與必要性消融（只設計，不挑winner）

| 方法 | 同資訊比較目的 |
|---|---|
| raw local／L | 尖峰AP與定位的保留基線；robust affine縮放不改其排序 |
| F expert alone | 相同已訓練conditional expert；interval增量保留基線 |
| max(L,F) | **最重要must-beat**；完全相同兩個輸入與正常資訊，不多用新標籤 |
| mean(L,F) | 常數w=.5，測動態權重是否真有必要；相同calibration |
| prominence hard gate | `D>q95(D_scale-cal)`則選L，否則F；q95只由normal scale-cal定義、固定不掃，測平滑gate是否比更簡單判則有用 |
| 優先候選S | 唯一研究主候選；若上述簡單融合等效即停止新增複雜度 |
| local-only HGB、原local+global/full比較 | 保留既有同監督學習對照，用於整體資訊歸因，不能代替同兩輸入operator比較 |
| 原continuous max(local+global) | 工程背景對照，輸入／監督資訊不同，不單以勝它宣稱fusion貢獻 |

不另訓練gate或interval-only network。Max/mean/hard gate全部結果報出，不事後把最佳baseline改成新方法主線；candidate必須預先對**每個**簡單融合分別滿足主增量條件。

## 5. 新confirm與公平訓練資訊（待審核，沒有建立資料）

未來有執行授權時，先提交可執行generator／source hash、具體distribution／seeds與完整cost封存，再生成資料。建議固定24個新episode seeds 350000..350023，不重用P0.6的340000..340011；不能根據舊test挑選新seed或難度子集。現階段**尚未生成／開啟**這些episode，也沒有把本檔當成可直接執行的凍結協定。

新split需在相同episode內交叉尖峰強度、長度、noise／phase／period及正常機制，所有方法共用；validation與confirm seeds不重疊，confirm至少含未見參數組合。第三輪修訂已於[P07_EXECUTION_PROTOCOL.md](P07_EXECUTION_PROTOCOL.md)第4節與guarded generator草案補齊distribution、strata數量、streams、碰撞與support規格；draft source SHA見[P07_DRAFT_SOURCE_MANIFEST.json](P07_DRAFT_SOURCE_MANIFEST.json)。未取得執行授權、未完成runner／正式source freeze之前仍**不執行**；這些來源hash是草案身份，非科學執行封存。方法若需改公式，舊confirm即退為exploratory，需另外建立未曝露split。

主優先版**零新訓練**，因此所有operator共享同一F及其原3點尖峰監督，單獨檢驗融合。若另研究H1 family-balanced訓練：要獨立protocol，以相同總資料點、相同normal負例、固定正例quota／per-family weights、相同模型與CPU fit次數給所有learned方法；清楚分別報episode數與positive-weight mass。L/F/max/mean/candidate使用各該共同訓練產物，不能只給新方法更多spike。這不自動啟動已停止Stage B，且不得覆蓋原frozen-transfer。

## 6. Prospective stop/go與資源（本次不執行）

以下為審核提案，不是從已曝露test校出的新閾值。AP與事件定位同時報；v2提案採10,000次paired分層episode bootstrap，並同報95%與10個主要對比的Bonferroni-adjusted99.5% percentile CI；這是近似不確定性，不保證只有兩個episode/stratum時的精確coverage，不能重抽相關points。

- **POINT_RETAIN：** AP與top1%平均差需分別達到-.02／-.05非劣性邊界，且事先固定的paired-stratified-episode CI下界也需各自>=邊界。CI跨界記NONINFERIORITY_INCONCLUSIVE，不稱已證明保留；upper<margin才記NI_FAIL，upper==margin且lower<margin仍不確定。24個稀疏spike事件可能不足；不事後加N或以天花板宣稱普遍無損。完整10個主要對比、多重比較與CI未定義處置見execution draft第5節。
- **INTERVAL_GAIN：** 五個interval家族等權macro AP，比max／mean／hard gate各自增加>=.02，固定多重比較CI下界>0；比F單支下降<=.02，且每個interval家族比F的CI非劣性需成立，防平均掩蓋退步。
- **IN_SUPPORT_ALARM：** 提案把與reference同一正常生成法的clean／regime列為in-support；這是事前normal-policy分層，不是依已曝露FPR挑控制組，也不把其ID提供給模型。每個in-support正常control alarm<=.03，且每個異常家族的正常點FPR<=.03；fixed-alpha的point precision、event recall、one-to-one alarm-event precision、定位距離全報，不以「沒有alarm」當成功。五interval家族event recall各自>=.50，spike event recall需不低於local。
- **POINT_MECHANISM_GO**僅當上述三項全過，否則POINT_MECHANISM_STOP；無事後調參。它不是全域安全／部署驗收。
- **ALL_CONTROL_SAFETY：** 包括reference未見狀態與drift的全部原定正常controls，各自<=.03才true；P0.6這個flag仍false，不能將困難control移出scope後改稱安全。即使POINT_MECHANISM_GO，也不得在此flag=false時宣稱方法整體驗收通過。
- 若與簡單融合的效果差在.02內、必要性消融不支持突出度，停掉新增gate；不加網路救分。所有baseline不利結果也保留。
- 提案成本：讀取已封存scores的純診斷<=60 CPU秒；額外raw-feature diagnostic需獨立授權<=120秒；未來新24episode frozen-expert confirm總<=600 CPU秒、4threads、自動timeout、單次執行。超時=TECH_INCOMPLETE，不能當方法FAIL。**本次成本只有文件／來源查核，不執行以上任何科學計算。**

## 7. Normal support另案處理

正常策略必須由可觀測的工況設定／允許範圍或獨立正常記錄定義，不能用test anomaly labels、已看過FPR或generated hidden regime ID回推。沒有這種依據，無法同時無條件把所有新level／drift都當正常又抓所有level anomalies。

本point機制不默默更新bank、不abstain、不將P0.6未知control重標為異常。所有out-of-support正常壓力測試完整報告；沒有可靠support來源時記SUPPORT_POLICY_UNDEFINED，不能聲稱all-control安全。

若以後採UNSUPPORTED/ABSTAIN或bank更新，需獨立假說／協定：記每點狀態、alarm與deferred輸出，所有原事件都計入coverage／漏判分母；不回應不等於正常或零誤報。Bank更新須有外部驗證的normal admission、quarantine、版本與rollback，另測污染／記憶遺忘，不放進本輪大掃描。

## 8. 可量測貢獻與先行技術限制

可爭取的整合貢獻是：同一凍結expert、同兩分數、同normal資訊／總alpha，**不增加可訓練參數**的局部突出度融合，能否同時保留點排序／定位與區段增量。僅勝過資訊較少的local或未訓練baseline不足；必須勝max、mean、hard gate並經新split／實際baseline驗證。未證實，不能宣稱首創或現成有效方法。

既有NCAD／TFAD／Anlu仍是重疊先例。另查得[Nominality Score Conditioned Time Series Anomaly Detection by Point/Sequential Reconstruction（NeurIPS 2023）](https://arxiv.org/abs/2310.15416)：以point／sequence重建誤差構造nominality並結合分數，直接提示「point/sequence條件融合」已有先行技術。本候選是score-local prominence gating而非該重建公式；差異目前僅為機制提案，尚未完整比對其全文實作或證明新穎性。正式方法階段需補這個直接對照，不能只說多加local支線就有貢獻。

## 本次交付與狀態

新增本檔；在P06_RESULT／DESIGN_PLAN補家族正例分布、競爭解釋與scope；保留所有程式、模型與結果bytes。第一版僅修改文件。第三輪修訂新增numerical contract與guarded generator草案及20項手製數值／99500開發fixture測試；沒有模型載入、forward、舊scores分析、validation/confirm生成或科學實驗。需審核執行草案並另行授權，不把設計接受當執行許可。


### 直接重疊文獻補充（第三輪審查）

- [NPSR官方程式](https://github.com/andrewlai61616/NPSR)是NeurIPS2023 point/sequential重建與nominality-conditioned scoring的實作，已核對README機制；未下載／訓練或比較數值。
- [CGAD, IEEE TBD early access](https://ieeexplore.ieee.org/abstract/document/11660348/)，DOI10.1109/TBDATA.2026.3725866，publication2026-08-19：window contrastive＋point reconstruction、TCE壓縮／展開、global reference／quadruplet loss與Huber-NLL，是更直接的point/sequence研究問題重疊。只核對官方metadata/abstract，未取得全文／程式或重現。
- 新穎性僅限待驗證的fixed expert、zero-training local-prominence fusion、同資訊與matched total alarm budget的必要性／成本收益；不宣稱雙分支或point/sequence結合首創。
