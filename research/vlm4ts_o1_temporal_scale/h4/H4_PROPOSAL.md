# O1-H4：固定預算的重疊視角與定位機制設計

2026-10-25；回應 [#20 Reviewer 6398013547](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6398013547)。歷史基線為 `9351c07`。**本件只有 docs／code inspection；沒有新 GPU、CPU quality scoring、合成資料、模型 forward、原始資料讀取或遠端執行。** H3 的具體1% empirical-null STOP 已獲驗收；它不否決無標籤區間定位。

**設計判定：`H4_MECHANISM_DESIGN_RESEARCHABLE / H4_LOW_NOVELTY`。** 可以提出同預算且可識別的聚合對照，但尚無新方法成績、NAB安全性或新穎性證據。先用成熟算子隔離真正問題具有價值；成熟模組的組合不自動STOP，也不自動構成方法增量。本文是供審查的技術設計，**不是已授權／可直接執行的 frozen CPU protocol**。

## 1. 因果問題與四層分工

問題：固定同一 frozen ViT4TS、M12、已觀測窗口、投影、共同支撐和告警門檻，僅改多視角合併，是否保住短峰定位？若增加重疊造成長事件誤報／縮短覆蓋，是否由聚合本身造成？目前只有五條A3 cache，後半個NAB問題須 `NOT_ASSESSED`。

| 層 | 本設計的控制 | 不能歸因於聚合的變更 |
|---|---|---|
| fine availability | 完全相同的10份per-window score | 加窗、換offset、換候選、換memory |
| overlap／stitch | 唯一主要干預：固定視角的合併算子 | 時間投影／render／patch aggregation不能隨臂改 |
| fine/coarse fusion | 固定共同mask與同一affine mapping，取代式融合 | 每臂各自moment-match會另外改變校準 |
| EWMA／alerts | raw與EWMA分開；同phase各臂使用同一數值threshold | 相同alpha但每臂重估mean/std不等於相同threshold |

不是S1 CON質量重分配、不是FC非均勻renderer，也不是S2跨尺度candidate-level median gate。H4只研究同一fine尺度在不同窗口位置的觀測。原有S1／S2／FC陰性結果不撤回。

## 2. 固定47 encodes內的配置與機會成本

典型A3：cached coarse25＋memory12＋fine10＝47，對cached coarse25為1.88×。把原K10各補±1鄰窗最壞25＋12＋30＝67，即2.68×，不得當≤2×方法；全237 cache的零新forward只代表診斷可重用，並非部署免費。

提出唯一主要配置 **P5：5個anchors，各2個相鄰views**。anchors來自既有coarse top-K10（先用 `fc.candidates()`），再依coarse window-max降序取前5，分數tie以較小window index優先。這是明列的候選再分配，不能稱selector完全未變。對anchor k，第二view固定k+1；若k為最後一窗則固定k−1，不依分數／標籤換方向。去重後實際views≤10，仍按10張預留預算；不補新位置來「花滿」預算。

每對28點窗位移7點：名目union35、intersection21，相較兩個不重疊窗的56點少21點。5對最多覆蓋175點，對T=1680為10.42%；原10個不重疊窗為280點、16.67%。不同pairs仍可能互相重疊，所以175是上界，必須報實際union，不能假定5對獨立或每點恰有2個views。位置數從10減至5，可能漏掉原排名6–10的真異常。取得額外視角不是新增原始訊號取樣資訊，而是變換其render/context/patch位置。

一般長度依 `nA=floor((T-240)/60)+1`、`nB=floor((T-28)/7)+1`，逐例檢查 `nA+12+|V| <= 2*nA`。不存在窗口／pool不足則STOP，不更改K／m／offset。不能把A3的1.88×直接套到NAB。

## 3. 同資訊、同支撐的因果對照

### A：聚合干預，所有臂共享P5的同一V

先計算一次V的所有fine maps，每臂只讀同一份maps。每個global pixel p的可用view集合為J(p)，距該view左右邊界的距離為 `b_j(p)=1+min(u_j,239-u_j)`，`u_j=p-60*j` 且0≤u≤239。

| 臂 | global pixel合併公式 | 角色 |
|---|---|---|
| OWNER | 取b最大的view；tie小index | 每點只採一個較居中的觀測，仍取得同樣10個views |
| MEAN | `sum(v_j)/|J|` | 上游overlap averaging對照 |
| MAX／MIN | `max(v_j)`／`min(v_j)` | peak保留／一致性抑制的強簡單對照 |
| CENTER | `sum(b_j*v_j)/sum(b_j)` | 候選boundary-aware但已知的加權工程 |
| RANDOM_OWNER | 對每個連通重疊區以seed20261025固定view優先序，逐pixel取第一個可用view | 同支撐隨機owner對照，不新增windows |

主對比 **MEAN−OWNER**，回答是否平均本身改變定位；CENTER−MEAN檢查boundary加權的額外作用。MAX／MIN與RANDOM_OWNER解釋方向，不事後挑最優當主方法。只一個view處所有算子相同；沒有views處fine為NOT_OBSERVED。

這些算子明確可實作，但目前均為 `H4_LOW_NOVELTY`。例如兩view的 `mean−0.5*abs(v1−v2)` 正好等於min，不能把它命名為新consistency機制。以同一批scores再加權不會創造證據來源。若將來提出「多視角一致性＋boundary reliability」新候選，必須給出不等價於上述算子的數學作用、可消融預測與反例，另交設計；本次不發明新名稱接力跑測。

### B：窗口配置比較，與A分開解讀

比較P5與原10個不重疊coarse windows **S10**，以及10個不重疊的 **UNIFORM10／RANDOM10**。uniform由合法index網格等距取10個，random用seed20261025在合法index隨機優先序greedy取10個且間距≥4；無法取滿則TECH_BLOCKED，不重抽seed。所有配置皆用同一MEAN／同一fusion及alert規則。

這是budget allocation比較，覆蓋和selector會變，**不是純aggregation因果效果**。須同報：union時域占比、view multiplicity分布、原S10失去／新獲得的區域、異常點coverage與事件interval coverage（只在未來評估階段讀標籤），以及每個少看位置的機會成本。不能只挑P5有覆蓋的事件報結果。

同coverage的主控制已由A提供：相同V、相同mask，不需用標籤把random/uniform調成相同event coverage。B另報兩配置共同mask上的細分數差與全長系統差；共同mask分析不能替代全長漏檢成本。

## 4. 參照、tokens與時間座標：避免假隔離

來源：[g2_p0_harness.py](../g2/g2_p0_harness.py) `score_windows`／`window_vectors`／`local_stitch_align`；[g2_fc_harness.py](../g2/g2_fc_harness.py) `candidates`／`memory_positions`／`hybrid`。後者`hybrid`以切片賦值，原本假設候選不重疊，**不能直接用來處理P5**：它會使後寫窗口蓋掉先寫窗口，而非正確聚合。

既有五份P0 cache TS2／4／5／13／23，large `[237,169,896]`、mid `[237,196,896]`、patch `[237,225,1,896]` float32及lm／mm masks可供重算maps，不需encoder。仍須使用原multi-scale patch matching／harmonic aggregation／top25% row aggregation，不能以final全長G1 score切片代替per-window maps。五份cache hash見[H3 inventory](../h3/inventory.json)；本次沒有重新載入或scoring。

**A的M12**：對P5所有V排除±3窗口（w28／stride7的pixel-independent時域重疊），從剩餘pool以seed20261024抽12個，一次固定供所有A臂。舊FC memory只排除舊K10，可能重疊新view，不能原樣拿來。正常性不保證，本題不作1%null校準或交換性主張。

**B的reference parity**：先排除P5、S10、UNIFORM10、RANDOM10所有views的重疊聯集，若仍可抽12個，固定同一M12供B全部配置；否則B為 `REFERENCE_PARITY_BLOCKED`，不能改成各抽各的再歸因allocation。A可獨立審查，不拿不同M的A/B數字作配對差。診斷一次取得多配置token不代表每個部署配置要encode所有對照；成本需分開列。

投影統一使用P0 global pixel lattice：view j起點60j，全域L=`60*(nB−1)+240`，covered=`28+7*(nB−1)`；各算子先在global pixel lattice合併，再經同一 `x(t)=t*(L−1)/(covered−1)` 的線性插值。不能一臂用FC `cols_plain()`、另一臂用P0比例。若插值兩個端點任一無觀測，fine時間點標缺失；共同mask U由此規則與V預先決定，所有A臂完全相同，超出covered的tail保留coarse。事件邊界不參與mask。

MEAN須與 `local_stitch_align()` 在相同V／共同finite區域驗到maxabs≤1e−6；這是未來必要的無標籤implementation parity，不是本次已PASS。任一nonfinite map、shape／mask／token配置不符立即TECH_BLOCKED，保存證據不retry。

## 5. fusion與真正固定的threshold

所有A臂在同一U上，用OWNER算一次共同affine參數：`a=std(s_c[U])/std(f_OWNER[U])`、`b=mean(s_c[U])−a*mean(f_OWNER[U])`；每臂 `h_A[U]=a*f_A[U]+b`，U外保留coarse。若std=0則TECH_BLOCKED，不換方法。這是固定取代式fusion、沒有CON mass redistribution或scale-selector；**每臂各自moment-match會破壞控制，禁止**。

B各allocation的主要系統指標固定identity fusion（a=1、b=0）：在各自觀測mask用fine原始分數取代coarse，其餘coarse不變；所有B臂都使用同一個不需額外資訊的規則。兩尺度可能未校準，這是明列的固定基線限制，不用標籤補救。B只能解釋這個固定fusion下的allocation效果，不能跟採OWNER-affine的A跨組直接相減。若另用S10的fine分布建立共享affine，P5部署須額外取得S10分數，故僅可列 `CALIBRATION_COUNTERFACTUAL`，不得當47-encode方法品質。

raw路徑與EWMA路徑分開處理；EWMA固定上游span=`max(1,floor(.01*T))`、`adjust=True`。主alpha=.01，secondary僅描述.1／.001。每個phase的**數值threshold**由該序列coarse相同phase分數固定為 `tau=mean(coarse_phase)+Phi^-1(1−alpha)*std(coarse_phase)`，所有A臂共用tau，嚴格`>`、padding0。上游每臂各自估tau如需報，只能另列compatibility結果，不參與主因果gate。固定tau不等於FP保證。

## 6. 最強先例與新穎性否證

- [ViT4TS／VLM4TS AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/39319)：方法段已使用stride為window四分之一的重疊窗口與分數平均。查閱範圍為方法相關段落，非通讀全文。官方 [HEAD stitching source](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L180-L254) 僅作先例比對，實驗仍綁paper-era `0be0fc5`，不能混用HEAD設定。
- [WinCLIP，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf)：讀取方法段，局部窗口與跨尺度harmonic aggregation是先例；影像patch聚合和本題跨時間窗聚合不同，但一般融合不是新原理。
- [ActionFormer，ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136640485.pdf)：讀取摘要及方法段；監督式temporal pyramid與起訖回歸，不能當本題無訓練邊界能力的證明。
- [BMVC 2020 boundary uncertainty](https://bmva-archive.org.uk/bmvc/2020/conference/papers/paper_0391.html)：僅官方摘要層級核對，可靠proposal選擇／variance voting已有先例；不主張其全文已和本題等價。

MEAN／MAX／CENTER或soft-NMS的改善只能先稱工程／機制結果。若成熟模組的組合能帶來可預測、可消融的boundary-conditioned增量，可以繼續研究；但目前沒有與simple weighting/min/max區別的新算子或證據，不能替H4升級新穎性。soft-NMS是interval輸出後處理，不與主聚合臂同時改；未來主張interval head時才另freeze同一proposals的hard／soft-NMS對照。

## 7. gates與未來執行順序（本次不執行）

1. **設計首關**：A固定V、M12、U、projection、affine與tau；成本逐序列≤2×且不偷用全237資料作部署選擇。滿足可審查設計，只是靜態可實作，pool／parity尚未實測。若只有額外20views才能提供有用訊息，budgeted版本STOP；可另標counterfactual診斷，不能當方法成績。
2. **封存首關**：Reviewer同意後，才能提出一次CPU-only protocol／script，先push**獨立的協定commit**，核對遠端SHA與來源／cache hash，再執行。結果另commit，不將本設計文件或H3同一push冒稱獨立pre-run封存。owner／reviewer尚未授權該quality run。
3. **技術首關**：只用五份既存cache、CPU、零encoder forward。固定各臂score source和投影；驗MEAN parity、M與所有V無重疊、mask／數值tau一致、unique encodes／runtime／memory帳。失敗保存證據STOP，不換seed／offset／K／m。
4. **一次配對mechanism gate**：主比較MEAN−OWNER，同報fine raw（共同U）、全長fusion後raw AUPRC、EWMA後AUPRC、固定tau的TP/FP/FN/F1、全序列告警占比、point coverage、event interval coverage、逐series與去TS5結果。U無正例則該局部AP=NOT_EVALUABLE，不能填0。建議描述性門檻為全長raw AP平均差絕對值≥.02、≥4/5序列同方向、去TS5平均差方向不變；正向記 `H4_AVERAGING_HELPS`，負向記 `H4_AVERAGING_HARMS`，兩者都可能回答機制問題。其餘記 `H4_NO_ACTIONABLE_AGGREGATION_EFFECT_IN_THIS_PILOT`，不是所有overlap方法的否證，也不以n5稱統計確認。方法收益另須post AP與event F1各不低於OWNER−.02，FP≤max(1.2×OWNER FP, OWNER FP+2)，事件coverage≥OWNER−.05；平均有害不會因未過收益gate而被抹掉。門檻只為事前建議，不能看數字調整。
5. **工程增量gate**：CENTER只有在相對MEAN及MAX／MIN／RANDOM_OWNER均有≥.02 raw AP增量且守住上述alerts gate時才值得續設計；即使通過也仍需檢驗boundary作用（邊界距離分層、同覆蓋數比較），不能靠五條資料宣稱新方法。若僅MEAN好，維持 `H4_LOW_NOVELTY`。本次不實作額外consistency候選。
6. **guardrail／holdout**：本輪只有A3五條探索cache，TS5須單列。Art與AdEx的M1/M2、FP、interval coverage、真實sparse deployment品質均 `NOT_ASSESSED`，絕不當guardrail PASS。未來需兩者各自AP≥coarse−.02、coverage≥coarse−.05、FP≤max(1.2×coarse FP,coarse FP+2)，並另案授權資料與forward；CF只能診斷。A4／未讀NAB／先前confirm80都不拿來調參或本次評估，真正holdout需先封存獨立名單和統計契約。

事件計數沿用Orion unweighted公開入口／inclusive endpoints，保留TP、FP、FN及coverage以免全段告警退化被F1掩蓋；不宣稱嚴格one-to-one interval detection。若將來研究start/end boxes，須另定matching／IoU與NMS，不能偷偷替換評估器。五條n太小，不把此gate稱顯著性confirm。未來腳本runtime cap、hash、輸出契約與baseline實作仍須審查封存；本件不具直接run資格。

## 8. 失敗案例與判讀限制

| 情境 | 可被否定的預測／限制 |
|---|---|
| 真單點峰只出現在一個view | MEAN／MIN可能稀釋真峰；consistency不等於真實性 |
| 正常週期波動在兩view都高 | 一致性仍會產生FP，沒有normal-null保證 |
| 長事件內部穩定但邊界弱 | mean／CENTER可能縮短事件覆蓋；A3無法驗NAB安全性 |
| 峰位於兩個views的共同邊界／裁切處 | boundary權重可能偏信較差視角；多尺度patch有不同有效receptive fields |
| P5漏掉S10的低排名真候選 | 系統效果下降是allocation機會成本，不代表平均有害 |
| memory與新增view重疊、pixel/time投影不同 | 任何差異失去聚合歸因資格，先TECH_BLOCKED |

**交付結論**：保留O1、提交H4可審查的同預算機制設計。A固定同資訊與fusion診斷聚合，B以identity fusion診斷配置；有額外S10校準的分析單列counterfactual。目前低新穎性、零quality evidence。待審查定位後才考慮獨立frozen CPU protocol，現在不實作或執行。
