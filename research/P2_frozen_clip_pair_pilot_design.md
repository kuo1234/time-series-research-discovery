# P2：Frozen CLIP 同通道對 joint vs independent 的固定探索性 pilot

日期2026-10-24；依 [PR #14 owner review 5631266129](https://github.com/kuo1234/time-series-research-discovery/pull/14#pullrequestreview-5631266129) 與 [Issue #13 決策](https://github.com/kuo1234/time-series-research-discovery/issues/13#issuecomment-6369558628)。本輪只建立CPU case-index與封存設計，0network／model download／CLIP／GPU／training／VLM／paid API。單一問題：**同樣兩個通道的一張frozen CLIP雙列圖，能否以較低端到端成本保留有用的異常case排名？**

## 舊結果與新研究的界線

P1c `P1C_DATA_PREFLIGHT_BLOCKED`、P1d `P1D_LABEL_VALID_COVERAGE_INCONCLUSIVE` 原樣保存，不改96窗／seal／audit marker。舊96窗只有4個positive case，一次不同判斷就改變positive-case recall 25個百分點；無法作穩定部署F1。

舊IoU≥.1同時把事件長度混進可偵測性：W224對ID21的35,900點長事件，最大IoU=224/35900≈.00624，數學上無法通過。這不是模型失敗；本新協定改用 `intersection/min(224,完整event長度)≥.5`，每個case另報原IoU≥.1敏感度，**不截短原event**。對長事件取中央case只檢查已發生的異常狀態，不等於偵測onset、延遲或因果根因。

本cohort刻意按GT分層，正常／異常各半。可稱exploratory case-control feasibility；不可稱無偏全horizon performance、真實prevalence precision/F1、純關係異常能力或跨工廠泛化。GT只選case與評估，不決定encoder／scorer超參數、pair或renderer。

## 固定來源、表示與cases

新namespace `experiments/swat_p2/`，規則 [design_config.json](../experiments/swat_p2/design_config.json)，generator [swat_p2_cases.py](../tools/swat_p2_cases.py) / [swat_p2_freeze.py](../tools/swat_p2_freeze.py)。只重驗與使用既有Kaggle `yeeeaten/swat-a1@1` 兩檔、P1c memmap及P1d main/conservative event IDs。兩政策span必須相同；排除censored ID18及任何碰到它的window，不能因main容許而重新放入。

沿用FIT101/LIT101、Normal_v1 80/20、R32/Q20、fit-only q01/q99+tanh、224²黑線renderer、W224/S56與原gap。內部index為原raw零起算，事件half-open／時間區間採source clock，不聲稱來源時區已知。沒有為提升表示效果調quantile、顏色、panel大小或使用attack-actuator oracle通道。

每half須12個不同valid anomaly event IDs＋12個正常窗，共48，**不加boundary controls，N固定48**：

1. 用P1c完整連續grid、原兩個chronological half邊界。事件pool需在兩政策都valid，且有符合局部overlap、全support落該half、不跨gap、不碰其他attack/uncertain event的窗口。無法取得12事件即 `P2_DESIGN_NOT_FEASIBLE`，不換pair／threshold／期間。
2. 候選事件按原event start排序，均勻取12個IDs：`floor(j*(M-1)/11)`，j0..11；不是挑最顯著或最容易畫的曲線。每事件選最接近**完整event midpoint**的合格窗，tie較早start；所選正窗不得重疊，collision即不可行，不替換成有利事件。
3. 依正case時間順序，greedy選同half正常窗，對**任何**attack（含ID18）零交集、與既選primary窗不重疊。最小化circadian midpoint差（86400秒循環），再最小絕對日期時間差，最後較早raw start。時間匹配差逐case保存；normal operating-state未經驗證，不把time-of-day稱為控制了所有工況。正常候選不足不自動放寬約束。
4. generator報全部事件pool、局部eligible與舊IoUeligible分母／duration、全grid正常／partial窗口數、每half與最終選窗，並保存每正case的original IoU、新overlap ratio與normal匹配metadata。所有index在第一次load CLIP之前封存；不將score挑選回寫generator。

## Matched arms：單一可執行提案

未來若owner另行批准，使用相同frozen `ViT-B-16/openai` backbone，對應官方source `8ab8c16414eb2c1a861dfc3e76f458180035a879` 的vision token取得路徑；不直接套官方full-series median／stitch／native intervals。checkpoint必須另行取得／驗證，**本輪沒有載入或下載**。宣告weight SHA、OpenCLIP版本、tensor transforms與硬體之後才可啟動，不默默變更為paper的LAION模型。

| 臂 | 同一窗口輸入／descriptor | score/reference |
|---|---|---|
| I-full | FIT101/LIT101各一張224² full-height；各14×14 tokens平均、normalize，得(u,v) | 32個同時normal reference tuples，共同reference最小平均cosine距離 |
| J-joint | 一張224²、各112px上下panel；各7×14 tokens平均、normalize | 與I-full相同tuple距離公式／reference原raw時間index |
| I-half | 兩張224²但各只畫原位置112px、另一半白；平均訊號panel7×14 tokens | 同tuple距離；排除vertical resolution混淆 |
| J-independent scorer | 重用J-joint features | `(min_r d(u,u_r)+min_r d(v,v_r))/2`，相對共享reference `min_r (d(u,u_r)+d(v,v_r))/2`；不重編碼 |
| numeric-only | 同pair raw值，fit-only z-score，不用tanh圖值作回歸真值 | normal-only ridge ARX預測ΔLIT101（自身差分＋FIT101 lag0..8）；ridge1e-3截距不罰，fit內前/後半選lag、較小lag破同分，之後全fit重擬合；另univariate AR消融 |

共同reference讓同時正常co-occurrence保留，但panel pooling移除明確時間座標，不自動成為relation-specific feature。LIT101在112px約86.87%相鄰不同raw變化會落同pixel；I-half與I-full必須一起報。CLIP self-attention可跨panel，沒有channel causal attribution。

Numeric規則進一步固定：以原1秒連續段內ΔLIT101自身lags1..8全部為AR共同regressors；ARX再加入一個FIT101 lag ℓ∈{0..8}，以fit內前半擬合、後半逐點MSE選ℓ，同分取較小ℓ，最後全部fit重擬合。截距不罰，其餘ridge=1e-3；z-score均值／std只來自fit。每個224點case的前9點只供固定warm context，score為其後215點residual的RMS，不用max/quantile；cal同公式，visual reference無numeric score。預測只用該224點窗內當下與先前最多9點raw支持，不另借窗外history、不跨gap／split、不補零或換窗；rank指標的case identity仍為完整224點，numeric較少的215個prediction points明列為模型需求。lag0使用當下FIT101是offline contemporaneous relation，不宣稱預報未來。另報ARX相對AR的每case得失；本輪不執行任何fit。

所有圖臂使用完全相同raw values、train/cal/history、tanh、時間support、R/Q與descriptor維度處理。tensor preprocessing固定：RGB→float32[0,1]（與已審官方release路徑一致，並揭露未採OpenCLIP回傳normalization），不在pilot後選有利transforms；eval/inference-only、無梯度更新。零向量／非finite descriptor即停止，不填0。reference features同臂只算一次，校準只用20 normal cal windows；若threshold分析，固定cal99%線性quantile。不同臂score尺度分開校準，rank主指標不以test調threshold。

## 評估、成本與一次性STOP

主比較是同case的anomaly-vs-normal排名，報balanced-case AUROC／average precision、逐event正case score與matched-normal delta、每case得失、normal-case score分布。原IoU敏感度、long/short event duration、兩half分開及conservative標籤排除一致性一併報。case-control AP的positive prevalence是50%，不是完整SWaT attack prevalence；不報balanced precision/F1為部署估計。Normal-case超cal threshold只是case誤警，不是全天誤警率。

固定2個encoder-only warmup image-equivalents／每visual arm（I-full/J/I-half各2，總6），不生成新資料case、不參與metrics。N48+R32+Q20=100：I-full200、joint100、I-half200、J scorer reuse0，**unique正式500＋warmup6＝506 encodes**。numeric AR/ARX0 CLIP但fit/scoring CPU成本必列；沒有交替少通道臂或未列出的控制。提議hard cap800 image-equivalents包含warmup、任何失敗與重複，GPU wall≤20min，0VLM／0tokens／0paidAPI／0neural training。只跑一次固定pilot，不因negative重調重跑；cap不是本輪模型授權。

計數image-equivalents與batched Python forward invocations分開，batch固定可用時20，硬體放不下即停止而非未記錄降batch。圖render／tensor transfer／encoder／feature cache／reference construction／NN／numeric fitting／candidate ranking與端到端均計時；CUDA同步，cold load與steady-state分開。報CPU RSS、cache bytes、peak GPU allocated/reserved與總wall；共同cache減少重編碼不能誇成joint layout新穎性。正式cohort encode的一次總成本無額外timing reruns；用case/block分段時間呈現抖動，不推穩定性CI。

**三個預先STOP（feasibility投資門檻，非統計顯著性）**：

- J-joint相對I-full balanced AUROC或AP下降>0.05，或24個正cases中至少3個僅I-full正case score高於matched normal而joint不再高於：same-pair quality collapse，停止擴樣。
- J-joint沒有同時比ARX與I-full在至少2個正case上修復排序錯誤且不新增至少同量loss，或ARX AUROC/AP均≥joint且總成本更低：沒有可歸因的numeric增量，停止視覺主線。只快於I-full但被numeric全面支配不當論文貢獻。
- 含render/cache/NN的joint端到端時間未比I-full低至少20%，或GPU peak更高、資源cap／integrity違反：停止成本主張；不以半數圖推論半數wall。

若小型pilot正面，只稱feasibility訊號，不是方法新穎性／投稿證據。後續confirmation應另封存完整SWaT horizon及獨立dataset／episodes，對prevalence、long-event onset、未見工況和外部泛化另驗。既有SWaT已看label可用exploratory development，但不得再包裝為未見確認集。

## Case-index生成與唯一決定

待固定generator執行後填入設計是否可行；此輪沒有model scores。
