# O1-H5：先覆蓋，再以有成本的視角驗證決定告警

2026-10-26 修訂；依 [H5 正式複審 R1–R4](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6399809651)，原設計依 [H4 最終複審／H5 任務](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6399393396)。**決策：淘汰純 coarse 預算排序；推薦「8+2 條件式重新觀測＋分通道告警」作唯一待審方法。`H5_DESIGN_RESEARCHABLE_CONDITIONAL / NOVELTY_UNRESOLVED / PILOT_NOT_AUTHORIZED`。** 本文是可實作、可淘汰的設計，不是效能或新穎性驗收；公式中的數值是一次待 freeze 的提案，不是可掃的網格。本次只讀既存結果／公開來源、修正設計並準備無標籤代數 contracts/fixtures 與 [CPU 協定](H5_CPU_PROTOCOL.md)；未登入 kuo、未開私有資料、未 scoring／forward／pilot。只有契約 helpers，不含可執行的私有cache runner；不得把這次seal稱為live harness整合完成。

## 1. 由哪些證據出發；哪些不能再使用

| 已保存事實 | 對 H5 的限制 |
|---|---|
| [H4 attempt2](../h4/H4_CPU_ATTEMPT2_RESULT.md)：MEAN−OWNER fine-U AP +.055355、4/5 正、去 TS5 +.066416；U 只有 18 個陽性點 | 是反覆探索 n5 的局部聚合訊號；不能當確認或用 MAX／RANDOM_OWNER 事後挑 winner |
| H4 方法 screen FAIL；TS4 full raw AP .189797/.226219，post AP .061909/.211154（MEAN/OWNER） | 問題含局部負向、OWNER-affine 與時間後處理；不是只需「取消 EWMA」。保留 TS4，不按其標籤選 selector/span |
| H4 P5/S10 觀測 18/48 vs 28/48 point events；P5 完全失去 10、增加 0；B S10 FP15 vs P5 FP6 | 固定 5 pairs 不是預算最優；S10 也非全指標支配；A/B 不同 memory/fusion 禁止作 paired 增益 |
| [S1@513af29](https://github.com/kuo1234/time-series-research-discovery/blob/513af29/research/vlm4ts_o1_temporal_scale/s1_score_to_alert/S1_RESULT.md)：CON+E16、REP+SCAN、CON+SCAN 全 FAIL；A3 CF 的 CON raw AP .123 vs REP .208，NAB SCAN FP25 vs coarse7 | 不復活證據重分配、scan、改 span 當新方法。S1 只否定已測固定算子，不證明 conditional selection 不可能；20 A3＋11 NAB 是 full-memory CF，不是稀疏部署證據 |
| [S2 修正@fc435fa](https://github.com/kuo1234/time-series-research-discovery/blob/fc435fa/research/vlm4ts_o1_temporal_scale/s2_candidate_discriminability/S2_REVIEW_AMENDMENT.md)：五個固定 median rule 全 FAIL；ccon AUC .683，但 policy−random A3 +.002、NAB −.072；NAB exact oracle +.080 全來自 AdEx | 相關性不是決策價值；fine 特徵只能用於已付費之後。oracle、Shapley、事件損失不作部署特徵；不可說 NAB 無空間／選擇性方法不可能 |
| [H3](../h3/O1_H3_DESIGN_NOTE.md) 的 m12、≤2×、1% empirical-null STOP；P1 coarse-width gate 未觸發 | 不把少量 reference/patch/rank 改名為有效 1% p 值、不重啟 width gate、不宣稱 nominal memory 正常 |

已讀 H4 proposal、protocol、implementation/preparation、兩次 result、repair 與兩次 claim 歷史；以 `results_cpu_pilot_attempt2/{h4_aggregate,no_label_preflight,run_manifest}.json` 為數值來源。第一次 `06b158f` 是 labels_read=0 的技術失敗，`f1d3b59` 保存；修復 `eabdcc4`、另授權／封存 `9212fc9`、完成 `64aeedb`。本設計不改任何歷史結果、seal 或 claim。

**TS4 的非循環解釋假說。** 平滑可能改變「短而高」與「較低而持續」證據的排序；也可能是 view/context 或 OWNER-derived affine 的影響。固定代數反例：span16 的 EWM adjust=True 在 t=160 對單位脈衝的即時權重為 `(2/17)/(1−(15/17)^161)=.117647059`，低於穩定常數 .2；沒有標籤、沒有模型。它證明排序可逆，不證明 TS4 的原因。新方法必須同時報 raw/post、局部／全長、每條 FP/coverage；若只是把尖峰保住而誤報增加，仍 FAIL。TS4 是故障探針，不是可據以調整的新開發集。

## 2. 兩個不同解法與淘汰決定

| 候選 | 可實作機制 | 自我批判與決定 |
|---|---|---|
| A：純 coarse coverage-first 選窗 | 用 coarse 正部權重 `w_t`，從全部合法 w28 視角 greedy 最大化 `Σ_t w_t 1[t∈U(Q)]`，固定 10 views；距離／tie 規則事先固定；之後沿用 S10 的告警器 | 與 weighted maximum coverage/coreset 很近；它沒有觀測 fine 證據的錯誤模型，也沒有改變 score→alert 失真。S2 已否定以 coarse 關聯直接代替政策收益。**淘汰作推薦，只留 simple baseline**；不因 H4 的 10 個漏事件把權重學回去 |
| B：8+2 條件式重新觀測＋分通道告警 | 先看 8 個分散 coarse proposals；從已付費 fine 的尺度分歧及視角邊界暴露，決定剩餘 2 views 用於新 proposal 或同一時間位置的改變上下文觀測；只有通過穩定性檢查的 fine 尖峰形成額外 alerts，coarse 持續告警原樣保留 | **推薦，但只是待反駁假說**。不同於 A，決策資訊與時點、驗證動作及 fine admission 都不同。風險：三尺度同源，分歧可能無辨識力；真異常也可能跨視角不穩，固定8的覆蓋仍可能不夠；必須對同成本隨機重查、相同 view replay 與 OR 贏出，否則淘汰 |

不採用 learned YOLO/ActionFormer head：沒有可合法使用的 boundary training set；coarse 偽標籤也會繼承已知偏差，不能拿 n5 的 test events 學 head。B 的 proposal 是閾值區段，沒有學得 temporal box，也不聲稱端點正確。增量假說只有一個：**有成本的上下文介入能辨識何種 fine evidence 不應進入 alerts，而且這個收益足以支付放棄第9/10候選的機會成本。**

## 3. 推薦 B 的完整推論規則

### 3.1 輸入、成本與選擇時點

離線整條序列模式，非 streaming/causal-time 保證。可用：raw series 的既有 renderer、coarse score `c_t`、時間/像素幾何、同一凍結 ViT4TS 的 large/mid/patch tokens、固定 M12。事件真值、S2 oracle、H4 錯誤事件位置都不可用。w28/stride7、240px/patch16、原 P0 matching/row-top25%/全域投影不變；修改是保留三個 branch map 供可靠度診斷，而非改 backbone。

1. **fine forward 前**：沿 FC 穩定排序與 spacing≥4 產生 K10（coarse window max，tie 小 index）；按同分數重排為 `k1…k10`，不使用 coarse width gate。定義 `w_t=(c_t−median(c))_+ / Σ_s(c_s−median(c))_+`；分母零則 `w_t=1/T`。這是 proposal mass，不是異常機率。
2. 算出 S10/P5/uniform10/random10/A-greedy 及所有 `ki±1` 的**幾何**集合。所有方法共用 M12：從離此聯集超過3個 fine-window index 的 pool，以 seed20261024 不放回取12，索引排序；pool<12 → whole-pilot TECH_BLOCKED，不改 seed/pool，不用另一 memory 救方法。不能直接把 H4 memory 稱為新池的合格 memory。對已保存H4五條view索引做純幾何檢查（未讀score/labels）：加入全部S10±1後，未排A-greedy前的pool在TS2/4/5/13/23為97/91/89/90/86。A-greedy最多另排10×7=70個index，故仍至少27/21/19/20/16≥12；這只證明既存n5幾何有足夠索引，不證明reference正常／未來NAB可行。實際共同池仍須labels前核對。
3. 檢查 `nA+12+10≤2nA`，即 nA≥22。A3 nA25 時是47/25=1.88×。nA<22 的未來序列只回傳 coarse-only／`FINE_BUDGET_INELIGIBLE`，必須列入資料集結果，不能換一條或事後增加預算；在任何 fine/reference encoding 前判定。
4. **已付費後**：先 encode `k1…k8` 共8個 query views；M12 encode12另計。每條候選保留原 P0 per-view `f_k(t)` 與三 branch 的診斷投影 `f_{k,l}(t)`，缺測為 `NOT_OBSERVED`。**R3官方路徑唯一為**同階2D map `B=(L+M+P)/3` → P0 bilinear resize → `A(map,.25)` 每欄取top-ceil(.25H) rows平均 → 官方全域投影；三個branch可各自resize/聚合供rank/d gate，但 `(f_L+f_M+f_P)/3` 絕非官方f。parity在融合前後同階2D map、bilinear後2D map及最後官方vector各核對，不能只比branch的1D平均。參考不是經標籤認證的 normal，可能污染；不更新 memory。
5. 用下述 objective 逐次選第9、10個 unique query；每一步只讀當時已付費 tokens，絕不先算全237 fine score 再決策。沒選的 fine 或未取得的鄰窗一律未知。query 與 memory 即使日後拒用仍算成本；重用同一 unique image 不虛增預算、不為零花費多開第三個 slot。

### 3.2 一個明確的 reliability→action objective

只有原始 K10 中已付費的 anchor k 可以發起重查；補看產生的 q 永不再發起重查，禁止 k→k+1→k+2。對每個已觀測 view，在其合法投影點上計三個 branch 的 average-tie rank `R_{k,l}(t)∈[0,1]`（最小 midrank/N，分母 N；常數 branch 全 .5），只表示該 view 內 salience，**不是 empirical-null p 值**。`d_k(t)=max_l R−min_l R`，像素邊界暴露 `e_k(t)=1−min(u_k(t),239−u_k(t))/119.5` 截至[0,1]。假說是高 `d·e` 比單純高 score 更可能受 render context/尺度失配影響；這不是已證實的可靠度。

- `t*_k=argmax_t f_k(t)`，tie 最早 t。原始 anchor 的候選補看 `q(k)∈{k−1,k+1}`：必須合法、未花過、包含 t*，選使 t* 最靠近新 view 中心者，tie 小 index；每個 k 至多一次。`q(k)` 只改觀測上下文，不改原序列值。
- 新覆蓋動作 j：依 K10 排序取下一個未花過 anchor，`G_new(j)=Σ_{t∈U(j)\U(Q)}w_t`。
- 重查動作 q(k)：`G_verify(k)=Σ_{t∈U(k)∩U(q(k))} w_t d_k(t)e_k(t) 1[f_k(t)>τ_raw]`；不乘未觀測 q 的分數，不用 labels 推估「會多抓事件」。它是待驗的風險解決 surrogate，不是 expected information gain 定理。
- 兩類候選取最高 G，tie 先新增覆蓋、再小 index；若全零亦先新 anchor。重查要滿足：依**已知投影幾何**，用剩餘 slot 加新 anchor 後仍可能達到 `|U_final|≥.8|U(S10)|`；最後一個 slot 必須實際達標。沒有可行動作 → TECH_BLOCKED，不換門檻。已花兩個 slot 後才發現不足不能退回重跑。

**R1：.8只稱 initial-coverage invariant / nonprotective floor。** 10個FC-spaced w28 views不重疊時是280點，初始8已是224點，兩個slot皆重查通常也通過；P0邊界/缺測需核對實際mask。它不保護第9/10候選，也不保證任何事件覆蓋。保留8+2與.8、不用H5結果調floor；低 coarse rank 的異常仍可被犧牲。S10 是必須打敗的對照，不是可偷偷縮小的分母。預設 λ=1是任意surrogate比例；G_verify/G_new同為weight mass但意義不同，沒有預期效用/最優性保證，沒有sweep、learned utility、oracle或per-series規則。若0次重查，allocation恰為S10；fine gate可能仍有作用，但**conditional acquisition未被測到**，不能歸功於d·e，按下方NO_ACTION停止。

### 3.3 從 proposal 到 alert：coarse 與 fine 保持不同證據角色

先固定 coarse 兩 phase：`μ_p,σ_p` 為 coarse raw/EWMA 的全序列 mean/std(ddof0)；EWM span=max(1,floor(.01T))、adjust=True；`τ_p=μ_p+Φ⁻¹(.99)σ_p`。σ為零或非法輸出 → TECH_BLOCKED。這是沿用的數值基準，沒有 FPR/1%保證。主 alpha=.01；.1/.001只作固定描述，不挑最佳。

- **coarse context**：`C={t:EWM(c)_t>τ_ewma}` 的連續區間原封保留，fine 不降低、切短或擴張它的端點。這僅保留 coarse 告警點/區間，不能保證 precision/F1 或真實 boundary。
- **fine proposals（R4角色隔離）**：只有已付費的原始K10 anchor（含第9/10回合new anchor）能以 `f_k(t)>τ_raw` 連續成分 J提出新alert。verification q不是anchor，q-only stable J即使很高也不得獨立admit、不建立第三種方法臂；q只可驗證它明確綁定的anchor。peak 為該成分最大 f，tie 最早；其 peak 在三 branch 皆 rank≥.9 且 e≤.5 → `STABLE_SINGLE_VIEW`。這個固定 heuristic 必須接受消融，不能因它簡單就當成 calibration。
- 其他 J 是 `UNVERIFIED`，不是 normal。若對應 k 已補看 q，則在 J 的 peak±1個原始時間點內，q亦須有一個 `f_q>τ_raw` 成分peak（距離≤1；有多個時先距離小、再q peak時間早），且該q peak三branch都rank≥.9，才標 `VERIFIED`。原anchor未通過stable gate仍可按此pair gate被驗證；q不要求e≤.5，但仍必須有合法投影/observed mask。新 fine interval 限為 J 與 q 的超閾值成分交集；交集空則拒絕，不能靠±1容許度把空隙填上。驗證 fine score 取二 view 的 pointwise min，不取 winner/max，不平均以抹掉分歧。
- `STABLE_SINGLE_VIEW` 直接採原 f；`VERIFIED` 採 min；其餘不加入告警。若多個已採納成分重疊，`f_admit(t)` 固定取各成分已定義分數的 pointwise max（成熟OR reducer）；沒有成分覆蓋為缺測，禁止取未採納view的分數。此分數場在減去C前保存供ranking，告警輸出才先把 fine 合法成分 union 成不相交集合，再減去 C 的點；不跨 NOT_OBSERVED gap 做 closing。fine 與 coarse 兩種 alert 的 provenance 分開保留；評估的唯一時域 mask 是 `C ∪ admitted_fine`，以 canonical connected components 計數以免重複 TP。coarse 原區間另行保存，canonical union 若相接可改外觀端點，不稱新 localization。
- 若要全長 ranking：`z_c=(EWM(c)−μ_ewma)/σ_ewma`；admitted fine 上 `z_f=(f_admit−μ_raw)/σ_raw`，其餘為缺測；`s=max(z_c,z_f)` 只對存在的 channel 取 max，不以0填 normal。因 admission 使用 α，主 AP 附記為 alpha=.01 admission-conditioned，另報不經 admission 的 raw fine-U AP；不能與 H4 的 primary fine-U 換名互比。

最後的 union/max 是成熟 OR，**不是新穎性主張**。可檢驗增量是「哪個查詢被買下、哪段 fine 有介入驗證支持而獲 admission」，不能把 min／two thresholds／NMS 稱新方法。若同 view＋無 gate 的 OR 或相同 geometry 的打亂可靠度也一樣好，B 沒有方法增量。

## 4. 成本與實作位置

| 項目 | 部署可用時點／額度 | 實作來源／限制 |
|---|---|---|
| coarse | nA images；先取得 | 沿用既有 w240 結果路徑；即使研究時已有 score，部署仍計入 |
| reference | m12 images，選擇在 fine 前 | H4 `memory_positions` 的共同池方式擴充幾何集合；不得默認 pool 存在或正常 |
| 第1批／後2批 query | 8＋1＋1 images；總數≤10 | 原 renderer／P0 `score_windows`；三 branch 保留需在 `ml,mm_,mp` 平均前分出，仍用相同 few_shot/harmonic aggregation |
| scoring／rank／projection／驗證 | 無新 encoder，matching/rank有額外 CPU | `window_vectors`、P0 `local_stitch_align` 來源；需逐branch finite/mask，官方融合2D map（bilinear前後）/vector parity及重查trace，不能把 CPU 免費忽略 |
| 合計 | A3 25+12+10=47，1.88×；一般(nA+22)/nA≤2須 nA≥22 | 是單一部署 config；baseline 的額外 views 與全237 cache 是研究成本，不可攤掉冒稱部署省下 |

不改歷史 harness；未來另建 H5 guarded harness。輸入清單、token hashes、projection、runtime/watchdog、map-first官方parity、action ledger、缺測與labels開啟順序都要一次獨立 seal。對 pooled labels/evaluator 必須沿 Orion public-entry，另報非one-to-one限制。

## 5. 先例與剩餘新穎性責任

| 一手來源 | 已有機制 | H5 不能聲稱／仍需證明 |
|---|---|---|
| [CGAD, IEEE TBD 2026](https://ieeexplore.ieee.org/abstract/document/11660348/), DOI10.1109/TBDATA.2026.3725866 | 官方 abstract：window contrastive＋point reconstruction、TCE跨粒度交互 | coarse/fine兼顧不是新穎性；本文只核對 publisher abstract，未把無法直讀的全文當已審 |
| [CrossAD, NeurIPS2025](https://papers.neurips.cc/paper_files/paper/2025/hash/c9658e8c20879632cb1cfca91d80ceb7-Abstract-Conference.html) | coarse-to-fine reconstruction、cross-scale associations與query library | 不能聲稱首個動態跨尺度；B是凍結 patch-memory 的付費觀測/拒絕規則，差異是否值得發表未證 |
| [ActionFormer, ECCV2022](https://arxiv.org/abs/2202.07925) | 多尺度表示、local attention、moment classification/boundary decoder | 不借用 learned boundary 能力；H5沒有head訓練或ground-truth boxes |
| [PatchCore, CVPR2022](https://arxiv.org/abs/2106.08265)；[WinCLIP, CVPR2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf) | nominal patch memory/coreset；window/patch/image層級聚合 | memory、budget coverage、多視角平均均成熟，不是first |
| [ProCon, arXiv2026](https://arxiv.org/abs/2607.04894) | soft normal projection、seed-perturbed banks與layer consensus，training-free | 「normal witness／reference consensus」本身也已接近先例；H5不換成多bank residual再稱新方法 |
| [AgentIAD, arXiv v2](https://arxiv.org/abs/2512.13671) | 視覺zoom／retrieved memory的迭代證據取得，訓練式agent | 主動取得多視角證據也非first；B僅研究固定10-view、無訓練、同時間render介入及拒絕規則的特定增量 |

核對日期2026-10-25。搜尋不是窮盡性 priority proof；`NOVELTY_UNRESOLVED`。若後續發現同等凍結表示／同預算的條件重查與相同 admission 已被完整提出，直接 `H5_NO_METHOD_NOVELTY`，不靠改名補救。

## 6. 至少四組 must-beat 控制；同資訊及消融識別

所有比較同一凍結 M12、renderer、scalar threshold、評估器，部署各≤47；不拿 full-memory CF 當同預算真實稀疏。控制 seed20261025、單一 draw，沒有多seed擇優。

| 組別 | 事前固定控制 | 必須排除的解釋 |
|---|---|---|
| G1 覆蓋分配 | S10、P5、uniform10、random10；淘汰的 A-greedy | 收益只是換覆蓋或 coarse mass；保留每條 actual union/intersection、lost/new事件與點 |
| G2 相同 views 的告警器 | replay B 實際付費 view集合：無gate raw OR、MAX+EWMA16、REP+RAW/E7/E16、S1 CON/SCAN；同兩phase coarse-only τ | 只是取消平滑、兩閾值、OR或分數映射；S1原始歷史數字不重寫，另列H5同memory重實作 |
| G3 獨立同預算重查政策 | 相同初始8 anchors；按SHA priority選兩個不同原始anchor，各買一個q，q方向採B相同的「已付費peak置中」規則。若q不合法或破壞coverage floor，該slot固定改取下一新anchor；同admission。政策不讀B的action counts/offsets，不讀未付費q的score | d·e是否真有決策價值，而非固定兩次隨機重查。這是合法sequential comparator：初始fine可用來定方向，但anchor priority在fine前固定。不是聲稱與B相同pair數／exact coverage |
| G3m matched-action-type/count null | B先封存不含labels的兩回合new/verify schedule；null只接收types，於自己的paid state以另一個pre-sealed SHA priority選合格anchor、從該anchor已付費peak定q方向，不接收B target/gain/offset。new照同一K10順位；不合法則NOT_COMPARABLE，不能換成new或沿用B target | B與G3的差可能只是重查次數／覆蓋。G3m固定動作型態/次數，只改verify target；不是獨立可部署政策或隨機化因果試驗。B若never verifies則沒有location effect可識別 |
| G4 嚴格等覆蓋／資訊控制 | 固定B實際views、mask、fine分數和query trace；置換component的peak可靠度tuple，只改stable/verify gate；另做gate全開 | 隔離admission可靠度與coverage；policy由G3、固定action-count的位置選擇由G3m檢驗。這是付費後replay，**不宣稱新部署省成本**；G3不能假稱exact coverage |
| G5 算子／區間控制 | 在G2同views上固定雙閾值hysteresis（high=τ_.01、low=τ_.1）、hard NMS IoU=.5、soft NMS線性IoU>.5、無closing；另做branch-rank gate但不conditional query | reliability是否只等於普通peak選擇／NMS；NMS按raw peak score排序tie早start，不另sweepIoU |

固定隨機規則：G3 priority以UTF-8 `20261025:<series>:G3:<anchor>` 的SHA-256 bytes排序，tie小index，從初始8中依序取尚未重查者。G3m每回合以SHA-256 `20261025:<series>:G3m:<round>:<anchor>`排序當時可匹配者，tie小index；候選只限已付費原K10、尚未被verify、q合法未付費且涵蓋其已付費peak、滿足原幾何invariant。B與null分開paid/verified state；round9完成其自己的查詢後才決定round10目標，不讀尚未查的q值；new/verify兩型皆不可補值。若單條無匹配，記NOT_COMPARABLE並停止後續labels，整體H5_IDENTIFICATION_BLOCKED；null不能回退B的target。G4先將全部已付費view的原始超閾值成分J按 `(view_index,start,end)` 排序；每個J只取其實際peak的四個scalar `(R_large,R_mid,R_patch,e)`，按SHA-256 `20261025:<series>:G4:<view>:<start>:<end>`排序得一個固定置換σ，將第σ(i)個tuple交給第i個component。實際peak時間、J、f、觀測mask、q關聯及兩view交集都不移動；stable與q-branch gate改讀置換tuple。不同長度陣列及座標不搬移，沒有q者仍不可假造VERIFIED。這是破壞可靠度對應的placebo，不能視為合法新觀測或實驗因果證明。G3/G4不可合併成一個含糊random baseline。

G5是三個**各自獨立**的控制變體，不串接hysteresis→hard→soft。hard/soft共用原始 `f>τ_.01` 成分作輸入；hysteresis使用下述low/high成分。每個變體只對同views的 fine proposals處理，再與未改的C作union。hysteresis在各view上取 `f>τ_.1` 的連續成分，只有含 `f>τ_.01` 的成分保留。hard NMS對超過τ_.01的成分依raw peak排序，IoU≥.5即抑制較低者；soft NMS同順序，IoU>.5時peak乘(1−IoU)，衰減後peak≤τ_.01則刪，更新排序至無剩餘成分。區間採inclusive端點，IoU用點數；只在observed support內作成分，不跨missing gap。

## 7. 可證偽預測與直接 STOP

- **A3短事件／既有n5**：局部尖峰不再被全長EWMA壓低，但新增fine告警的FP不能照OR一起增加。B須比G2同views無gate OR及G3獨立重查、G3m matched-count null的 pooled F1 各高≥.02，且比G1/G2/G5所有事前固定簡單控制的最高F1高≥.02（只取baseline上包絡，不用它調方法）；raw/post AP與FP全報、5條及去TS5同報，不能只報fine-U。差別小於.02或去TS5方向反轉 → `H5_NO_INCREMENT_STOP`。這是探索性kill screen，沒有顯著性確認。
- **機制預測**：在預先決定要重查的component中，改變render context應能拒絕某些原先超閾值的false alerts，較少拒絕真事件；用保存結果事後統計此預先政策的TP/FP變化，不用它重訓selector。若d·e的政策收益未勝G3 ≥.02、未勝G3m ≥.02，或保留views後未勝G4 ≥.02，或gate全開/branch-gate-only同樣好 → reliability假說被否定，即使整體F1有小增益仍STOP。
- **覆蓋機會成本**：.8 S10是通常先天滿足、不能保護漏事件的幾何invariant。分開報acquired U（含q多出時域）、anchor-eligible U（q-only不具告警權）、admitted U；事件coverage STOP採anchor-eligible U，不能拿q多看7點補成proposal覆蓋。實際anchor-eligible事件觀測率不能比S10少>.05（分母為全部真事件；n5總48即最多少2個事件）；超過則 `H5_COVERAGE_STOP`，不可用局部AP補救，不據事件位置回頭補窗。
- **NAB長事件，Art與AdEx分開**：C本身的持續區間不被抹除；但fine新增FP仍可能破壞precision。每組都須pooled F1≥coarse−.02、FP≤max(1.2·FP_coarse,FP_coarse+2)、macro event-interval coverage≥coarse−.05；任一FAIL即 `H5_LONG_EVENT_GUARDRAIL_FAIL`。另報每條TP/FP/FN、positive-time fraction、alert onset延遲、interval IoU/fragmentation；不把非one-to-one Orion F1當boundary驗收。不跨Art/AdEx抵銷失敗。
- **反例必須接受**：跨尺度一致的背景尖峰會通過stable gate；真正孤立異常可能在shifted rendering中消失；coarse低rank事件可能永遠看不到。任何一者造成上述guard失敗就停，不加third query、不改.9/.5/8+2、不換alpha、不刪TS4。
- **無動作／無增量STOP（labels前）**：per-series actual verify=0標H5_NO_ACTION_FOR_SERIES，不歸功於conditional acquisition；若全5條actual verify總數=0或原始anchor J總數=0，整批H5_NO_ACTION，保存trace、不開labels。若全5條沒有任何pair-VERIFIED成分或沒有fine新增區間，H5_NO_INCREMENT，不能靠stable-only/OR稱重查成功。每條0/1/2次verify與不可比較分母全報，不丟掉無動作序列。
- **技術STOP**：共同M12 pool不足、budget不符、control缺失、parity/finite/mask錯誤、缺測被當normal、action用到未付費fine資訊、超時，全部保存terminal partial、labels後續NOT_ASSESSED；不patch-and-retry。若只有coarse保留帶來的trivial recall不變，記 `H5_NO_METHOD_NOVELTY`。

## 8. 最小未來額度與真正未讀資料：本次一律不執行

| 後續階段（均需另案freeze/授權） | 最小有意義額度／終止點 |
|---|---|
| algebra/source mocks | 0私有資料、0encoder、0labels；只驗融合2D map/bilinear前後回P0（非branch 1D均值）、rank tie、8+2依賴時點、missing拒絕、budget/action ledger、union告警計數與固定反例；不是增造synthetic anomaly labels |
| 一次cached CPU kill test | 僅既有5條P0 cache，新增encode0；4 threads、900s外層TERM/KILL+10s，單次claim；固定全部控制一起跑、來源hash先查、所有selection/score/parity先於labels。以保存的31條中的五條做探索，不發表confirm；無效/FAIL不追加變體 |
| 若CPU全部通過，才申請NAB真實sparse guard | 只用既有Art6＋AdEx5；須新建sparse tokens，現有full-memory CF不夠。研究端預留每條≤63 unique fine images（12M＋聯集最多51 query），11條總≤693新增fine encodes；既有coarse可驗hash後使用。這是多config研究上限，單config仍12＋10。單次GPU≤30min，超時保存partial；若必須重做coarse則另列ΣnA成本、重新審查，不能塞入693 |
| 一次真正confirm（未授權、數量待來源核驗後freeze） | Yahoo A4、未讀NAB AWS/Traf/Tweets為候選，不現在掃檔、挑系列、讀score/labels。先核實使用權、source/version/hash、過去存取紀錄、長度分層與eligible比例，按與結果無關的規則選樣；再一次性封存樣本與power/precision理由。無乾淨集合則 `H5_CONFIRM_UNAVAILABLE`，不得拿A3-80頂替 |

R2增加G3m後，693上限的明確聯集帳：S10 10＋P5新增鄰窗≤5＋uniform10＋random10＋A-greedy10＋B額外重查≤2＋G3額外重查≤2＋G3m額外重查≤2＝51 query；加共享M12＝63。G2/G4/G5重播同views不再forward。若common-pool、matching CPU或多控制運算使額度不足，先報不可行，不砍強baseline、不宣稱model forward零成本。

資料狀態以[既存31條inventory](../h3/inventory.json)及[G2 D0](../g2/G2_D0_FEASIBILITY.md)為限：A3 pilot20、Art6、AdEx5均探索過；H4五條更已反覆使用；其他80條A3已有G1 confirm，也不再是未讀。A4與AWS/Traf/Tweets只有歷史「未讀候選」紀錄，**當前乾淨性／可取得性UNKNOWN**，本次沒有掃描或保證。NAB兩個舊子集的真實sparse品質、長事件端點能力、H5所有品質及全部confirm，仍是NOT_ASSESSED。

**下一個決策只需判斷本方法是否值得一次最小kill test**：接受即一次freeze完整harness、controls、claim和額度；拒絕即H5設計STOP，不再從同一批n5追加平均／閾值變體。PR21維持Draft、Issue20維持open。

設計核對：獨立read-only複審指出連鎖query、重疊score reducer、G3資訊洩漏與G4置換、soft-NMS cutoff的缺口；已將其寫成明確規則，第二次複核確認四項缺口已解決；另明列G5三個獨立變體以免NMS串接。本次R1–R4修正與代數fixtures見CPU協定；共同pool的實際抽樣／正常性、reliability收益、private integration均未驗；僅有上述既存n5幾何下界。固定代數驗算47/25=1.88、8+2=10與上列EWM反例；未新增任何標籤、分數或效能結果。


## 9. 跨尺度風險與預先ledger

`f_k>τ_raw(coarse)` 的尺度可比性未證；三branch salience rank不是正常性校準。若門檻使J、verify或admission為零，保留NO_ACTION/NO_INCREMENT，不能改tau、.9、λ或8+2。labels屏障前固定保存每條：coarse raw/EWMA threshold及各query raw min/median/max（只作描述，無p值）；原始anchor J數、q J數但q-only admitted=0、stable/unverified、每回合eligible action/paid origin與選擇、實際verify0/1/2、G3m schedule/target/NOT_COMPARABLE、pair驗證成功/失敗/空交集、拒絕與採納fine區間數、acquired/anchor-eligible/admitted mask hashes、成本、pre-label stop。labels屏障後才算coarse-only、fine新增與canonical union的TP/FP/FN，包含fine extension/bridge對interval計數的影響；不把兩channel TP相加冒充union TP。詳細規格與無標籤驗證範圍見[H5_CPU_PROTOCOL.md](H5_CPU_PROTOCOL.md)。數學及識別修正建立的是可測問題，並未產生方法性能：若只勝OR、未勝G3m或無action，直接H5_LOW_NOVELTY_OR_NO_INCREMENT，不再增造後處理變體。
