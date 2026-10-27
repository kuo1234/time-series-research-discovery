# O1-H3／H-Y1：來源調查、真實 cache 盤點與設計判定

2026-10-25；O1 branch `88da2d2` 為歷史基線，S1 最新 `513af29`、S2 修正 `fc435fa` 另行以 Git ref 讀取。依據 #20 留言 [6393812115](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6393812115)、[6397610652](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6397610652)，以及 owner 本次「開始調查，需要測試請連線到 kuo」。

## 1. 判定與範圍

**`H3_DESIGN_STOP`：目前 m12／≤2×／逐序列經驗窗口尾校準的具體版本，缺少可識別的 selection-matched null；不進入品質 pilot。** 這不否定所有正常參照校準或 interval methods。H-Y1 為 `DESIGN_BLOCKED_BY_REFERENCE_NULL`；新穎性一律 `NOVELTY_PENDING`。本次沒有得到新方法的 AUPRC、F1 或 FP 結果。

H3 的關鍵問題是能否得到與 coarse top-K 候選可比較的正常參照，而不是先寫一個 empirical CDF。互不重疊不等於獨立，低 coarse 分數不等於正常，fine 未觀測處不能作正常反證。現有五條 cache 能重算一些細分數，不能提供已知正常、選擇機制匹配、獨立的校準樣本。

已在 kuo 完成一次事前寫下協定的 CPU inventory；新增 encoder forward=0、新異常分數=0、讀取標籤=0。未跑新 scoring／品質比較、訓練、模擬、A4 或新 NAB。未新增 PR、未修改既有實驗、未變更 Issue／PR 狀態。遠端初次 SSH timeout 留作連線失敗；owner 恢復連線後才做唯一一次 inventory。

## 2. 承接的歷史事實

- Phase R 重現的是 w240 的 9 個 dataset×alpha 格，不是附錄 w28=.906；短窗缺口仍未解。
- G1 confirm80：A3 raw AUPRC +.2451，EWMA 後 +.0641；成本9.48×。Art／AdEx raw AUPRC −.0984／−.1633。這支持研究動機，沒有隔離時間窗、拉伸、memory 和 overlap aggregation 的因果貢獻。
- P0 的 UX12 只在五條 A3 支持技術可行；TS5 主導部分增益，H12 對 UX12 的微小收益在 m25 反向，不能把 coarse-normal mining 當已成立機制。
- P1 gate 未觸發、FC 單一幾何失敗、S1 CON／SCAN 失敗均保留。S2 五個固定規則停止；精確 pooled oracle 的 NAB +.080 來自 AdEx，不能沿用舊的「NAB 無空間」。oracle 讀標籤，只是固定動作空間診斷。
- A3／Art／AdEx 已多輪探索。G1 confirm80 不能再次當 H3 的未讀 confirm。保持離線 transductive 範圍；#26 與 ACI 不混入本題。

## 3. 先例核對與最強反駁

以下是本次查閱的 primary sources。沒有以「未找到完全相同組合」推論 first。

| 先例 | 實際機制與條件 | 對 H3／H-Y1 的限制 |
|---|---|---|
| [CrossAD，NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/file/c9658e8c20879632cb1cfca91d80ceb7-Paper-Conference.pdf) | 訓練式跨尺度重建、跨窗全域 context，聚合重建誤差 | 跨尺度關係、全域脈絡與融合已有先例；凍結 ViT 的差異本身不夠 |
| [Goswami 等，ICLR 2023](https://assets.amazon.science/3c/21/100e669241d0b75aa3372dfdaaac/unsupervised-model-selection-for-time-series-anomaly-detection.pdf) | 無標籤模型選擇，proxy metrics／synthetic anomalies／robust rank aggregation | label-free selector 非新原理；本次不採用合成資料 |
| [Xu／Boström，COPA 2026](https://proceedings.mlr.press/v329/xu26a.html) | 重建殘差為 nonconformity；latent squared distance 調 calibration weights 和 miscoverage level | **比摘要描述更近的先例**：reference-conditioned calibration 本身已有。須超越換成 CLIP feature 或兩分支校準 |
| [COGNOS，ICML 2026](https://proceedings.mlr.press/v306/shang26e.html) | 訓練時 Gaussian-white-noise regularization，再用 adaptive residual Kalman smoothing | 不是任意 frozen score 都可直接套用的同一機制；也不能把一般保峰／adaptive smoothing 當新原理 |
| [ActionFormer，ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136640485.pdf) | 學習 temporal feature pyramid，監督式分類與邊界距離回歸 | 只能借鑑多時長表徵／定位分工；無訓練的固定規則不會自動具有學得的邊界能力 |
| [AnomalyDINO，WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf) | 預訓練 patch features 對 nominal image memory 做 nearest matching | normal patch memory、training-free／few-shot 都是先例；其正常影像參照不能等同本題無標籤 test-sequence memory |
| [MDI，TPAMI 2019](https://pubmed.ncbi.nlm.nih.gov/29993434/) | interval 與其餘資料的分布差異，以 KL divergence／proposals 排序異常區間 | interval proposal、範圍偵測本身已存在；本次該來源核對限摘要，未據此宣稱完整實作等價 |
| [Ultralytics architecture](https://docs.ultralytics.com/guides/yolo-architecture) | backbone／跨尺度 neck／box-class head；版本間 FPN／PAN 與 head 不同 | 借概念不代表需另做 YOLO forward；COCO 物體類別不提供時序正常性的定義 |

Xu／Boström 全文已透過官方頁所連的 [PDF](https://raw.githubusercontent.com/mlresearch/v329/main/assets/xu26a/xu26a.pdf) 下載到暫存並讀取 §2–4。§3 weights 為 `w_i=1-d_i/sum(d)`，並以最小 latent distance 的 tanh 調 miscoverage；§4 評估是 synthetic data 上的 reconstruction models。文中討論 exchangeability 限制。不能將其結果外推到本題的污染 memory、top-K selection、event FP 或真實 benchmark。全文與抽取文字不加入 repo。

**機制增量最低要求**：同資訊的獨立 empirical-tail＋max／OR、Xu-like latent-weighted calibration、interval-only scan／hard-soft NMS 都不能解釋掉收益，且移除 paired reference conditioning 必須讓增益消失。若只是 rank normalization→max、各分支 E7／E16→OR 或換 backbone，記 `H3_NO_METHOD_NOVELTY`。

## 4. kuo 實際資料盤點

主機 `spark-3994`，私有根目錄 `/home/p76141495/vlm4ts_phase_r`。結果：[inventory.json](inventory.json)；協定：[H3_INVENTORY_PROTOCOL.md](H3_INVENTORY_PROTOCOL.md)；腳本：[h3_inventory.py](h3_inventory.py)。

| 證據 | 實測可得性 | 使用界線 |
|---|---|---|
| Phase R coarse＋G1 full-fine agg＋fine render | 固定 A3 pilot20、Art6、AdEx5，31/31 三種檔案存在 | 只有存在性檢查；未驗證這31組分數內容／一致性。full-fine 是全 memory，不是同成本 sparse |
| P0 large／mid／patch embeddings | TS2／4／5／13／23，5/5 cache 成功以 CPU mmap、weights_only 讀取；每份約478MiB，SHA 見 JSON | 可重建這五條的 patch matching；未驗證正常性或重新驗證 cache parity |
| fine per-window／patch anomaly scores | P0 可由 cache 重算；FC harness 的 run path 沒有持久化 maps／vals／tokens | 不應把 FC 彙總 CSV 當逐窗分數；本次未全面掃描遠端其他目錄，其他副本是否存在為 unknown |
| coarse patch embeddings | 既有 harness／本次精確路徑盤點未證實保存 | 不把已對齊 coarse score 當 coarse patch features |
| normal reference／校準集 | 有候選排除的 m12 索引規則，沒有正常性保證；沒有本次驗證的 selection-matched paired null | 不能稱 clean normal calibration data |
| NAB sparse embeddings | 本次未證實存在；P0 封存只保存五條 A3 | FC 曾有真實 NAB sparse 模型結果，但其 per-window evidence 未被該 harness 保存，不能說 NAB 從未做過 sparse forward |

五份 cache shape 完全相同：large `[237,169,896]`、mid `[237,196,896]`、patch `[237,225,1,896]`，float32。五條 coarse 檔為1680長，fine agg 為14400長，必須用上游 stitch/align 座標處理，不能逐 index 直接比較。

| A3 | m12 最大互不重疊子集 | 排除候選後可取不重疊窗 | 再排除 memory 重疊後 | 假想 rank 最小刻度 |
|---|---:|---:|---:|---:|
| TS2 | 11 | 48 | 34 | 1/35≈2.86% |
| TS4 | 11 | 49 | 32 | 1/33≈3.03% |
| TS5 | 11 | 47 | 32 | 1/33≈3.03% |
| TS13 | 11 | 48 | 33 | 1/34≈2.94% |
| TS23 | 11 | 48 | 32 | 1/33≈3.03% |

這些是 fixed-length interval packing 的幾何計數，**不是有效獨立樣本數**。即使不排除任何窗，237個 stride7 的 w28 窗最多也只能取60個不重疊窗。不得把225 patch、240 pixel columns 或五條不同分布的序列直接拼成獨立正常樣本。

## 5. 兩個最小候選與可實作公式

下式只把研究假說具體化，**未實作、未執行**。固定 candidate selector K10、memory m12；fine 未觀測處為 `NOT_OBSERVED`，交由 coarse 路徑處理，不填0。memory M 和 calibration R 必須分離，參照與候選用相同 scoring function。

### H3 主方案：paired reference 條件下的「額外定位」證據

對每個已觀測的28點窗 W，列舉其內 contiguous intervals I，時長集合固定 `{1,7,28}`；`F=W\I` 作局部側翼，F 空時不計該項而保留 coarse branch。尺度 `a∈{c,f}` 的對比為

`L_a(I) = (mean(s_a[I]) - median(s_a[F])) / (MAD(s_a[R])+epsilon)`。

`epsilon=1e-8` 固定；MAD=0 則 abstain，不用極小分母救援。`z(I)=L_f(I)-L_c(I)` 表示相對 coarse 的額外定位對比。對 calibration windows 執行**相同 interval 搜尋與取最大值**，得到 `Z_r=max_I z_r(I)`，避免把搜尋後最大值和單次點分數比較。context g 只由 coarse 窗口最大分數在 reference 中的事前固定四分位格決定。

`p_joint(I|g)=(1+sum_{r in R_g} 1[Z_r >= z(I)])/(|R_g|+1)`。

這是保守的搜尋參考排名構造，**在本題尚不是有效 conformal p-value**：R_g 正常性／可交換性／選擇條件匹配未成立。g 空、樣本不足、沒有側翼或 fine 缺失則 abstain，不能稱正常。標籤不進入 L、g 或 threshold。

輸出保留 coarse 的既有警示與 persistent evidence；只以可用的 joint evidence 增加短區間，沒有 joint evidence 不刪 coarse 告警。這能避免「fine 低分抹掉 coarse」的一種傷害，**不能保證**不增加 FP，也不能保證 point AUPRC 或 coverage。它對真正長事件可能沒有額外效益；改為允許 fine 否定 coarse 需另立假說，不能此時暗加。

研究上的差異候選是 paired-reference 下的跨尺度定位對比與搜尋相容的 null，而不是一般 latent-distance calibration。然而目前不足以支持其可行性或新穎性；four-bin conditioning 只會進一步減少可用 R_g。

### 同成本簡單 null baseline

用完全相同 M、R、候選、觀測 masks 與每個分支的 interval-max reference，分別產生 `p_c`、`p_f`，以 `min(1,2*min(p_c,p_f))` 的 Bonferroni-style OR 做排名／告警。即使公式做了 multiplicity 修正，也只有在各分支 p 本身有效時才有相應保證；本題目前無此保證。比較 H3 與它可檢驗 paired conditioning 是否真的提供額外訊息。

必報強對照：COARSE、REP_E16、REP_E7、REP_RAW、MAX_E16、two-branch OR、分支 rank→max、Xu-like reference weighting、固定 hard NMS／soft NMS／closing 的 interval baseline。所有新增 baseline 規則須在任何 quality run 前指定，不能看結果選 IoU／gap／平滑參數；本次因 null gate 失敗，不定義或執行這些後續配置。S1 CON／SCAN 保留失敗對照，不重包裝為候選。

## 6. H-Y1 一頁比較：固定統計 interval proposals

```text
saved coarse ──→ coarse persistent intervals ───────────────────┐
       └──→ sealed top-K10 → observed fine windows              │
                            └→ duration {1,7,28} proposals       │
disjoint paired reference → same search/null → extra localization│
                                                           merge
                                         → [start,end,evidence]
```

這是固定統計規則，沒有 learned interval head。借鑑 YOLO／ActionFormer 的尺度與定位分工；不產生2D box y、不新增 YOLO CNN、不聲稱具 detector 的學習能力。D0 已經做 top-K＋hard nonoverlap，所以單改 proposal／NMS 不構成增量。

H-Y1 只在真實 fine 支持內推斷短區間，候選外邊界來自 coarse。若真實事件跨越細看窗外，fine 無法確認延伸邊界，必須保留未知或 coarse 範圍，不可填出完整事件。28點候選硬邊界本身會造成截斷與偽 boundary。上述28點 duration 的 flank 為空，主方案會 abstain；這揭露了只用局部已觀測 evidence 的限制。

預期但未驗證：A3 短峰可能免受全域EWMA稀釋；Art／AdEx 可能保住 coarse 的長事件覆蓋，卻因額外 fine pulses 增加 FP。生成 boxes 不會自動提高 point AUPRC；另須預登記 point score 投影，不能只報 event-hit。event-hit／interval coverage／point ranking 都要分開。

兩項 cheap falsification：①本次已完成的 reference packing＋預算檢查，否定此版1%直接 empirical-tail 實作；②未執行的 selection-matched reference 支持性檢查：候選 coarse context 是否落在 calibration 的支持內、同搜尋下 held-out reference 的 empirical ranks 是否嚴重失衡。②需要 paired fine scores，與正常性假設仍須分開，不能用未標籤 reference 的 rejection rate冒充真 FP。

H-Y2（synthetic-supervised head）只列備選：涉及新訓練與 domain shift，不屬本次執行；不稱 training-free。若將來採用，須獨立處理注入分布與真實測試標籤隔離。

## 7. 真實成本：calibration 不能免費

cache 對 cache，典型 A3 nA=25、nB=237、m=12、K=10：

| 方法 | 唯一 encoder images | 對cached coarse的倍數 |
|---|---:|---:|
| coarse | 25 | 1.00 |
| fixed full w28 | 237 | 9.48 |
| sparse cascade | 25+12+10=47 | 1.88 |
| sparse＋r個額外 calibration窗 | 47+r | (47+r)/25 |
| full-memory hybrid | 25+237=262 | 10.48 |

≤2×只剩3張額外 calibration images。既存full237 cache讓本次診斷不用 forward，**不使部署時額外 calibration 免費**。m12若兼作calibration，必須 split／cross-fit、剔除自己與重疊區，且其 scoring reference 改變；不能聲稱與固定m12 scoring是同一null。

對一般長度T逐序列以 `nA=floor((T-240)/60)+1` 計帳；必須檢查 `m+K+r <= nA`，不能把A3的1.88×套到NAB。匹配成本、CPU aggregation、memory峰值、wall time須另報，本次沒有品質或系統速度測量。

1%直接 empirical rank（非隨機化、非參數式）至少需要99個校準單位；在現有 packing32–34且尚未context分組前已不滿足。這是該版離散rank解析度的限制，**不是所有尾端估計法或所有H3的不可行定理**。parametric tails、隨機化p值或跨序列pool會改變假設／方法，不能為過gate臨時替換。

最低新增資訊：與候選採樣機制匹配、score函式相同、memory建構獨立的paired calibration；每個使用的context至少99個可信校準單位只是名目下界，選擇與時間依賴仍須論證。若另編99個fine窗，典型成本至少146/25=5.84×，尚未乘context或搜尋修正，已超目前預算。保存coarse/fine paired statistics與selection metadata是必要條件；是否能用跨序列共享則未識別，不能要求新GPU先碰運氣。

## 8. 唯一最小 CPU pilot protocol（提案，NOT RUN）

**Null-first sequential pilot**，只用已存在的P0五條cache作 feasibility，最多一次、CPU 4 threads、15分鐘，0 encoder forward。不可因gate fail改用CF補缺、pool其他資料或重設alpha。

1. **G0 input／null**：來源及cache hash；固定M、R、排除規則；相同scoring/search與selector的條件支持；每個事前context的可用非重疊單位與依賴評估。若無法論證null匹配，或1%rank解析度不足，記 `H3_DESIGN_STOP` 並停止，後面 `NOT_ASSESSED`。本次幾何結果已觸發不足條件，因此**不執行此pilot**。
2. **G1 方法識別**：若未來另案修復G0，以freeze後的joint/independent-null對照檢查paired conditioning；保留所有消融。與同資訊簡單OR差小於.02的quality收益則 `H3_NO_METHOD_NOVELTY`。
3. **G2 A3**：未來quality階段同報pre/post point AUPRC、event TP/FP/FN/F1、top1%-hit。對最強同資訊基線，post AP與event F1各至少+.02；去掉TS5方向仍正。alpha=.01固定，不能由真值決定per-series閾值。五條SP僅feasibility，不能替代20條／獨立confirm。
4. **G3 guardrails**：Art、AdEx各自pre/post AP不低於coarse−.02、interval coverage不低於coarse−.05、event FP不高於max(1.2×coarse FP, coarse FP+2)；A3 FP亦對最強基線限1.2×。現有NAB full-memory CF不能當sparse品質驗收，真實paired資料缺失時記 `NOT_ASSESSED`，不得PASS。
5. **G4 cost**：每條cache-matched encoder成本≤2×；額外reference、所需上下文／新增候選全部計入。CPU／memory不能只報forward數。超出即STOP。
6. **G5 held-out**：本輪資料全部探索，不能confirm。任何真正holdout測試前須完整凍結方法、point-score projection、baseline、event matching、樣本名單和統計方式；新資料另授權。建議confirm各資料集配對CI下界>0且守住G3；未讀A4／NAB不能現在拿來挑規則。缺heldout或G0失敗，全套method claim不得通過。

以上是單一條分階段pilot的gate，**不是聲稱五條A3資料足以完成NAB／heldout驗收**。數值門檻沿用既有S1量級作本設計的事前建議，尚未經新quality結果選擇。quality stage現在沒有可執行資格。

## 9. 反例與可否證觀察

| 反例 | 預期失敗 | 真正需要的檢查 |
|---|---|---|
| 正常高頻噪音被fine放大 | localization contrast升高，增加pulse FP | 正常性來源獨立的資料上檢查event FP；未標籤reference僅能報拒絕率 |
| 長事件且coarse準確 | fine內部小峰誤分割；只加告警保住coarse也可能增FP | Art／AdEx分開看coverage、碎片數、FP；禁止只看event-hit |
| reference被異常污染 | empirical tail變寬漏峰，或context失配錯校準 | 需獨立污染審計；不能用真值移除reference再稱無監督 |
| shift／非平穩 | reference不代表候選null | 事前時間區塊的support／rejection drift；拒絕率不等同真FP |
| 多interval／多尺度搜尋 | winner's curse與多重檢定使point p不可直接用 | null也走同搜尋，先控制window最大統計量，再論證全序列多重比較 |
| top-K conditional bias | 低分reference對高coarse候選給過小tail rank | selection-matched conditioning；缺共同支持時abstain／STOP |

## 10. 同一O1內不同原因的下一個假說（只提出，不執行）

**H-OA：overlap aggregation／候選邊界造成的定位可靠度差異。** G1全窗每點重疊平均，sparse局部只含少量窗；先前稽核已指出兩種score構造差異，但未在固定memory、候選、座標下單獨隔離重疊聚合。可能有用的訊息是「同一時點在相鄰窗不同patch位置的定位是否一致」，而非再估極端normal tail。

最小判別可用五條P0 cache固定同一M12，對原K10及其±1個fine鄰窗重建score，對照單窗與固定重疊平均；檢查峰位置與邊界距離、重疊一致性。這是不同物理／幾何原因，仍可能只是已知overlap averaging工程。新增部署鄰窗最壞20張，成本67/25=2.68×，所以不能沿用≤2×主張；不預設值得做，也不自動執行。若無法在固定預算設計隔離對照，保留 `REFRAME`，不接力無限試變體。

獨立審查指出：原FC的M12僅排除原候選±3，不能保證對擴充鄰窗仍無重疊。若未來設計此診斷，應先對擴充候選聯集排除重疊，再固定同一份M12供單窗／重疊兩臂；若可用pool不足則STOP。這會與歷史FC的reference定義不同，需明列，不能一邊改memory一邊把結果全歸因aggregation。

## 11. 執行證據與未完成項

inventory於遠端新目錄 `h3_inventory_20261025_01` 唯一執行，exit0，程式內wall 1.426秒（不含Python啟動、SSH、傳檔）。本地與遠端執行前SHA一致：

- inventory script `d8d4a1dd4924bed58576147e0c69960a55add69d1706f0851e4e621a3d72c97b`
- inventory protocol `b61f43ad4898dc3677e22bb41177d44c2b7e30f4ef32ab6d5ff42d38b79b8d0d`
- sealed FC selector source `b236faa96e839bafee4a79a31f0066d801bcb37e199d13ae42e813aa735783c2`

cache SHA、精確私有路徑、tensor shapes、31條manifest見JSON；沒有原始數列、標籤或逐點score。盤點不等於null驗收。未測reference污染、cross-scale joint distributions、性能、有效樣本數、NAB sparse quality或heldout。這些限制導致目前設計STOP，而非遠端連線失敗造成。

獨立唯讀審查未發現本次交付的阻擋問題，並確認數字／程式／JSON一致；未獨立重跑遠端或重讀全部全文。§8是gate proposal，不是executable/sealed quality pilot；point-score projection、baseline參數與event matching須在任何未來quality run前另行完整凍結。
