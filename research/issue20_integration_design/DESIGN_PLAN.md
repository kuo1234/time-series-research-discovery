# 設計計畫：保留點級解析度的時頻參考整合

日期：2026-10-25。狀態：設計提案＋人工模擬。目標：建立能兼顧點異常、區段異常與正常狀態變化的有效方法。本文不是失敗分析論文提案。

## 1. 建議與研究問題

**依已完成模擬修訂：優先研究「連續點級輸出＋時頻參考特徵的逐點判別」**。點級殘差維持原始解析度，區段證據作輸入特徵；不把區段高分直接廣播成點級答案。全域與脈絡檢索必須同時比較：第一輪非學習conditional未勝global，P0.5相同訓練資料的full head比local+global head增加.0967 interval macro；兩輪估計不同，不能混成單一結論。P0.5已取得同生成器新seed的探索性訊號（interval macro +.0847、點級AP無損），但正常分布改變的安全條件仍失敗；尚非已驗證的新方法。

研究問題：在固定正常reference大小及推論預算下，能否透過中心外脈絡選擇可比較的正常片段，再融合點級殘差與區段時頻差異，在不犧牲點定位的情況下改善區段／脈絡異常？這是待驗證的效能主張；沒有預設新方法一定成立。

使用情境先固定為**離線單變量，有獨立正常reference與正常calibration**。這比原ViT4TS自參考多一個資料假設。不能把增加正常資訊的收益全部歸因於模型改進；對照方法必須得到相同reference。沒有可用正常資料的序列需另列設定，不得用test標籤挑正常片段補齊。

## 2. 來源與整合理由

完整查核與替代方案見 [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md)。本輪搜尋13項相關方法／來源，保留以下功能分工：

| 元件 | 借用來源 | 想取得的能力 | 避免的混淆 |
|---|---|---|---|
| context／suspect拆分 | NCAD、TFAD | 待測中心不直接決定檢索對象 | 不把加入context本身宣稱首創 |
| 正常reference與多個比對 | CMP、PatchCore、conformal kNN；MEMTO作訓練替代 | 限制正常參考、降低單一偶然匹配影響 | 乾淨bank不等於自參考；多鄰居仍可能共同被污染 |
| 時域／頻域中心表示 | TFAD；CATCH提供較細頻帶的升級思路 | 保留level、shape與週期差異 | 三個粗FFT band不等於頻率patch網路 |
| 單點支線 | 簡單median residual baseline | 保留定位，不用寬窗分數取代每個點 | 保留支線並不保證融合後AP無損 |
| 獨立normal calibration | conformal kNN；SPCI為時序升級候選 | 讓不同尺度可比較、檢查誤報 | 有相關性的window不自動滿足conformal保證 |
| reference交換／忽略測試 | Anlu的counterfactual supervision | 檢查是否真的利用reference | Anlu已提出核心概念，不能重複宣稱新穎 |

TFAD已整合NCAD式拆窗與時頻表示，Anlu已訓練reference-conditioned模型。本文可爭取的差異是**固定bank下、中心外檢索與中心評分分離的明確推論規則，及不犧牲點定位的證據融合**，而非元件清單。是否具有論文層級貢獻，要由必要性消融、同資訊基線及真實泛化決定。

## 3. 第一版演算法（數值代理已實作的部分）

令reference為R、normal calibration為C、待測序列為X。R、C、X彼此分離。對每個t與中心尺度w∈{1,17,65}：

1. 中心S[t,w]涵蓋w點；左右flank各32點形成context。只從flank算c[t,w]，只從中心算z[t,w]。
2. c用兩側的bin均值／平均／標準差與可用FFT band描述；z用中心bin均值／平均／標準差，w足夠長才加入FFT。以R之均值與標準差標準化，不用每窗z-normalization抹去振幅／level。
3. bank每4點取一個reference中心、最多512筆。先依context距離找K=32個reference。再在這32筆中找中心距離最小的3筆，平均其Euclidean距離作d[t,w]。不能先看中心決定這32筆。
4. 獨立local分數l[t]=|x[t]−median(x[t−14:t+14])|。
5. 依C得到各尺度與local的經驗右尾p值。主融合為四路聯集p=min(1,4×min(p_local,p_w1,p_w17,p_w65))，score=−log(p)。這是固定Bonferroni式組合；本輪只檢驗經驗alarm，不宣稱任意時序下的FPR理論保證。

所有arm使用共同有效點t∈[64,T−65]。此版使用未來flank，明確屬離線，不能報串流偵測延遲。計算量約O(3TBd)，bank有固定上限；目前為CPU數值代理，沒有視覺token或神經表示。

```mermaid
flowchart LR
    R[正常 reference] --> M[context 與 center 成對記憶庫]
    X[待測序列] --> C[中心外 context]
    X --> Z[中心時頻表示]
    X --> L[局部點級殘差]
    C --> K[以 context 檢索 32 筆]
    M --> K
    K --> D[中心距離的 3 鄰居平均]
    Z --> D
    N[獨立正常 calibration] --> P[逐分支校準]
    D --> P
    L --> P
    P --> F[固定融合與逐點分數]
```

## 4. 這次模擬能回答與不能回答什麼

固定協定見 [SIMULATION_PROTOCOL.md](SIMULATION_PROTOCOL.md)，程式見 [simulate.py](simulate.py)，執行前config與source hash見simulation_results/final_cached/pre_run_manifest.json；先前未完成執行另存final_run/。

12組獨立seed（同seed各異常家族為成對設計，非獨立樣本），六類人工異常；另含正常狀態變化、未見正常振幅、漂移與5%reference點污染。所有元件與seed在結果前固定；不依成績挑家族或改門檻。periodic omission是波形抑制代理，不是Anlu那種同query、不同正常規則的完整語意反事實任務。

模型不接regime ID或異常標籤；但人工過程很簡單、reference確定正常且同分布，這些都不能外推至NAB或A3。clean/regime為同一正常過程的兩個獨立實現，不是兩種不同正常機制；依預先固定四control平均納入gate，另列每個control，不能將其當成額外兩種泛化證據。

模擬先比較：local、global3NN、conditional、多尺度time-only、random reference、local＋conditional主融合、整段test排名的簡單max。最後一項是離線transductive比較，沒有合法calibration門檻之意義。污染與reference配對破壞採相同中心尺度作成對壓力測試。

**結果：SIMULATION_REFRAME。** 完整結果見[SIMULATION_RESULT.md](SIMULATION_RESULT.md)。12-seed、1,920筆紀錄獨立重算與hash檢查一致。時頻區段證據比local在五類區段異常AP增加+.149至+.456，但tail聯集讓尖峰AP由.6412降至.0121，未見正常狀態／漂移alarm達.8391／.8955。conditional對global區段macro AP為−.0091，因此尚無理由把context檢索設為最終必備元件。

後續推薦為**逐點特徵融合**：分支保留連續幅度，不先壓成有限calibration尾排名；以小型逐點判別器輸出score，alarm再獨立校準。global與conditional用同架構消融比較。這是針對上一輪探索的設計修訂，不能視為新confirm或事後救回舊判定。固定規格見[POINTWISE_PROTOCOL.md](POINTWISE_PROTOCOL.md)，只使用新seed人工資料。

第二版仍未解決正常漂移與reference之外的新狀態；all-control safety失敗，不能因新主判準較窄就宣稱原guardrail通過。

## 5. 推進階段與驗收

### P0.5：連續特徵的逐點融合（已完成人工pilot）

- 先保持reference、descriptor與尺度不變，只改score結合方式，以免同時更換encoder與融合。
- 7維特徵：local＋global三尺度＋conditional三尺度，各自用normal calibration平均／標準差轉z，再用sign(z)·log(1+|z|)保留超出calibration最大值的幅度。
- 四個固定HGB head：local-only、local＋global、local＋conditional、全部7維。這是特徵判別代理，尚非TCN point decoder。
- 與raw local、固定連續max、原tail union比較。人工train16 seeds／validation6／test12完全分離；validation只報告，不選模。測試標籤在模型與分數封存後才用於metrics。
- 這一階段只檢驗同一人工生成器上的新seed泛化；無新異常家族／正常機制泛化宣稱。後續要另外固定新生成器與真實資料，不以本輪成績挑家族。
- protocol、cost cap、主gate／all-control safety／context增量分開固定，詳見POINTWISE_PROTOCOL.md。未執行真實資料或GPU訓練。

結果見[POINTWISE_RESULT.md](POINTWISE_RESULT.md)：EXPLORATORY_POINTWISE_SIGNAL，ALL_CONTROL_SAFETY=false。Full interval AP .7023 vs連續max .6176（差+.0847，paired-seed CI[+.0523,+.1221]）；point AP兩者1.0；clean/regime平均alarm .02590，但clean單獨.03116、unseen-regime .32403、drift .57375。Level與repeated AP退步，不能只報平均改善。

**下一步先做P0.6跨生成機制確認，再進真實資料。** 固定period集合{24,48,96}、noise sigma{.08,.25}、regime dwell{96,192}、隨機異常起點與強度、獨立train/validation/test generator；先封存單一抽樣分布與seed、禁止事後挑組合。對全模型與相同訓練資料的較簡化head、local/continuous-max同報逐家族AP與逐control FPR；全四control各自<=.03才稱安全，不能再用兩者平均代替。現有head可凍結直接作transfer，以區分新增訓練資料與方法收益；若另訓練，需另列結果與成本，不取代凍結transfer失敗。這是下一階段提案，尚未產生資料或執行。

### 以下P1–P3為尚未執行的後續提案

### P1：先把數值整合版作成可比較方法

- 固定reference來源、時間界線、缺值／重複timestamp政策、bank與calibration大小。保留原benchmark官方split；缺少正常reference時記錄資料設定不足，不能挑test正常點補齊。
- 指標：每資料集macro point AP、VUS-PR、固定normal-calibration alarm門檻之event recall／normal FPR、事件完整覆蓋與point localization。F1只作固定門檻次指標，不以test labels挑最佳threshold。
- 必要基線：local residual、相同bank global kNN、CMP或SAND、TFAD／NCAD官方實作可行者，以及local＋global簡單融合。原CLIP的固定coarse/fine作既有路線對照。每方法能使用的正常資料量一致。
- 必要消融：移除context選擇、移除頻域、移除local、random32、K-center=1與3、固定bank大小。不能把一次測過的全網格事後挑最好；主設定與每一個消融都需先封存。
- 效果判準提案：新資料按資料集等權macro AP比最強簡單融合增加>=.02，逐資料集非劣性>=−.02；點異常定位保留>=95%（提案定義：event hit at top1% point budget相對local baseline的比例；local為0時不使用比值、改報絕對差），已知正常驗證集alarm fraction<=.03。另同報CI與小樣本不確定性，不以點數當獨立樣本。
- 預算提案：CPU先行，最多2h、bank<=512、w固定3個；先通技術與資料檢查，再設計真正未碰資料的confirm。A3/NAB舊31條只可探索。這些是提案，不代表已執行或確認有效。

### P2：只有在檢索有訊號、描述子能力不足時才學習表示

候選為小型TCN時域encoder＋FFT頻域encoder，分別產生context與center表示；保留明確K-neighbor檢索，不直接換成無法拆解的大型adapter。中心局部分數保留原始取樣解析度，區段表示使用不同尺度，不把兩者壓在同一張圖。

訓練使用不同seed與生成家族的人工reference/query任務，加入正常邊界、phase/amplitude jitter，以及Anlu式reference交換任務作必要對照。完整指定L_detection＋L_reference-contrast後才能訓練；係數、架構、資料量與選模依據在synthetic validation前封存。此處尚未指定最終loss係數，故P2不是可立即執行的凍結GPU協定。

Anlu的官方可執行程式／完整預訓練權重在本輪尚未取得；正式比較前先查核公開可用性、授權與checkpoint身份。若無法取得，只能報機制層級對照，不能將自製近似模型稱為重現Anlu。

對Anlu的比較要求：同query＋不同reference規則能力、reference-zero／shuffle消融、同正常資訊與成本；若只是省參數，要實測品質／成本的有用取捨，不能聲稱reference learning首創。

P2預算提案：kuo GB10單卡<=2 GPU-hours、<=3個預先固定training seeds、0付費API；先不下載大型模型。訓練與確認資料、確切GPU成本協定另行封存後才執行。

### P3：視覺支線作可移除的加分項

只有數值整合版在新資料成立後，才比較加入frozen visual patch evidence是否增加互補訊號。相同reference、候選區段與成本下，比數值-only、visual-only、簡單融合及整合版。沒有額外收益即移除視覺支線；方法的目的為提升偵測，不為維持CLIP而增加複雜度。

## 6. 提交與實作清單

| 工作 | 交付 | 狀態／依賴 |
|---|---|---|
| 文獻比較與先行技術 | LITERATURE_REVIEW.md | 已查核，含Anlu與TimeRCD狀態 |
| 固定人工模擬 | SIMULATION_PROTOCOL.md、simulate.py、tests | 本輪範圍 |
| 結果／獨立審查 | simulation_results、SIMULATION_RESULT.md | 已完成，SIMULATION_REFRAME |
| 整合方法設計 | 本檔 | 已依兩輪結果修訂；下一步P0.6 |
| 連續逐點融合 | POINTWISE_PROTOCOL.md／POINTWISE_RESULT.md | 已完成，核心訊號通過、完整安全失敗 |
| 真實資料matched pilot | P1協定與資料manifest | 未執行，依模擬與資料前提收斂 |
| 神經表示訓練／視覺分支 | P2／P3獨立協定 | 未執行，不直接跳階 |

本計畫保留所有舊負結果，但研究交付目標是**有效的整合方法與可重現的效能改進**。若固定模擬未支持某個元件，只降低該元件的證據等級；不把這件事改寫成失敗機制論文，也不將尚未訓練的完整模型宣稱已被否定。

## P0.6 review response (2026-10-25)

The conditional review is tracked in [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md), with finding/code/repair/test/remaining-limit mappings. The [sealed P06 protocol](P06_PROTOCOL.md) replaces the broad future-sweep suggestion with one frozen-head transfer: random event locations/lengths/severity and normal-period/noise/dwell combinations; separate scaling and alarm calibration; per-family normal-point FPR, event recall/precision and flank-contamination diagnostics. Original P0.5 verdicts remain unchanged. No new training/GPU or real-data work is included in this phase.

### P0.6 實際結果（更新，非新提案）

已依審查先封存與推送協定／source，再以完全frozen原head進行一個125.38秒CPU transfer。結果 **TRANSFER_FAIL/REFRAME**：區段有用增量保留（full AP .59917 vs max .46407、同監督local+global .45705），但尖峰AP相對local下降.16801，且control／normal-point safety失敗。詳見[P06_RESULT.md](P06_RESULT.md)及[review response](REVIEW_RESPONSE.md)。

依封存停止條件，本階段停在結果交付；不啟動Logistic/pairing新增訓練、memory更新、GPU、視覺分支或真實資料pilot。不改寫P0.5與首輪結果；任何後續針對point localization或normal-support的新方案需另封存假設、對照與成本。


### 第二輪審查：P0.7設計限定

依review5641570645，狀態為P06_RESULT_ACCEPTED_AS_EXPLORATORY_FAILURE / NEXT_MECHANISM_DESIGN_ONLY。P0.5尖峰正例僅3/691，binary weighting不平衡家族；目前不足以將point損失單獨歸因於融合。詳見[P0.7設計決策](P07_DESIGN_DECISION.md)：三個競爭假說、既有分數的零訓練診斷計畫、局部突出度融合與同資訊max/mean/hard gate、單一score共享alpha，以及normal support另案。新split與執行protocol尚未建立／授權，本次只補文檔，沒有P0.7訓練、推論或新metric分析。


### 第三輪審查交付：execution draft v2

[P07執行協定草案](P07_EXECUTION_PROTOCOL.md)已補退化拒絕政策、尖峰CI非劣性及完整generator分布／分層／隔離，另附[unit spec](P07_UNIT_TEST_SPEC.md)與[來源manifest](P07_DRAFT_SOURCE_MANIFEST.json)。只對手製數值及99500開發fixture執行20項邊界測試；沒有載入模型、分析舊scores、產生validation／confirm或啟動科學實驗。新的P07_MAD_REJECT_V2尚待審核，沒有P07 runner；all24 calibration preflight與正式execution freeze仍是後續前提。這不是恢復Stage B。


### 第四輪：實作與preflight交付

已按IMPLEMENTATION_GO完成run_p07／pipeline／backend／statistics、10contrasts之shared stratified bootstrap、atomic score sealing與source/runtime/approval守門。詳見[P07_RUNNER_PREFLIGHT.md](P07_RUNNER_PREFLIGHT.md)。59項fixture/mock測試、模型bytes-only prepare及成功／失敗mock收據完成；原協定方法／margin／分布未改。沒有實際normal-calibration forward、新validation／confirm或模型效果。原協定內「尚無runner」為先前draft快照，現在由實作source identity補足，但不是科學授權。依第四輪review，先交付一次簡短runner驗收，不再新增純設計方向或自動開跑科學階段。
