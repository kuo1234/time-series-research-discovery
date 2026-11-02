# C1 feasibility and novelty gate

2026-10-26｜回應 [PR #30 review 5646424624](https://github.com/kuo1234/time-series-research-discovery/pull/30#pullrequestreview-5646424624)｜**C1_NO_GO_CURRENT_GATE / ACTIVE_ACQUISITION_VALUE_NOT_ESTABLISHED / EXPERIMENT_NOT_AUTHORIZED**

**決策：停止目前C1的adapter／policy開發，下一個設計選項改為C3的cheap full-scan比較。** 原因是資料可辨識性、selection-matched calibration及acquisition邊際成本均未建立。這是前置證據不足的NO_GO，不是新的科學效能FAIL，也不否定所有active sensing。C2只有在可信mode／maintenance metadata可用時才升為優先。本次不啟動C2／C3實驗、不另寫方法提案。

## 1. 本次實際查了什麼

只讀公開來源的README、LICENSE、格式說明及少數既有論文方法段；資料身份固定到下列repo commit。沒有下載資料集、讀CSV／signal／label JSON、展開含異常位置的檔名清單、查詢私有觀測資料、訓練、forward、fit、benchmark、Pilot或Confirm。只作文字／代數層的成本及CI規劃，沒有新測量。#20／#26的STOP及曝露資料排除規則不變。

本輪許可範圍是metadata調查，不是新的dev或test-label存取權。之後若要補逐group清單，應先由資料保管者提供不含事件位置的metadata manifest，至少含`source_id / original_record_id / physical_device_or_site / acquisition_session / domain / rights / cadence / duration / annotation_schema / mode_metadata_available / prior_exposure`；未知值保留UNKNOWN。Test事件座標、實際短／長事件數、`first_anomaly`、labels及label衍生統計不得混入manifest。只有另行授權的dev標註可供方法選擇。

## 2. Metadata初步清單與數量下界

下表是**候選來源目錄**，不是已確定fresh、已分配split的樣本manifest。`n_eff,verified=0`表示「本輪沒有建立任何符合本協定的有效正常校準單位」，不表示資料實際含0個正常block。Repo commit只固定說明文件，未驗證任何資料bytes／release checksum。

| 候選source／domain | 許可／格式與採樣率 | 事件／benign-mode coverage（metadata證據） | 無洩漏group與有效校準下界 |
|---|---|---|---|
| 新系統觀測／服務或設備 | 未取得owner來源清單、使用許可、格式、cadence | 事件與mode／維護紀錄皆UNKNOWN；本輪未查私有系統 | device/site/session及曝露身份UNKNOWN；未能分dev/cal/confirm；`n_eff,verified=0` |
| SKAB／實體循環水testbed | repo LICENSE GPL-3.0；資料權利範圍須單獨確認。Schema含datetime、sensor、anomaly／changepoint flags；秒級時間字串不等於1Hz，cadence未核實 | data README明列一個normal-mode anomaly-free artifact及valve／其他實驗類別。未讀該artifact；精確interval、短事件數及benign switches數UNKNOWN | 實驗可作候選session，但共享testbed不能當獨立設備；原件／重疊／曝露未核；不能由檔數推出40個獨立groups。`n_eff,verified=0` |
| NAB realAWSCloudwatch／realKnownCause／realTraffic／真實監測 | repo MIT/software文字已見，個別來源使用權仍需核對；timestamped univariate，cadence各source未核實 | README描述已標註異常時段／known-cause，但不證精確point或interval GT；這些候選類別的正常時長、mode coverage UNKNOWN | 多metric可能同設備／incident，檔案不是獨立group證明；未核對全repo曝露清單。`n_eff,verified=0` |
| TSB-AD-U/M的Sensor／Facility等真實來源候選 | preprocessing／curation Apache-2.0，不代表每個原資料集同license；需逐原來源核對。Cadence未知 | collection說明不證短／長事件或benign-mode coverage；資料未取用 | 同原record的channels／切窗可能重複。File-List未讀；實際檔名可能編碼首異常位置，不能靠展開檔名完成metadata稽核。`n_eff,verified=0` |

固定版本的原始metadata：

- SKAB `b2c0d46c2971dcbfe71e26087b6d231998bb91c2`：[README](https://github.com/waico/SKAB/blob/b2c0d46c2971dcbfe71e26087b6d231998bb91c2/README.md)、[data README](https://github.com/waico/SKAB/blob/b2c0d46c2971dcbfe71e26087b6d231998bb91c2/data/README.md)、[LICENSE](https://github.com/waico/SKAB/blob/b2c0d46c2971dcbfe71e26087b6d231998bb91c2/LICENSE)。說明中的dataset計數不完全一致，本gate不據此估獨立樣本數。
- NAB `ea702d75cc2258d9d7dd35ca8e5e2539d71f3140`：[data README](https://github.com/numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/README.md)、[LICENSE](https://github.com/numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/LICENSE.txt)。原#20用過的Art／AdEx及同源資料、所有#27曝露人工集排除；其他NAB類別目前也不自動視為未曝露。
- TSB-AD `303dffbfc11612995b17b06633f8c9d0ea0e38e5`：[Datasets README](https://github.com/TheDatumOrg/TSB-AD/blob/303dffbfc11612995b17b06633f8c9d0ea0e38e5/Datasets/README.md)、[來源／license入口](https://thedatumorg.github.io/TSB-AD/)。本輪只確認此入口，沒有完成逐原來源license或sample身份驗收。

**資料gate：DATA_NOT_IDENTIFIABLE_FROM_CURRENT_METADATA。** dev8／normal-cal8／confirm24及兩domain尚未建立；一個normal-mode artifact或8個normal groups不保證199個有效單位。每支路α=.005的rank粒度至少需199個合適單位，selected-I還需取得規則下的null。重疊windows／同設備points不補足可交換性；若分scale/state，需按各自alpha重算。現在是**CALIBRATION_INSUFFICIENT_FOR_AUTHORIZATION**（證據不足），不是已證明來源永遠不夠。

## 3. Acquisition究竟增加什麼、成本差在哪裡

| Context action | 真正尚未取得／計算的內容 | 與cheap full-scan的差異 | 現在的證據 |
|---|---|---|---|
| 同一已在RAM的residual做sum／CUSUM或固定兩尺度scan | 只是未計算的統計，沒有新增感測資訊 | prefix／rolling implementation可能以O(N)完成；policy、retrieval和selection calibration反而增加成本 | 無量測；不能用≤20% query聲稱省資源；這是C3強baseline |
| 非線性context descriptor／獨立encoder | 未算過的descriptor，可能有實際計算成本 | 需算每次fit、encode、memory與批次效應；不能先全算再把未選中的費用刪掉 | 本提案尚未指定一個經核實確實昂貴且有增量的descriptor；不准為使C1合理而臨時換大模型 |
| 遠端高解析歷史fetch／新增sensor | 未到手的bytes或實體觀測 | 可能有IO／感測成本，但還受可用時點、服務端cache、喚醒與傳輸限制 | 未指定source／API／成本；目前不是本研究已有能力，不能主張sensor節能 |

對同硬體、同causal資料、同support／deadline，定義共用成本`C0=read+L`：

`C_full = C0 + setup_full + calibration_full + scan_all`

`C_C1 = C0 + policy_fit_amortized + policy_per_step + retrieval + selected_descriptors + calibration_selected + watchdog + extra_IO`

只有後式額外總成本小於前式，且告警效益／相對實際FP成本NI通過，才有active價值；不能把`query_ratio<1`替代這個比較。兩式均報冷啟動／steady-state wall、CPU time、RSS、bytes及p95 latency；離線完整cache的建構與訓練／calibration費用單列並攤提，不能隱藏。對相同統計才可重用prefix優化；不能用sum的快複雜度冒稱median／encoder也同樣快。

目前沒有可報的秒數差或節省百分比。若未來另授權的新dev／乾淨normal比較發現always-on scan在相同deadline下效果非劣且成本同等或更低，**ACTIVE_ACQUISITION_VALUE_NOT_ESTABLISHED → C1停止**；採用C3簡單方法，不加policy救題。單純full-I偵測效果差也不是所有selective policy的效用上界證明。

## 4. 三類比較：policy競爭、條件null與非部署參考

| 類別 | 允許看什麼／如何設預算 | 必報／可主張什麼 |
|---|---|---|
| P：可部署fixed／random／uncertainty-only／C1 | 各自已付費state、同預封存cap／deadline／單位成本；各自自主選query，不讀C1實現動作。Random seeds預封存全數報 | 每source實際count／scale mix／support／成本／延遲及告警效用。這才是政策競爭；同cap不等於同實耗 |
| N：C1 action-type／count／support-matched replay null | 可條件化C1已實現的動作摘要，只在evaluation隔離區使用，匹配不讀test labels；不能將摘要回流P | 檢查在相同已實現取得結構下，選址／admission是否有額外資訊；不是獨立可部署policy，不直接宣稱政策因果效果；匹配不了即NOT_COMPARABLE |
| U：always-on full scan／full context；dev label-aware oracle | 前者可部署但全成本照記，不能先稱成本高；後者僅dev，標明oracle可行集合與GT存取 | full scan是強成本競爭者；oracle只是可行性參考。不可用oracle結果取代P的告警成本比較或方法GO |

預先在dev選有限budget網格並封存，各policy各自校準，之後報**實測成本—效用frontier**與其FP約束。只有存在共同實測成本區域才談等成本比較；沒有重合就報不可比較，不事後補query、填cache、重調confirm threshold或任意插值製造等成本。N類同count不表示同wall，因descriptor、batch與fetch成本可不同。原草案的L-only全alpha對照、short-event NI、個別regime FPR、incident/day及觀測delay仍必要；nominal alpha相同不替代相對實際FP成本NI。

## 5. 窄novelty matrix

| 方法 | 決策state | 是否保留原point告警 | 成本種類 | reward／觸發 | label需求與公平對照 |
|---|---|---|---|---|---|
| C1（未實作） | 已付費local歷史與context action | 設計為保留同tau_P支路；不保證L-only全alpha召回 | 真正新增descriptor／IO；目前未建立 | dev新增incident效用−FP−成本，小policy | 新dev事件labels＋正常calibration；P類自主policy、C3及N類分開 |
| [#20 H5](https://github.com/kuo1234/time-series-research-discovery/blob/7a34c33b581d6bf7a66f7eac32ffd15449b60011/research/vlm4ts_o1_temporal_scale/h5/H5_METHOD_CANDIDATES.md) | coarse evidence、已付費anchors、8+2 new/requery | 保留coarse，不等於保留fine-point支路 | fine-view／memory編碼 | d·e／coarse mass surrogate，非已校準VoI | policy規則不以新label訓練；品質評估需GT，已有G3/G3m與admission placebo；不能改名為C1 |
| [Sensors2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13517865/) | cheap screen風險／margin／prototype drift、watchdog | cheap alarm須confirm後才是最終warning，非本C1的point bypass | 實體高資訊sensor；另列模型化cost與telemetry | 規則式screen→confirm，非新incident-utility小policy | source分類labels／可選few-shot commissioning；always-full、static-risk與transfer條件。不是已量到sensor-rail節能 |
| [AnomaMind v1](https://arxiv.org/html/2602.13807v1) | coarse-to-fine工具evidence及多輪推理 | 本輪相關方法段未見相同point-bypass保護契約；非聲稱不存在 | LLM／工具／特徵建構 | learned anomaly decision；含FP等reward | supervised workflow／RL feedback；需與其任務／backbone／工具成本對齊，不能跨論文表格數字直接競爭 |
| 普通selective scan（基準族） | cheap trigger與causal rolling state | 可加相同bypass，這不是C1獨有能力 | 已觀測值上的scan CPU | 固定periodic／residual／uncertainty trigger | normal calibration；部分trigger可無異常labels。與C1同L/I／cap／delay；不依C1動作補齊 |

**差異可定義問題，未建立novelty。** 「額外看context」「保留雙支路」各自都不足；只有C1的估值／選擇在P類強對照、C3及N類診斷之外有獨立增量，才可能是局部方法改進。[AFA評估研究](https://www.jmlr.org/papers/v26/23-1635.html)已有policy evaluation的識別假設；本提案不因做replay就自動得到因果VoI。

## 6. 不讀test labels的CI精度規劃

24 groups及20短／20長events不是power結論。令每獨立source的paired recall差為`d`；近似規劃為`CI half-width≈1.96*s_d/sqrt(n)`。不取test標籤或舊#20／#27估`s_d`，只列假設敏感度：n=24時，若`s_d=.1/.2/.3`，半寬約`.04/.08/.12`；Δ=.05未必可辨。雙側5%、80%power的常態近似`n≈(1.96+.84)^2*s_d^2/.05^2`約需32／126／283 groups。這是代數規劃，不是模擬、bootstrap量測或保證；群聚／稀疏事件／分domain可能更差，short-event NI .02通常更苛刻。

真正評估前，只能以另授權dev估group variance、缺事件比例及normal exposure，再封存最低精度／樣本量；test標籤不得用來選數量、policy或重配split。有限樣本無法支撐CI時標INCONCLUSIVE，不能增加同record windows、random seeds或bootstrap次數假造獨立資訊。

## 7. GO／NO_GO與下一步

| Gate | GO需具備的證據 | 本次判定 |
|---|---|---|
| A：來源／GT／分組 | 新且許可清楚的source manifest；精確interval與benign-mode標註可行；無洩漏split及精度計畫 | **NO_GO：DATA_NOT_IDENTIFIABLE_FROM_CURRENT_METADATA**；實際labels未讀，freshness與獨立group未證 |
| A-cal：選後null | 每支路／所需stratum有效單位量與假設，selected-I同policy校準 | **NO_GO：CALIBRATION_INSUFFICIENT_FOR_AUTHORIZATION**；已建立下界0，不是實際樣本數0 |
| B：比較可辨識 | P／N／U隔離、自主paid state、同cap與實際成本／FP frontier完整計價 | **設計定義已補齊；可比性未實驗驗證** |
| C：取得價值 | 指定真正未取得descriptor，扣完policy／fit／calibration／watchdog等仍可能勝always-on scan | **NO_GO：ACTIVE_ACQUISITION_VALUE_NOT_ESTABLISHED**；無新增sensor資料或成本量測 |
| N：novelty | 超越H5／普通selective scan的獨立、可重現決策增量 | **NOVELTY_UNRESOLVED**，不是目前啟動policy開發的理由 |

**現在不進入小型dev／CPU實驗，C1開發停止。** 最多2週／16–24人時是未來資料gate的上限，不是必須花滿，也不是已花工時或已確認的論文deadline。本輪metadata證據已足以判現在不GO。若日後另有去標註source manifest與明確權限，優先另審一次C3 always-on scan／CPU成本與精度可行性檢查；只有A、A-cal可滿足且C3留下真正昂貴context瓶頸，才重新討論C1。若取得可信mode／maintenance metadata，C2可優先於C1。這不是授權該下一步，沒有自動轉跑C3或重啟舊STOP。
