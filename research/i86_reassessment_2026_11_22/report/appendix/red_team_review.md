# Issue #86 決策草稿紅隊審查（red_team_review.md）

- 審查對象：`DRAFT_DECISION.md`（v40c77f97）、`EA_RESULT.md`（v0a6afa67）、封存提交 `774bae6`（分支 `research/i86-reassessment-2026-11-22`；`evalart/` 的 protocol 與 code 在 head `f4557ee` 與封存版逐位元相同，已以 SEAL.sha256 核對）。
- 角色與限制：只讀。未 push／留言／改任何東西；未提交運算；**未計算任何新的標籤型指標**。下文所有標籤型數字都是作者已提交的 `run/ea_stats.json`、`QB_RESULT.md`、`qb_stats.json`、證據表中的逐字值。我自己只算了「不含標籤分數」的量：series 長度 T、`win`（`find_length_rank`，只看數值）、事件窗長度 L 的中位數、由 T 推得的 NAB 合併容忍度，以及它們的計數。
- 獨立性聲明：本審查者與前面的鑑識／探索／先例子任務屬同一 agent 家族；鑑識備忘 §6 已指出「同一作者鏈自審」是此 repo 的結構性弱點，本審查無法補上這一點。

引用縮寫：`[EA-P]`=`evalart/EA_PROTOCOL.md`@774bae6；`[EA-eval]`／`[EA-stats]`=`evalart/code/ea_eval.py`／`ea_stats.py`@774bae6；`[EA-json]`=`evalart/run/ea_stats.json`@f4557ee；`[EA-ps]`／`[EA-pe]`=`evalart/run/ea_per_series_FULL.csv`／`ea_per_event_FULL.csv`@f4557ee；`[qb_common]`=`evalart/code/qb_common.py`@774bae6；`[mm_score]`=main@ce7dcf7 `research/vlm4ts_o1_temporal_scale/paper11_ma_p0/mm_score.py`；`[QB]`=PR#83@af4bfd85 `research/qb_numeric_baseline_2026_11_21/QB_RESULT.md`＋`result/qb_stats.json`；`[RD]`=main@ce7dcf7 `research/paper/REVIEW_DECISION.md`；`[I52]`=Issue #52 comment 6606644128；`[EV:行號]`=`evidence_all.csv` 的 row_id；`[PA]`／`[DM]`／`[FL]`=先例／探索／鑑識備忘；`[NAB-lab]`=numenta/NAB `nab/labeler.py`（外部原始碼，2026-11-23 以 GitHub API 讀取）；`[TSB-VUS]`=TheDatumOrg/TSB-AD `TSB_AD/evaluation/basic_metrics.py`（外部，同法讀取）。標「UNVERIFIED」＝我沒有打開一手來源或只讀到二手轉述。

---

## 0. 一頁結論

**裁決：ACCEPT_WITH_CHANGES。** 草稿的前三點（停止 ViT4TS 方法改造；不把「轉向原生 TSAD」當新方法主線；把問題改寫成分析型）我接受。**草稿的「研究排序」（C1 為主、以唯一乾淨來源做單一確認）我否決並要求改寫**；第 4、5 點的措辭要降級。

會改變決策的五件事：

1. **C1 目前的規格無法產生決策（FATAL，針對「C1 為主」）。** GO／NO-GO 門檻（−0.01／+0.02、多臂 × 多指標家族 × 多族群的連言）比現有資料能達到的 CI 半寬（EA-0：±0.067；Q-B：±0.062；E-ENC 家族群集 CI 寬 0.29）窄約 3–7 倍。這和 Q-B 的事前規則「兩邊都沒觸發」是同一結構（[DM] §5）。而兩個可達的結果（原生臂持平；灰區）最後寫出來的論文與 C2 路線相同，只有幾乎不可達的 GO 分支會改變論文。資訊價值很低。
2. **owner 的標準下，OEWK 已經足夠，C1 不是論文所需（FATAL，針對「C1 為主」與「乾淨來源用途」）。** [I52] 的標準是「相對原 ViT4TS 的可量測、可重現改進」，新穎算子不是前提，已知方法的有出處改造可接受；同一則留言也要求對照「matched simple alternatives」——這是**必要的輕量控制**，不是一條研究主線。[RD] §3 已判定敘事 A（OEWK 記憶聚合＋範圍化主張＋失敗分析）`GO_WITH_SCOPED_CLAIMS`。草稿把唯一的乾淨來源預留給「CLIP vs 原生」確認，卻沒有留給論文真正使用的主張（OEWK−M0）。
3. **「同一 OEWK 頭、只換表徵」在現有程式碼中不成立（MAJOR）。** CLIP 的每參考窗口候選池是 225 個 token（15×15，含垂直位置），數值臂是 15／13／1（見 §2 #3）。不補「候選池匹配」的數值臂，C1 的歸因結論無效。
4. **EA-0 的措辭被讀得比證據強（MAJOR）。** 事前規則在結構上幾乎只能輸出 INCONCLUSIVE；±8 核心比 NAB 自己的標註合併容忍度（T/100）窄 1.4–20 倍；`VUS_core` 實際上不是 ±8；三個核心指標對 INC−A16_RAW 給出不同答案（−0.007／−0.061／+0.008）。能留下來的是「NAB 的 INC 優勢對標註慣例不具不變性」，不是「INC 與局部數值 kNN 不分高下」。
5. **草稿第 5 點引用的三條描述性證據，比較對象都是弱的數值基線，且都不是 OEWK（MAJOR）。** 它們不構成「停止為時過早」的證據，也不構成 C1 的前提（§2 #9）。

最便宜的決定性做法見 §3：先做**零運算**的公開表 join，再做**三個 CPU 新臂**（候選池匹配的 A16、窗口統計 kNN、固定寬度 running-max 後處理），資料限於已存向量，不花乾淨來源。

---

## 1. EVAL-ART-0 審查

### 1.1 文件與程式碼是否一致（已逐項對照）

| 項目 | 文件說法 | 程式碼／產物 | 結果 |
|---|---|---|---|
| 封存完整性 | `774bae6` 封存後才算核心指標 | `SEAL.sha256` 對 12 個檔全部 OK，`run_stdout.log` 有 12 行 `OK`；claim `2026-11-23T01:35:57Z` 晚於封存提交 `01:34:39Z`；protocol 與 code 在 `f4557ee` 與封存版相同 | ✓ |
| 技術閘門 | 16 臂 × 64 序列、最大差 1.1e-16 | `run/ea_parity_FULL.json`：`pass=true`、series=65、16 臂、各 n=64，最大差 1.11e-16 | ✓ |
| clean 判定 | `\|L−rule\|≤2` 且不觸邊，`a=⌊(s+e)/2⌋` | `ea_eval.py::metrics`：`RULE_TOL=2`、`clean`、`all_clean`、`a=(s0+e0)//2` | ✓ |
| 核心標籤 | `[a−8,a+8]` | `H=8`，`core[max(0,a-H):a+H+1]=1` | ✓ |
| 嚴格／遮罩 AP | 遮罩排除窗內非核心 | `keep=~((lab==1)&(core==0))` | ✓ |
| `evt_core` 的「正常點」 | 原窗口 ±8 擴張外 | `normal=(dilate(lab,8)==0)`、`sn=sort(v[normal])` | ✓ |
| 判定規則 | §5 三個 X* 全 SURVIVES 且 evt 非劣 → SURVIVES_CORE；≥2 個 VANISHES/REVERSES → LABEL_WIDTH_DEPENDENT | `ea_stats.py` 逐行相同；`MARGIN=-0.02`；`L98=1-0.05/3` | ✓ |
| Part B | 3 個 `MA240_X`，`uniform_filter1d(size=240, mode="nearest")` | `ea_eval.py::one` 相同；label 用 95% CI | ✓ |
| EA_RESULT 表格數值 | — | §1.1、§1.2、§2 的數值與 `ea_stats.json` 一致（我逐格比對） | ✓ |
| 「INC 在 **16 臂**中的排名」 | 16 臂 | `ea_stats.py` 的 `arms=sorted(Lc.arm.unique())` 含三個 `MA240_*` 臂，實際是 **19 臂**排名；INC 的名次在 19 臂與 16 臂下相同（VUS 2、核心 4、AP 2、嚴格 5、遮罩 2） | 描述不精確，結論不變（MINOR） |
| 嚴格核心 AP 的 CI | EA_RESULT §1.2 寫 `−0.061 [−0.099, −0.025]` | 該區間是 **95%** CI；與本節 VUS 同列使用的 98.33% CI 是 `[−0.107, −0.017]`（仍排除 0） | 未標 CI 水準（MINOR） |
| 「DIFF／CHRONOS 是連續分數」（EA-P §6） | 不受平手規則影響 | DIFF=\|Δx\|（整序列 min-max 後），對整數計數序列（Tweets）可能有大量平手；**UNVERIFIED**（我沒有開資料） | 假設未驗證（MINOR） |
| B240_RAW 的 † | 視為平手重的臂 | `qb_common.lineB`：stumpy 逐點輸出，只有兩端各 m//2 點填 `P.min()`；沒有 tie 稽核證據支持 B240 是平手重 | † 標記缺乏依據（MINOR） |

結論：**文件與封存程式碼一致，沒有發現執行偏離。**問題在設計與詮釋，不在實作。

### 1.2 技術反對意見（逐項；「方向」＝對草稿結論偏向哪一邊）

**E1 · 「窗口中心」假設（MAJOR）**
- 構造事實成立：`applyWindows` 以標註時間戳為中心，`windowLength=int(windowSize*length/len(anomalies))`（[NAB-lab]；NAB 論文的描述與此一致，我只核對到網路搜尋片段）。所以「NAB 的長事件是 labeler 寬窗」是**與 EA-0 結果無關、可由原始碼獨立驗證**的事實。
- 但「中心＝真實異常位置」不成立：人工標註檔先用 `bucket(rawTimes, buffer)` 把相距 ≤ `buffer` 的標註歸為同一異常，`buffer = len(data)×windowSize/10` 個點 ≈ **T/100**；再由 `merge` 取 `max(bucket, key=bucket.count)`（眾數，**平手取最早**）。也就是說，標註時間戳的容忍度本來就是 T/100 個點，且在標註者不一致時偏早。對 20 條全 clean 序列中的 17 條非人工合成序列，T/100 為 11.3–159 點（中位數 40.3），是 ±8 的 **1.4–19.9 倍**（我由 `[EA-ps]` 的 T 計算）。另外 3 條 `NAB_Art` 是 `artificial*`，其標註走 `knownLabels` 路徑（known-cause，非 bucket），但這三條是延伸型異常（flatmiddle、increase_spike_density 等），單一時間戳的 ±8 不涵蓋異常本體（異常範圍 **UNVERIFIED**，我沒有開這三條資料）。
- 方向：對定位較粗的臂不利。`[EA-json]` 的 `partA_peak`：INC 的 peak-to-center 中位數 10.5、A16_RAW 6.0、RAW_APk3_ovl 5.5。所以 `INC−A16_RAW` 在 ±8 核心下**被往下偏**；「優勢消失」不能讀成「沒有優勢」。

**E2 · ±8 寬度（MAJOR）**
- 事前固定、不做敏感度（[EA-P] §6）是為了避免分叉，但代價是只有兩個端點：整窗（`VUS` 窗口標籤）與 ±8 核心。兩端之間的內插完全未知，而 ±8（17 點）正好是一個 token 欄寬（16 點），INC 與 A16 的量化誤差與核心同量級。
- 窗口／核心比因家族而異：clean 事件窗長中位數 Art 403、Tweets 397、AWS 201、Traffic 83、AdEx 51（`[EA-pe]`）；核心 17 點只是 Art／Tweets 窗的 4%，卻是 AdEx 窗的 33%。單一核心寬度對各家族的意義不同。
- 方向：與 E1 同向（偏向尖峰臂）。

**E3 · VUS 緩衝（MAJOR）**
- `generate_curve` 把 `win` 傳給 `RangeAUC_volume_opt(windowSize=win)`：緩衝長度 ℓ 掃 0…win，每個 ℓ 將標籤向兩側延伸 ℓ//2（`extend_postive_range`／`sequencing`）。所以 `VUS_core` 的最大延伸是 ±win//2，平均約 ±win/4；延伸的標籤權重是 `sqrt(1−d/ℓ)` 的軟標籤（[TSB-VUS]：`generate_curve(version='opt')` → `RangeAUC_volume_opt(windowSize=win)`，`window_3d=arange(0,win+1)`，`sequencing` 以 `window//2` 延伸；我已打開這三個函式，未執行）。
- 本批 20 條序列的 `win`（`find_length_rank`，只看數值）從 6 到 288；**13/20 條的 `win//2 > 8`**；Art 三條為 144／144／50；AWS 八條中 5 條只有 3–5。因此 `VUS_core` 的「核心」在 65% 序列上比 ±8 寬，在其餘序列上接近嚴格，**容忍度由週期估計決定，與標註不確定度無關，且跨家族異質**。EA_RESULT §3 承認「仍有 `win` 點緩衝」，但沒有量化，§1.2 仍把 `VUS_core` 當作主要證據。
- 方向：對寬覆蓋臂有利（與 E1／E2 相反）。三者方向相反，所以**不能用任何單一核心數字下結論**；只能說非不變。

**E4 · 嚴格 vs 遮罩 AP（MAJOR）**
- INC−A16_RAW 在三個核心指標上答案不同：`VUS_core` −0.007 [−0.079, +0.054]、嚴格 `AP_core` −0.061（98.33% [−0.107, −0.017]）、遮罩 `AP_core_masked` +0.008 [−0.063, +0.086]；`evt_core` +0.012 [−0.016, +0.051]；`HIT16` −0.021 [−0.094, +0.070]（皆 `[EA-json]`）。
- 嚴格 AP 把窗內非核心點當負類，對持續性異常（位準位移之後的段落）的覆蓋是懲罰，偏向尖峰臂；遮罩版不懲罰也不獎勵覆蓋。所以「不分高下」只在 `VUS_core`、遮罩 AP、`evt_core` 三者成立；嚴格 AP 與 peak-to-center 都偏 A16。草稿第 4 點與 EA_RESULT §1.2 的第 2 條只引用前者。

**E5 · 家族等權與 3 條序列的家族（MAJOR）**
- 20 條序列：AWS 8，Art／AdEx／Traffic／Tweets 各 3。家族等權使 Art 的 3 條合成序列握 20% 權重，而 Art 恰是 E1（known-cause 標註、延伸型異常）與 E3（win=288／288／100）最不適用核心的家族；Q-B 中 `FP−A16_RAW` 在 Art 為 +0.314（n=3，95% CI [+0.072, +0.779]，`qb_stats.json`），是七個家族中最大的。
- 層內 bootstrap 只在 3 條上重抽（每層至多 27 種重抽），已知會低估變異，所以 `[−0.079, +0.054]` 比表面上更不可靠；`VANISHES`／`SURVIVES` 的判定在兩個方向上都脆弱。
- 沒有 leave-one-family-out。`INC−A16_RAW` 的序列正負比 9/11（核心）、14/6（窗口）說明不是單一序列驅動，但家族層級未知。

**E6 · 平手重的臂（MINOR，但影響「寬窗產物」的讀法）**
- A240_RAW 的分數中位數 98.3% 平手、MIX 19.5%、A16 0.8%（取自 [DM] §3 對 PR#85 GATE0_AUDIT §3 的引述，**我未打開該檔，二手**）。`argmax` 取首索引，只影響 `HIT16`／定位；VUS／AP 的門檻處理本身是 tie-aware。
- 更重要的是 A240 的 60 點區塊分辨率大於 17 點核心，嚴格核心下必然受罰。所以「A240 在核心崩落」同時是「寬窗產物」與「解析度產物」，**無法分開**。EA_RESULT §1.2 第 1 條的「完全是寬窗產物」因此過強。
- 補充（讀 Q-B 已提交數字，不是新檢定）：Q-B §2.3 寫 A240_RAW 只在 NAB_Art（INC−A240 −0.217）與 NAB_Tweets（−0.286）勝過 INC，其餘五家族落後（含 MSL、SMAP）。這兩個家族正是 clean 事件窗最長的（403／397 點），與「寬窗」假說方向一致；但 A240 的平手本來就只出現在這兩個 NAB 家族，不是整體現象。

**E7 · 「看過 Q-B 之後重評既有臂」本身是分叉路徑嗎？（MAJOR；部分是）**
- 這 65 條 DEV 已經用在 E-READ（TARGET／HOLD 非盲，[FL] §4 第 18 點）、Q-B、Q-BF，EA-0 是第四次使用。EA-0 的假說是看了 Q-B 的逐家族表（Art／Tweets 為 A240 勝）之後才產生的；核心寬度 ±8、三種 AP、`HIT16`、`evt_core` 是在知道所有臂的窗口指標之後設計的。
- 封存＋一次執行保護了 EA-0 **內部**，沒保護整條鏈。「讓標頭效應消失的壓力測試」與「讓效應變大的壓力測試」在 forking 上對稱；任何效應都能找到某個慣例讓它縮小。可能的慣例有 onset-only、前半窗（NAB 獎勵早偵測）、±T/100、質心…，EA-0 只跑了一個。
- 可辯護的用法：把 EA-0 當成**脆弱性的存在證明**（NAB 的 INC−A16 優勢對標註慣例不具不變性），而不是「真實時間戳下的表現」估計。另一方面，NAB 窗是構造物這件事有獨立來源（[NAB-lab]、PA §1「標籤慣例」），不依賴 EA-0。
- 草稿的 C2 若把 EA-0 寫成章節，應連同所有被考慮但未跑的慣例一起揭露。

**E8 · 事前的 `INCONCLUSIVE` 被過度解讀（MAJOR）**
- 該規則在封存前就幾乎只能輸出 INCONCLUSIVE：
  - `SURVIVES_CORE` 要求 INC−DIFF 與 INC−CHRONOS 的 `evt_core` 98.33% 下界 > −0.02；但 Q-B（2026-11-21，早於封存）已有 EVT INC−DIFF −0.014 [−0.024, −0.007]（95%，64 條有標籤序列，[QB] §2.2），下界已在 −0.02 之下；DIFF／CHRONOS 的 EVT 接近天花板（~0.97）。
  - `LABEL_WIDTH_DEPENDENT` 要求三個 X* 中至少兩個在核心下 VANISHES；但 DIFF／CHRONOS 的窗口 VUS 差距是 +0.387／+0.368，不可能在核心下消失（核心仍是 +0.372／+0.341）。
  - 所以該標籤沒有證據內容；EA_RESULT §1.1 說「是因為事前把兩種性質不同的對比臂放在同一族」是事後合理化，只講對了一半，沒有提 evt 閘門本來就不可達。
- EA_RESULT §1.2–§1.3 把描述性型態當成發現：「INC 相對局部數值 kNN 的 NAB 優勢，在真實時間戳附近消失」、「A240_RAW …完全是寬窗產物」、「Q-B 的 `VISION_INCREMENT` 在 NAB 部分依賴寬標註窗」。協定 §6 自己寫了 `LABEL_WIDTH_DEPENDENT` 的解讀邊界，而該標籤並未出現。
- 另有一處子集不一致：§1.3 把 Q-B 的 NAB 等權 `FP−A16_RAW` +0.141 [+0.052, +0.240]（全部 23 條 NAB）與 20 條子集的核心值並列。同一 20 條上的窗口版是 `INC−A16 +0.163` 減 `INC−FP +0.052` ≈ +0.111（兩個點估計相減，無 CI），不是 +0.141。

### 1.3 EA_RESULT 哪些主張存活

| 主張（位置） | 判定 | 說明 |
|---|---|---|
| 技術閘門通過、max diff 1.1e-16（標題） | **存活** | 已驗證（§1.1） |
| 20/23 序列、48/55 事件 clean、家族計數（標題、§3） | **存活** | `partA_population` 一致 |
| 事前標籤：Part A `INCONCLUSIVE`；Part B 三個 `NOT_MATCHED`（標題） | **存活（但資訊量近零）** | 與程式輸出一致；Part A 標籤見 E8 |
| §1.1 表格全部數值 | **存活** | 逐格與 JSON 一致 |
| §1.2 臂平均表 | **存活（數值）** | 一致；「16 臂排名」見 §1.1；名次差在 0.02 內，不構成證據 |
| INC 相對 DIFF／Chronos 的優勢在核心下仍在（§1.2 第 3 條；草稿第 4 點） | **存活（限覆蓋型指標）** | VUS_core +0.372／+0.341、嚴格 AP_core +0.305／+0.287、遮罩 +0.455／+0.436，CI 皆排除 0；但 `evt_core` INC 略差（−0.015／−0.014），原因「誤報少」是解釋，未檢驗 |
| A240_RAW 在 NAB 的 VUS 追平依賴寬窗（§1.2 第 1 條） | **方向存活，「完全」不存活** | VUS_core INC−A240 +0.209 [+0.109, +0.309]、嚴格 AP_core +0.296；但遮罩 AP +0.159 [−0.042, +0.338] 含 0；且與解析度不可分（E6）；僅 NAB、未涵蓋 NASA |
| INC 與局部數值 kNN 在核心「不分高下」（§1.2 第 2 條；草稿第 4 點） | **以非不變性形式存活，以等價形式不存活** | 窗口 +0.163 → 核心 −0.007，但 CI 半寬 ≈0.067（遠寬於 δ=0.02，不構成等價）；嚴格 AP 為 INC 較差；±8 偏向 A16（E1／E2）；VUS 緩衝方向相反（E3） |
| INC 在 16 臂中名次下降（§1.2 第 4 條） | **不構成證據** | 差距在噪音內 |
| Q-B `VISION_INCREMENT` 在 NAB 部分依賴寬標註窗（§1.3） | **縮窄後存活** | 僅適用於「20 條 clean NAB、FP 對 A16_RAW、單一 ±8 慣例」；「對標註慣例敏感」可以，「依賴」過強 |
| NASA 的 `FP−A16_RAW` +0.126 未受挑戰（§1.3、草稿第 4 點） | **未檢驗，不是被確認** | SMAP 27 條 +0.184 [+0.100, +0.273]、MSL 14 條 +0.068 [−0.049, +0.184]（`qb_stats.json`）；NASA 標註也是區段且有 Wu & Keogh 的過寬批評（[PA] §1，未重讀原文）；SMAP 有 45% 常數子序列（[QB] §2.5），對數值臂的影響未檢驗 |
| A240_RAW 追平不應再被當成「數值可取代視覺」的線索（§1.3） | **過度概括** | A240 只在 NAB 的兩個家族追平，NASA 上 INC 領先；該線索在 NAB 以外本來就不成立 |
| Part B：平滑無法複製 INC，覆蓋「不是事後平滑可以取得」（§2） | **窄存活** | 只測了一個運算子（寬度 240 的 boxcar 均值），平均會稀釋尖峰、EVT 大降是預期結果；running-max／膨脹、多寬度、max-pool 都沒測（[DM] §3 Q1 的 CE2 就是 running-max 寬度 60）。「不是事後平滑」這句沒有證據支持 |
| 限制段（§3） | **缺三項** | 應補：標註合併容忍度 T/100、`VUS_core` 緩衝的家族異質、3 條家族的 bootstrap 與無 LOFO |

### 1.4 EA-0 數據中被忽略、但對草稿很重要的一組數字

`[EA-json]` 的描述臂 FIXED（= ViT4TS 修正版，M0 記憶）給出 **INC（OEWK）相對 ViT4TS 本身**的核心表現：

| 指標（20 條 NAB，98.33% CI） | INC−FIXED（窗口標籤） | INC−FIXED（核心） |
|---|---|---|
| VUS | +0.139 [+0.065, +0.209] | +0.057 [+0.001, +0.119] |
| AP（窗口／嚴格核心） | +0.135 [+0.067, +0.204] | +0.013 [−0.021, +0.049] |
| 遮罩核心 AP | — | +0.096 [+0.024, +0.178] |
| `evt_core` | — | +0.013 [−0.009, +0.039] |

也就是說，**OEWK 對 ViT4TS 的改進在 NAB 上同樣對標註慣例敏感**（VUS 縮到約 41%，嚴格 AP 近乎消失）。這直接關係到 owner 標準（§4），而草稿與 EA_RESULT 都只把 EA-0 用在「視覺 vs 數值」，沒有用在「OEWK vs ViT4TS」。它不推翻 OEWK 的主張（UCR、TELCO、paper-11 的 NASA 部分不經過 NAB 慣例），但 **NAB 不能再當作 OEWK 增益的承重證據**，paper-11 的 NAB +0.1085 要註明。

---

## 2. 整體決策：反對意見（FATAL／MAJOR／MINOR）

| # | 標籤 | 反對意見（一行） | 改變什麼 |
|---|---|---|---|
| 1 | **FATAL**（針對「C1 為主」） | C1 的門檻不可達、灰區無動作、兩個可達結果都收斂到同一篇論文 | C1 降級為輕量控制 |
| 2 | **FATAL**（針對「C1 為主」與乾淨來源用途） | owner 標準下 OEWK 已足夠；乾淨來源應留給論文真正使用的主張 | 重排序、改寫乾淨來源政策 |
| 3 | MAJOR | 容量／候選池差異：CLIP 225 個位置 vs 數值 15／13／1 | C1 必須加候選池匹配臂 |
| 4 | MAJOR | 時間支持與脈絡：token 帶整窗自注意力；各 TSFM 的支持與預訓練不同 | 刪 TSFM 臂；歸因語言降級 |
| 5 | MAJOR | 轉導 vs 因果：渲染本身整序列 detrend＋min-max，「past-only」軸不是因果 | 刪該軸或改為附錄 |
| 6 | MAJOR | 來源／事件長度／標註慣例混淆；「標註慣例」軸只在 NAB 可操作 | 縮窄 C2 的宣稱範圍 |
| 7 | MAJOR | 曝光與無獨立確認；DEV 65 條已用四次；唯一乾淨來源功效極低 | 所有 C1 結果標 EXPL |
| 8 | MAJOR | 先例碰撞：C1 的數值臂就是先例；TSFM 臂與 TimeRep／THEMIS 碰撞；外部錨點預測 NO-GO | C1 只是「更多消融」；改以 matched-alternatives 控制出現 |
| 9 | MAJOR | 草稿第 5 點的三條證據比較對象弱、都不是 OEWK | 第 5 點降級，不支持「停止過早」 |
| 10 | MAJOR | EA-0 的詮釋過強（§1.2 E1–E8） | 第 4 點改寫 |
| 11 | MINOR | 「所有改造都已被關閉」過度宣稱；鑑識備忘列出多個未被否證的假說 | 措辭 |
| 12 | MINOR | 「153 條 0 條來源獨立」依評分標準而定；TELCO 的外部 12/12 是最接近的 OEWK 外部重現 | 如實報告並加註 |

### #1 · C1 的決策邏輯（FATAL）
- 草稿 C1 的規則：任一原生表徵在 ≥2 個指標家族對 CLIP 的 CI 下界 ≥ −0.01 → 停止；CLIP 在 ≥2 家族、≥2 個非 NAB 族群對**所有**原生表徵下界 > +0.02 → 才花乾淨來源。
- 可達的精度：EA-0 的 98.33% CI 半寬約 0.067（INC−A16_RAW 核心 [−0.079, +0.054]）；Q-B 的 INC−A240_RAW 95% CI [−0.060, +0.063]（半寬 0.062）；E-ENC 的 C2 家族群集 CI [−0.104, +0.190]（[EV:EA-044]）。要讓下界超過 +0.02，單一對比的真實差距要 ≳ +0.08；要讓「所有臂 × ≥2 家族 × ≥2 族群」同時成立，在真實差距 +0.05 的情況下通過機率接近 0。要讓 NO-GO 的「下界 ≥ −0.01」成立，原生臂要領先 ≳ +0.05。
- 所以最可能的結果是灰區；草稿沒有說灰區怎麼辦。[DM] §5 對 Q-B 的描述正是這個狀況（「兩邊都沒有被觸發」），C1 重複了同一結構。
- 即使能判，兩條可達的分支（原生持平／灰區）都寫成「論文＝記憶協定＋評估條件分析」，也就是草稿的 C2。只有幾乎不可達的 GO 分支會改變論文。**資訊價值低。**
- 修正：先用已存逐序列 CSV 做設計算術（每個對比的可達 CI 半寬），再決定門檻；用估計式報告，並事前寫明灰區的動作（見 §3.2）。

### #2 · owner 標準與乾淨來源（FATAL，針對排序）
- [I52]（2026-11-03，已打開）：目標是「相對原 VLM4TS/ViT4TS 的可量測、可重現改進」；不需要新算子；已知方法適配可接受；對照要有 matched simple alternatives；單一確實改進的設定可以支持後續研究，但要揭露退步與失敗模式。
- OEWK 對 ViT4TS 的證據：UCR（封存、讀標籤前）OEWK−M0 +0.2901 [+0.2177, +0.3650]，73/6/3；TELCO（外部單業者）APk3_ovl−A0 +0.2874 [+0.2159, +0.3581]，12/12（[EV:EB-034]，次要結果）；paper-11 OEWK−FIXED +0.0681 [+0.0475, +0.0902]，其中 NAB +0.1085、NASA +0.1017、Yahoo +0.0007（[EV:EB-077]，探索性）；WSD +0.0203 [−0.032, +0.076] 不確定（[EV:EB-007]）。[RD] §3 已給 `REFRAME → GO_WITH_SCOPED_CLAIMS`，並寫明「不做新模型、不做新實驗」即可寫完敘事 A。（[RD] 早於 Q-B／Q-BF／EA-0；之後的證據改變的是「視覺是否必要」的敘述，沒有改變 OEWK−M0 在 UCR／TELCO 的證據，但使 NAB 部分要加註，見 §1.4。）
- 這些不被 C1 的結果改變：OEWK−M0 的主張與 CLIP 是否勝過數值臂無關。C1 的任何結果只影響「視覺是否必要」，而這不在 owner 標準內。
- 記憶中另有一條較新的使用者門檻（`mem_43308b2a19ba`，標 stated；我沒有打開原始對話）：方法貢獻「須在明確定義的情境中顯示簡單基線不能完全取代的可重現改進」。如果論文要用這個門檻，OEWK 作為方法**不過關**（UCR 對 MP 僅 +0.0875，97.5% CI 含 0 [EV:EB-008]；Q-B 的 A240 在 VUS 追平）。**草稿必須聲明採用哪一個門檻**：採 [I52] → C1 只是輕量控制；採較嚴門檻 → 論文本來就要降為分析型，C1 也不會把它升回方法型。兩條路都不支持「C1 為主」。
- 乾淨來源（Microsoft Cloud Monitoring：60 個 CSV、9 個 domain 群集、事件長度未知、預訓練曝光無法排除 [DM] X6）功效有限。若要花，應用在論文承重的主張（OEWK−M0），並先做 9 群集的設計算術，而不是 CLIP−數值。

### #3 · 容量／參考數差異（MAJOR）
- 已驗證的程式事實：`[mm_score]::pairdist` 對每個查詢 token 取 `max_{r∈N}(cos)`（N=該尺度的 token 數；P 尺度為 225），即 `D=0.5·min_r(1−cos)`，再對參考窗口取第 k 小（`ostat` 的 `k3`）。15×15 網格包含垂直位置，查詢側同樣有 15 列，之後以 TOP25 列池化讀出。
- 數值臂：`[qb_common]::offsets`：m=16 → 15 個位置；m=60 → 13；m=240 → 1；「per-reference-window minimum over all positions」。所以每個參考窗口的候選池是 225 對 15／13／1；查詢側是 1 列對 15 列加 top-25% 池化。
- 後果：「同一 OEWK 頭，只換表徵」不成立；候選池大小、位置不變性與列池化是頭的一部分。FP 與 A16 的差異不能歸給「視覺」。Q-B 自己標了這是混淆（`confounded_unidentified`，[EV:EB-071]），[FL] §3.1 也列為未辨識。
- 一個恰好匹配的數值對照存在：16 點片段在 240 點窗內有 240−16+1 = **225** 個 stride-1 位置，與 CLIP 的 225 相同（垂直不變性不匹配，仍須寫明）。見 §3.1 的 S2（A16_S1）。
- 另一個口徑差：`RAW_APk3_ovl`（TELCO 的 +0.204 所對的臂）用的是「3 個最小值的平均」且為 16／32／48 點多尺度（`[qb_common]` 檔頭已寫明），不是 OEWK 的第 3 小；[DM] §3 Q2(2) 已指出文件間對它的描述不一致。

### #4 · 時間支持與脈絡（MAJOR）
- 最後一層 token 經整窗自注意力，每個 token 同時帶局部與窗口資訊（[QB] §2.4）；A16 只看 16 點，A240 看整窗但只有一個向量。EA-0 Part B 只用 boxcar 均值測「時間支持」。INC−FP 在窗口是 +0.052 [+0.017, +0.088]，在核心是 +0.000：L／M 尺度池化只增加窗口覆蓋，這是 INC 的「時間支持」優勢所在，也正是數值後處理可以模擬的部分。
- 草稿的 TSFM 臂各有不同的輸入長度、patch 與預訓練語料（背景知識，我沒有逐模型核實），且預訓練語料可能含 NAB／NASA 類資料（[DM] §3 Q2(4)）。TSFM 勝出無法解讀，TSFM 輸掉也可能只是這個編碼器不適合 kNN。
- 結論：每個階梯臂與 CLIP 至少在 4 個因子上不同（候選池、時間支持、預訓練、距離／正規化），C1 無法「歸因」，只能「比較」。

### #5 · 轉導 vs 因果（MAJOR）
- `[qb_common]::upstream_standardise`＝`scipy.signal.detrend`（整序列線性擬合）＋整序列 min-max；渲染器同樣如此（[FL] §4 第 1 點）。因此所有 OEWK 家族的臂（含數值臂）都使用整序列資訊與未來窗口，而 DIFF／Chronos 是因果的。
- 草稿 C1 的「past-only 記憶」軸若只限制記憶而不改前處理，就不是因果設定，不能稱為「可部署」；若要做真正的因果版，渲染需改用前綴 detrend／min-max（等於新一輪 CLIP 前向），且前 3 個窗口沒有參考（`ostat` 對空集合會 `kthvalue` 失敗，需要新的後備規則）。
- 修正：從 C1 刪除此軸，放進附錄作為限制；或在輕量版裡完全不使用「因果」字眼。

### #6 · 來源／事件長度／標註慣例（MAJOR）
- 事件長度與來源幾乎重合：POINT 層 282/282 為 Yahoo；LONG 層 121 條中 116 條為 NAB／NASA（[FL] §3.3，轉引）。NAB 的事件長度是構造物（`0.1·T/n`，E1）。本批 DEV 沒有 ≤16 點的事件（[QB] §2.1）。
- 標註慣例軸只有 NAB 可以機械式重構（有生成規則與中心）。NASA（專家區段）、SMD（`interpretation_label` 聯集代理標籤，且依標籤存在預篩，[RD] IR7）、UCR（單一事件）都沒有可替代的標註構造；在這些家族中，「標註慣例」與「家族」完全共線。草稿 C1 把「已曝光、標註非 NAB 寬窗的族群優先」當作選資料準則，但沒有任何一個家族的標註寬度分佈被查過（草稿自己計畫補 NASA 的檢查，SMD 區段長度 **UNVERIFIED**）。
- 結論：C2 的「標註慣例」只能寫成 **NAB 專屬的發現**＋對其他家族的 caveat 清單，不能寫成跨家族的分解軸。

### #7 · 曝光與無獨立確認（MAJOR）
- `evidence_all.csv` 153 列：`exposed_read_data` 94、`synthetic` 31、`same_source_holdout` 17、`external_owner_source` 11、`source_independent_confirm` **0**（我數了 value_counts）。草稿「0 條」屬實，但是依這個 rubric。
- 這 65 條 DEV 被 E-READ、Q-B、Q-BF、EA-0 重複使用；E-READ 的 HOLD 非盲。EA-0 與任何 C1 結果都只能是 `EXPL`，而且只能證偽、不能確認。
- 唯一乾淨來源的功效（#2）低於 C1 的門檻；SMD 剩 ≤5 台 machine-disjoint 且同一家族（[RD] §3.2）。
- 修正：所有 C1 輸出明寫 `EXPL`；不得出現「確認」字樣。

### #8 · 先例碰撞與「只是更多消融」（MAJOR）
- 依 [PA] §4（我沒有獨立打開 arXiv 原文，二手）：TimeRep（2509.12650，MOMENT 中間層 patch＋核心集記憶庫＋最近鄰，UCR 250）、THEMIS（2510.03911，Chronos 嵌入＋LOF）、CHARM_ZS（TSB-AD，自序列偽乾淨參照 kNN，TSB-AD-U 0.606；嵌入為專有 API，不可重現）、MMPAD（2604.02445，排除區第 k 近鄰＋移動平均，0.4399）、Syntropic WSK（std／range／max／min／mean 多尺度 kNN，使用 train prefix，混合版 0.669）。
- 意義：C1 的**數值臂本身就是先例**（MMPAD＝OEWK 的數值孿生；WSK 是公開的強基線），TSFM 臂與 TimeRep／THEMIS 碰撞。草稿已承認「只主張歸因」，這樣 C1 就是「更多消融」：新穎性是 PARTIAL/OPEN（[PA] §4 (iii)），價值在對本專案結論的有效性，不在文獻貢獻。
- 外部錨點預測 C1 的最可能結果是數值臂不輸：TSB-AD 排行榜沒有任何 ViT4TS 條目；VETime 作者自跑的 ViT4TS VUS-PR 為 NAB 25.78／YAHOO 31.63／SMAP 46.44／MSL 26.52（×100），而 Syntropic 在 TSB-AD-U eval 的 NAB 0.588／YAHOO 0.915／SMAP 0.886／MSL 0.805（[PA] §0、§1）。子集與協定不同，**不能當作對照**，只能說明先驗上 WSK 不弱於 ViT4TS。
- 草稿的「WSK 零樣本轉導版」不是 Syntropic 本身（Syntropic 用乾淨 train prefix，是半監督）；不要用 Syntropic 之名當基線。

### #9 · 草稿第 5 點：停止是否過早？（MAJOR）
停止**方法改造**不過早。第 5 點的三條證據都不構成反駁：

| 證據 | 實際比較對象 | 為什麼弱 | 讓它有資訊量需要什麼 |
|---|---|---|---|
| E-EXPAND X：FIXED 巨觀 VUS 0.459 最高 | FIXED（M0，**不是 OEWK**）vs 10 個基線（SubPCA 0.334、POLY 0.285、MP 0.260、TimesFM 0.192、Chronos 0.194、\|diff\| 0.175…） | 同列 [EV:EA-035] 寫明 `Q1_NONE`：任何分層都沒有讓 FIXED 勝過全部 10 個基線（Holm）；只在 4/12 家族最佳；序列層級勝過全部基線的比例 35.6%。[EV:EA-044]：在家族不交集集合 Z 上 SubPCA 0.692 > FIXED 0.664，X 的領先**沒有重現**（C3 −0.028 [−0.149, +0.121]）。基線集沒有窗口級數值 kNN、MMPAD、WSK | 零運算：把 TSB-AD 公開逐序列表中的 MMPAD／Syntropic／CHARM_ZS join 到同一批序列（[PA] §1 說明該表在 commit 303dffb）|
| SMD：A0 0.426 ≫ \|diff\| 0.165 | A0（M0）vs \|diff\|、MP 0.090（[EV:EB-016]）；POLY 僅由 [EV:EB-018] 的 oracle router 推知 A0 領先 | 代理標籤＋依標籤存在預篩＋40/44 同源（[RD] IR7：絕對數字不可與文獻並列）；比較對象是趨勢最弱的幾個（Q-B §2.5：z-normalized MP 在這類資料系統性受損）；SMD 標註是區段聯集，與 NAB 寬窗同類的覆蓋獎勵風險**未檢查** | 在 SMD 上加窗口級原始值與 WSK 臂 |
| TELCO：+0.204 | APk3_ovl vs `RAW_APk3_ovl`（3 最小值平均、16／32／48 點局部、15／14／13 位置）；n=12 KPI、單一業者、P=288 強週期 | [EV:EB-035] 標 `confounded_unidentified`（特徵、距離、讀出、多尺度實作皆不同）；同表 MP 0.207、DIFF 0.134、POLY 0.122 也都很弱；沒有 A240／WSK；**標籤與原始值未入庫，只剩逐序列指標可重現**（[FL] §4 第 10 點），所以新臂目前**無法**在 TELCO 上重跑 | 需 owner 重新提供 TELCO 資料 |

這三條共同點：對手都是弱數值基線，且沒有一條在 OEWK 頭下比過「最強的記憶式數值打分器」。所以它們**支持做一個便宜的強基線比較**（§3），不支持「停止為時過早」，也不支持 C1 的 TSFM 部分。

### #10 · EA-0 詮釋（MAJOR）：見 §1.2、§1.3。草稿第 4 點要改寫成：「在 NAB 的 20 條 clean 序列上，INC 對局部數值 kNN 的窗口標籤優勢（+0.163）在單一 ±8 核心下不再可辨識（VUS_core −0.007，CI 半寬 ≈0.07；嚴格 AP 為 INC 較差，遮罩 AP 持平）；這顯示 NAB 的 INC 優勢對標註慣例不具不變性，不是核心『真實表現』的估計。A240_RAW 在 NAB 的 VUS 追平在核心下消失，但與 60 點區塊解析度不可分。NASA 未檢驗。」

### #11 · 「已被關閉」的措辭（MINOR）
[FL] §2.2、§8：LFAS（一個統計量一種路由）、CPD、G2（fixture 無鑑別力）、GIR、Q-BF（只否證排名平均）、C（只否證該定義的中心化）都明載「不能推廣」；仍「證據不足、不可宣稱已被否證」的有：淺層局部資訊的可部署利用、soft context-conditioned retrieval、跨尺度一致性殘差（#73）、因果／抗污染線上記憶（#75）、時間粒度×事件長度的真實資料因果（#74）、振幅保留型數值多尺度基線 vs OEWK 的預命名確認。草稿第 1 點應改為「停止的理由是資料瓶頸＋先例碰撞＋已封存的負結果，並列出未被否證但不追的假說」。

### #12 · 「0 條來源獨立確認」（MINOR）
TELCO 是外部、先前未讀的業者資料；OEWK−M0 在 12 個 KPI 全部為正（[EV:EB-034]）。它被分在 `external_owner_source` 的原因是：次要結果、P0b 缺口在執行後補做、單一業者、標籤未入庫（[FL] §4 第 10 點）。草稿宜寫成「無一列達到來源獨立確認；最接近的外部重現是 TELCO（附四項限制）」，因為它直接屬於 owner 標準的證據。

---

## 3. 先殺掉 C1 的最簡基線，與最便宜的決定性 C1

### 3.1 可在 C1 之前殺掉它的捷徑（由便宜到貴；以下都是建議，我沒有執行）

1. **S1 零運算：公開表 join。** 把 TSB-AD 公開逐序列 VUS-PR 表（[PA] §1：`uni_mergedTable_VUS-PR.csv`，commit 303dffb）中的 MMPAD／Syntropic／SubPCA／CHARM_ZS，join 到 E-EXPAND X（188 條）與 Z（84 條）已提交的 FIXED／CLIP 逐序列值上。若任一強數值打分器的巨觀值 ≥ FIXED（X：0.459；Z：0.664），草稿第 5 點的「最強描述性證據」就已被支配。注意 FIXED 是 M0 不是 OEWK，這只能殺掉前提，不能殺掉 OEWK-CLIP。
2. **S2 候選池匹配的 A16（A16_S1）。** 與 A16 同一個 OEWK 頭（W=240／S=60、|i−j|>3、第 3 小），但每個參考窗口取 225 個 stride-1 位置。純 CPU：A240 的 65 條只用 0.2 CPU 秒、A16 2.1 秒（[QB] §2.6）；A16_S1 約為 A16 的 225 倍候選對，以 torch 分塊仍是分鐘級。這是容量混淆（#3）的直接控制。
3. **S3 窗口統計 kNN（WSK240）。** 每個 240 點窗口 5 個特徵（std、range、max、min、mean），OEWK 頭，不做多尺度；改名 WSK-style，不用 Syntropic 之名（#8）。
4. **S4 固定寬度 running-max 後處理（CE2）。** 對**已存**的 A16／A240／DIFF 向量套一個事前命名、不搜尋的 running-max（寬度 60，[DM] §3 Q1 CE2）。EA-0 只測了均值平滑，這是「覆蓋＝後處理」假說的第一個真測試。
5. EA-0 已有的一個事實可以當作殺傷檢查：INC−SubPCA 在 NAB 核心 +0.131 [+0.037, +0.224]（也是窗口 +0.191），INC 對 POLY／MP／DIFF／Chronos 在核心也領先；能在核心追平 INC 的只有 **OEWK 頭**的數值臂（A16／B16／RAW_APk3_ovl）。這已把 NAB 上的機制定位在記憶頭，而不是表徵。

### 3.2 最便宜的決定性版本（C1-min）

- **資料**：E-READ DEV 非 Yahoo 65 條（已存 INC／FP／FIXED／A16／A240／MIX 向量，Q-B／Q-BF／EA-0 的同一批）；NASA（MSL 14／SMAP 27）與 NAB 分開報。不新增 CLIP 前向。`~/eread_20261114/` 與各 `scores` 目錄是否仍存在：**UNVERIFIED**。
- **新臂**：S2、S3、S4（上述）。
- **對比（事前命名、成對、同序列）**：FP−A16_S1；FP−WSK240；INC−WSK240；INC−A240（已有）；INC−RUNMAX60(A16)。
- **指標**：窗口 VUS（原樣）；NAB 另報嚴格與遮罩核心 AP，且**兩種核心寬度（±8 與 ±T/100）都報、不挑選**；EVT 當描述。
- **決策語言（估計式）**：兩個新臂對 FP 的差下界 > 0 且 NAB 窗口與 NASA 皆然 → `VISION_ADVANTAGE_PERSISTS`（仍標 EXPL）；點估計與 CI 都落在 ±0.05 內 → `NUMERIC_MATCHES`；其他 → `UNRESOLVED`，**動作預先寫明**：論文不寫「視覺必要」也不寫「視覺不必要」，只寫記憶規則、候選池與指標條件下的分解。±0.05 是現有 CI 半寬的量級；若設計算術顯示更窄的帶可達，再收緊。
- **刪掉**：(1) TSFM 編碼器與其隨機初始化版（與 TimeRep／THEMIS 碰撞、預訓練污染、成本最高、E-ENC 已顯示隨機 ViT≈像素）；(2) past-only 記憶軸（#5）；(3) 警報預算召回與平手感知定位兩個新指標家族（保留 EVT／HIT16 作描述）；(4) 為 UCR／WSD／SMD／IOPS 重做 CLIP 前向；(5) 乾淨來源確認與「≥2 家族 × ≥2 族群」連言規則；(6) 對「Syntropic」的任何名稱宣稱。
- **成本**：全部 CPU，分鐘級。若 S1 先顯示 WSK／MMPAD 類在 X／Z 上已支配 FIXED，C1-min 只需要 S2 與 S3 兩個臂來避免「只對弱基線下結論」的批評。

---

## 4. 給 owner 標準的直接回答

- **OEWK 已經足夠嗎？** 在 [I52] 的標準下，**是**：已知方法的有出處改造、相對 ViT4TS 的可量測可重現改進，UCR（封存）＋TELCO（外部）＋paper-11 的 NASA 部分都支持，並須揭露：WSD 不確定、Yahoo 無增益、NAB 的增益對標註慣例敏感（§1.4）、對 MP 的優勢在 UCR 不穩（[EV:EB-008]）。
- **C1 因此不是必要的**；owner 要求的 matched simple alternatives 以 C1-min 滿足即可。
- **C2（評估條件章）比 C1 更接近論文的實質貢獻**，但要縮窄：NAB 窗口構造（有原始碼可驗證）、事件長度≡來源、指標家族方向不一致、平手規則、匯總權重翻號、HOLD 非盲，都已有 repo 證據；「標註慣例」只對 NAB 成立（#6）。

---

## 5. 裁決與必要修改

**ACCEPT_WITH_CHANGES。** 草稿第 1–3 點通過；「研究排序」被否決；第 4、5 點與 C1 設計要改。要求如下：

1. **重排序**：論文主軸 = 敘事 A（OEWK 記憶聚合，範圍化主張）＋ C2（評估條件分解，NAB 專屬部分標明）；C1 降為「matched simple alternatives」輕量控制（§3.2）。
2. **聲明採用的門檻**：寫明採用 [I52]（改進即可）或較嚴的「簡單基線不能取代」；兩者對 OEWK 的結論不同。
3. **改寫第 4 點**為 §2 #10 的範圍化版本；刪除「不分高下」「完全是寬窗產物」。EA-0 以「對標註慣例不具不變性的存在證明」的身分進入 C2，並揭露：事前標籤幾乎只能是 INCONCLUSIVE、±8 窄於 T/100（1.4–20 倍）、`VUS_core` 緩衝的異質（13/20 序列 win//2>8）、3 條家族的 bootstrap、無 LOFO、嚴格／遮罩 AP 的不一致，以及這是同一批 65 條 DEV 的第四次使用。
4. **補報 §1.4 的 INC−FIXED 核心數字**，並在 OEWK 的主張中把 NAB 標為對標註慣例敏感；paper-11 的 NAB +0.1085 加註。
5. **降級第 5 點**：三條證據改寫為「對弱基線的描述性結果」（§2 #9 表），不作為停止是否過早的論據；引用 E-EXPAND 時必須同時引 `Q1_NONE` 與 Z 上的 SubPCA 反超。
6. **C1 的門檻與決策規則重寫**：先做設計算術；刪除連言 GO 規則；寫明灰區動作；加候選池匹配臂；刪 TSFM 臂與 past-only 軸（§3.2）。
7. **乾淨來源**：不得用在 CLIP−數值；若要用，用於 OEWK−M0 的單一預命名確認，且先做 9 群集的功效算術；否則保留。
8. **第 1 點措辭**：把「全部被關閉」改成「停止的理由是資料瓶頸＋先例碰撞＋已封存的負結果」，並列出未被否證但不追的假說（§2 #11）。
9. **先做 S1（零運算公開表 join）**，再決定是否做 S2–S4。
10. **補 TELCO 的狀態說明**：OEWK−M0 12/12 是最接近的外部重現（§2 #12）；並寫明其標籤與原始值未入庫，任何新臂都需要 owner 重新提供資料。

---

## 6. 已驗證與未驗證

**已驗證（我打開並核對）**：`ea_eval.py`、`ea_stats.py`、`EA_PROTOCOL.md`、`SEAL.sha256`、`qb_common.py`、`p11_common.py` 在 `774bae6` 與 `f4557ee`；`ea_stats.json`、`ea_per_series_FULL.csv`（僅讀 T／win／n_events／all_clean 欄）、`ea_per_event_FULL.csv`（僅讀 L／clean）、`ea_parity_FULL.json`、`run/logs/*`；`mm_score.py`（main@ce7dcf7）；`QB_RESULT.md` 與 `qb_stats.json`（PR#83@af4bfd85）；`REVIEW_DECISION.md`（main@ce7dcf7）；Issue #52 comment 6606644128；numenta/NAB `nab/labeler.py`；TSB-AD `basic_metrics.py` 的 `generate_curve`／`RangeAUC_volume_opt`／`sequencing`／`extend_postive_range`；`evidence_all.csv` 的結構、value_counts，以及以 SMD／TELCO／Q-B／DX／UCR／NASA／EXPAND／ENC 為關鍵字篩出的約 30 列（**不是 153 列逐列**）；三份備忘錄全文。

**未驗證／二手**：PR#85 `GATE0_AUDIT.md` 的平手比例（引自 [DM]）；TELCO、E-EXPAND、E-ENC 的結果檔本身（只讀證據表）；NAB 原始標註者的原始標註檔（未讀，所以標註者實際分歧未知，只知道容忍度上限 T/100）；NAB_Art 三條異常的實際延伸；SMD 區段長度分佈；Wu & Keogh 的 NASA 過寬批評（引自 [PA]）；TSB-AD 公開逐序列表本身；TSFM 的輸入長度與預訓練語料；`~/eread_20261114/` 與各 scores 目錄是否仍在；`mem_43308b2a19ba` 的原始對話；`DIFF` 在計數序列上的平手比例。

**我沒有做**：任何標籤型指標、leave-one-family-out、敏感度掃描（這些是建議，需事前封存後由有授權者執行）。
