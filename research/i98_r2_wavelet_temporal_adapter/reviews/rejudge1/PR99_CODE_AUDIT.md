# PR #99（Issue #98 R2）程式稽核報告

稽核對象：`kuo1234/time-series-research-discovery` PR #99，head `d5b41a7b3307696fbb898bbe2638b2461cbfb8d0`，研究目錄 `research/i98_r2_wavelet_temporal_adapter/`。依賴取自 main：`research/i96_r1_temporal_refinement_2026_11_27/code/`（`i96_core.py`、`vendor_i94/i94_eval.py`、`stageA_run.py`）。
稽核方式：唯讀。沒有 push、沒有留言、沒有改動 repo 檔案；kuo 上只在 `~/r2audit_tmp` 新建檔案（讀取 `~/i96_r1`、`~/i98_r2/out` 的封存分數與原始資料）。

## 0. 範圍與限制（依交付契約聲明）

- 沒有縮減輸入範圍：全部 245 條 REAL（244 條有計分）、DEV 30 base × 53 條件、頻率夾具 12 base、情境閘門三套結果都讀了。
- 數字重算來源是 PR 附的 `results/*/eval.csv.gz`（逐序列／逐條件指標），不是從原始訊號重新打分。原因：完整 LMP 分數來自封存的 CLIP token，只存在於 kuo。Haar 分支從原始訊號的獨立重寫由主代理另行負責；我只用暴力公式驗證 `bank.py`（第 1 節）。
- 我另用 PR 自己的 `evaluate.summarize` 重放 `results/real/eval.csv.gz`：528 列配對表與 `results/real/paired.csv` 完全一致（均值差 1e-16，CI 差 1e-16）。所以「從 eval.csv.gz 到 paired.csv」這一段沒有計算錯誤。
- 我的 `pr99_audit_recompute.csv` 用自己的 bootstrap 種子（REAL 4000 次、DEV 2000 次），均值與 PR 相同，CI 末位與 README 可能差 0.0005 內。
- kuo 上的融合支配度、閘門權重、標籤核對是對封存分數與原始 CSV 的統計，數字為各序列／條件的中位數（見 CSV 的 `FUSION_GATE_DIAG`、`LABEL_CHECK`）。我把這些數字視為診斷證據，不是正式複現。
- 沒有逐行稽核：`LITERATURE.md`、`REPLAY.md`、`audit_sources.py`、`frequency_clip.py`、`audit_replay.py`、`audit_resolution.py`；`scale_audit.csv` 只核對了 README 引用的三個數字（1.67e-12、2.35–5.55×、floor 敘述），都對得上。
- 程式碼 hash 核對：`results/{dev,real,real_prefix,frequency_*}/manifest.json` 記錄的 `probe.py`（a7c7ae0c…）與 `bank.py`（9721c7dd…）hash 與 PR head 的檔案相同。

## 1. 逐項結果

| # | 項目 | 判定 | 嚴重度 | 一句話 |
|---|---|---|---|---|
| 1a | HAAR／DILATED／FIR 公式、對齊、padding、正規化 | PASS | — | 暴力公式與 `bank.py` 最大誤差 3.0e-14 |
| 1b | 三者「同支援」的措辭 | ISSUE | 僅表述 | 名義支援相同，但 DILATED 只用 2 個端點，Haar 與 FIR 相關 0.87–0.97 |
| 1c | width=2 三者相同是否偏袒 | PASS | — | 對三臂對稱，只會讓差異更保守 |
| 2a | `fit_scale`／`profile` 正確性 | PASS | — | 與暴力 kNN 差 4.4e-16；tie 與批次擴展有測試 |
| 2b | 與 OEWK 幾何差異是否揭露 | PASS | — | README §3、PROTOCOL 已寫；候選密度差異未量化 |
| 3a | `robust_z`、等權融合、NaN、prefix 順序 | PASS | — | 與 `i96_core.robust_z` 一致；NaN 由 assert 擋住；各臂截斷順序相同 |
| 3b | 「等權」是否等效 | ISSUE | 影響解讀（可能影響數字） | z 單位等權，但 Haar z 重尾，前 2% 融合分數 85–100% 由 Haar 決定 |
| 4a | REAL 標籤與 prefix 對齊 | PASS | — | 245 條獨立對照，244 條遮罩逐點相同；1 條差異是 PR 的處理較正確 |
| 4b | 排除序列、macro 平均 | PASS | — | 只排除 1 條（無事件）；macro 為三 benchmark 均值，重算一致 |
| 4c | DEV LOBO 門檻 | PASS | — | 各臂分開，排除 held-out base；bootstrap 不重估門檻（已揭露） |
| 5a | 統計單位與配對 | PASS（附註） | 僅表述 | 單位正確；macro CI 不含 benchmark 間變異；無多重比較校正 |
| 5b | 「+0.2721 macro VUS」的來源 | ISSUE | 影響結論的詮釋 | 單獨 `|diff|` 就 +0.2169；`LMP+|diff|` 取得 85% |
| 6 | 頻率夾具 | PASS（附註） | 僅表述 | RMS／斜率平均匹配；FREQ 另有單頻對雙頻的形狀差；檢定力兩極 |
| 7 | 情境閘門 | ISSUE | 影響 §7 結論 | 定義與 README 一致，但閘門在弱事件上的權重平均 0.088，等於關掉 Haar |
| 8 | 過度宣稱與未做 | ISSUE | 見第 4 節 | 4 句偏強、7 項未做 |
| 9 | 測試 | PASS | — | 20 passed（13＋4＋3） |

## 2. 逐項證據

### 2.1 `code/bank.py`

- 暴力公式：我用逐點迴圈、端點 replicate 寫了獨立版本（見附錄 A）。HAAR 第 w 欄＝(mean(x[t+1..t+w/2]) − mean(x[t−w/2+1..t]))·√w/2，最大絕對誤差：w=2/4/16 為 0，w=8 為 1.0e-14，w=32 為 3.0e-14。DILATED 為 (x[t+w/2] − x[t−w/2+1])·√2/2，誤差 0。FIR 為斜坡 `(k+0.5)` 對稱配對加權，誤差 ≤ 3.6e-15。三者濾波器係數皆為單位 L2。`bank.py:46`（Haar）、`:54`（dilated）、`:55-58`（FIR）。
- 對齊與 padding：視窗為 [t−w/2+1, t+w/2]，中心 t+0.5；`np.pad(..., (radius−1, radius), "edge")`（`bank.py:37`）。遞迴 Haar 用 `average = 0.5*left + 0.5*right`（`bank.py:47`）保持逐層半窗均值，與暴力公式一致。`ROLL` 的 `x − average` 是中心 [−15,+16] 的 32 點均值殘差。
- 由於每個 band 之後會被 `fit_scale` 以各自的 median/MAD 重新標度（`bank.py:91-121`），Haar 的 √w/2 正規化在最終分數上沒有作用。這不是錯誤，但 PROTOCOL 把「標準 Haar 正規化」當作設計重點，實際效果被自標度抵消。
- ISSUE（僅表述）「同支援」：FIR 與 Haar 的白噪聲相關在 w=4/8/16/32 為 0.90/0.88/0.87/0.87（隨機漫步加噪聲上為 0.93–0.97）。DILATED 與 Haar 的白噪聲相關在 w=8/16/32 只有 0.50/0.35/0.28。DILATED 的 w=32 濾波器只有兩個非零係數，對平滑變化的靈敏度與 Haar、FIR 不同；它是「同跨度」，不是「同有效頻寬」。後果：(i) Haar−FIR 是幾乎同一濾波器的核形對照（箱形 vs 斜坡），預期效應就小；(ii) 「Haar 勝 DILATED」主要說明「多點平均勝兩點端點差」，不是小波特異效應。
- 1c：width=2 的三欄相同（`bank.py:49-52`），所以 5 維距離中只有 4 維不同，這使所有兩兩差異縮小，對三臂對稱，不偏袒任何一方。PASS。
- 測試覆蓋：`test_bank.py` 的 impulse 測試用 `windows @ weights` 對三種濾波器逐 band 比對，濾波器為線性，所以三個位置的 impulse 已足以證明係數正確；另有 step 的平移／幅度、Haar 重構與能量、chirp 測試。

### 2.2 `fit_scale`／`profile`

- 我用 `cdist` 暴力 kNN（|i−j|≥240 排除，k=3）對 `frequency_fixture` 的 FREQ 序列（T=1440）檢查 HAAR／FIR／DILATED：與 `profile` 最大差 4.4e-16／4.4e-16／2.2e-16，NaN 列 0。`test_profile_matches_brute_force_with_temporal_ties` 另涵蓋 tie 與 gap=0/33/65/120。
- 批次擴展邏輯（`bank.py:171-186`）：先查 max(16,k) 個鄰居，未解決列倍增至 `limit=min(n, 2*gap−1+k)`。排除窗最多拿掉 2·gap−1 個索引，所以 limit 足夠；`neighbors<n` 擋住 cKDTree 的缺位鄰居（距離 inf 會被 `np.where` 換成 0）。tie 不影響前 k 距離的平均。PASS。
- 我擔心點級 kNN 的 3 個近鄰會是相鄰索引（等效 k=1）。在 FREQ 夾具上，三個近鄰落在連續 3 個索引內的比例只有 0.4–0.6%，這個擔憂不成立（此結論只測了這一條合成序列）。
- 尺度擬合包含事件本身（transductive，使用整條序列）。這與 OEWK 一致，且 README 已寫明未使用標註。
- 與 OEWK 的差異：README §3 與 PROTOCOL 都寫明 point-neighbour 與 window-disjoint 的幾何不同，且不以融合結果做 feature-level 因果推論。我補充一個未量化之處：數值分支的候選是每個時間點（約 T 個），OEWK 是 stride 60 的視窗（約 T/60 個），候選密度差約 60 倍。因此「數值分支與 LMP 互補」不能分離「濾波器」與「候選密度」。

### 2.3 `probe.py::with_fusion`

- `core.robust_z`（`i96_core.py:209-213`）：(v−median)/(1.4826·MAD)，MAD≤1e-12 時改用 std+1e-12。`with_fusion`（`probe.py:77-85`）為 (z(LMP)+z(arm))/2，`LMP_HAAR_SHIFT` 為 `np.roll(haar_z,120)`，`P_HAAR` 為 (z(BASE_P)+z(HAAR))/2，與 README 一致。
- NaN：`profile` 對候選不足的列回傳 NaN，但 `save_unit`（`probe.py:135`）在融合後 `assert np.isfinite(...).all()`。T=1440、T≥1680 的序列沒有 NaN，短序列會直接失敗而不是悄悄丟列。PASS。
- prefix 順序：REAL 預設是先對整條 T 計算 profile，再截到 `Tc`，再對截斷後的分數做 robust_z；所有數值臂順序相同，LMP 的封存分數本來就在 `Tc`。`--prefix-local` 敏感度把數值分支輸入也限制在 `[0,Tc)`（`probe.py:134`）。我比較兩版 eval：A3/A4 逐列相同；NAB 單條 VUS 最大差 0.013（HAAR）至 0.054（LMP_RAWZN32），與 README「主判斷不變」一致。
- ISSUE（影響解讀）：「等權」只在 robust_z 單位上等權，實際效果不等。Haar 的 kNN 距離分布極度重尾，LMP 不然：

| 資料 | z 的標準差 LMP／HAAR | z 超額峰度 LMP／HAAR | 融合分數前 2% 中 Haar z > LMP z 的比例 | 前 2% 與 Haar 單獨前 2% 的重疊 | 與 LMP 單獨前 2% 的重疊 |
|---|---|---|---|---|---|
| REAL A3 | 1.83／3.31 | 6.8／62.2 | 0.85 | 0.80 | 0.39 |
| REAL A4 | 1.41／2.52 | 2.0／58.9 | 0.91 | 0.80 | 0.36 |
| REAL NAB | 1.45／8.35 | 4.3／130.4 | 1.00 | 0.93 | 0.54 |
| DEV WS | 2.66／68.6 | 4.3／156.8 | 1.00 | 1.00 | 0.64 |

  DEV WS 的 z 最大值中位數 LMP 11.4、HAAR 1051。結果是 `LMP_HAAR` 的高排名區域基本由 Haar 決定，LMP 主要決定低排名區域的次序。這解釋三件事：(i) Yahoo 上 `LMP_HAAR`（A3 0.847）接近 `HAAR`（0.858）；(ii) DEV 強事件覆蓋 0.816 低於 `BASE_LMP` 0.999；(iii) NAB 上 `LMP_HAAR` 仍輸 `BASE_LMP` 0.109。對 FIR、DILATED、DIFF1 融合也同樣重尾（DIFF1 的 DEV 峰度中位數 204），所以濾波器之間的比較仍是對稱的，但「固定等權融合」這個基線對重尾敏感，沒有做 rank 平均、z 截斷或權重敏感度。

### 2.4 `evaluate.py`

- REAL 指標：`real_metrics`（`evaluate.py:38-59`）以原 annotation ID 的 prefix fragment 建遮罩；`ap_all`＝tie-aware AP，`vus_pr_all`＝`ev.vus_pr(y, score, 16)`（TSB-AD 語意實際是 ±8 緩衝，`i94_eval.py` docstring 已寫），分桶 AP 以 `pos | ~buffer` 排除所有事件 ±16 的其他點。與 `eval_real.py` 的舊邏輯等價。
- 標籤獨立核對（kuo，245 條）：我用 `stageC_real.py::load_events` 的 `searchsorted` 邏輯建遮罩並與 PR 的 `events_by_original_id` 比對。A3 100、A4 100 條全相同；NAB 44 條有事件序列中 43 條相同（含 15 條時間戳非單調但遮罩仍相同者）。唯一差異是 `Twitter_volume_UPS`。NAB 有 16 條序列的時間戳非單調（10 條 Twitter 系列在第 8703 列倒退一次並有 12 個重複時間戳，另 6 條有 1–11 個倒退／重複），其中只有 UPS 的事件窗恰好跨過重複區而使兩種做法不同；PR 的值域遮罩（`ts>=a & ts<=b`，保留原列順序）把重複列都納入並分成多個 fragment，`searchsorted` 則假設單調。PR 的處理更忠實於 annotation，`replay_audit.json` 也說明含 UPS 修正。PASS，但這代表 PR 與 #97 封存的舊標籤在這一條上有刻意的差異。
- 被排除的序列：245 條重放，244 條評估。排除的 `ec2_cpu_utilization_c6585a` 在 `anomalies.csv` 中事件數為 0（不是事件落在尾端）。Yahoo A3/A4 的 `T==Tc`，沒有尾端問題。
- 分桶可用性：`ap_le4` 只有 Yahoo；`ap_5to64` 全體只有 4 條可算（NaN 4800/4880 列）；`ap_gt64` 40 條，幾乎都是 NAB。所以「長度分桶」實質上是 benchmark 分桶，README 已提到「NAB 與事件長度有來源混雜」。
- macro：`summarize`（`evaluate.py:160-172`）對 A3、A4、NAB 各自 bootstrap 再取三者平均，均值＝三 benchmark 平均。我重算 `LMP_HAAR−BASE_LMP` VUS：A3 +0.4941、A4 +0.4313、NAB −0.1090，macro +0.2721，與 README 相同。
- DEV：`calibrate`（`evaluate.py:92-112`）對每個 held-out base 用其他 29 個 base 的 N0/N1、各臂分開、nominal FAR 1%／2%。README 的 FAR 數字我逐一驗證：N0/N1/BEN_LVL/BEN_AMP point FAR BASE_LMP 1.43/0.74/4.64/3.08% → LMP_HAAR 0.96/1.07/2.61/2.27%；false episodes/1k 0.278/0.231/0.88/0.556 → 3.102/3.264/3.565/4.444。均吻合。

### 2.5 統計重算（REAL macro VUS 與 DEV WS；完整表見 CSV）

REAL VUS-PR 各臂平均：

| arm | A3 | A4 | NAB | 三 benchmark 等權 |
|---|---:|---:|---:|---:|
| BASE_LMP | 0.3526 | 0.2206 | 0.4526 | 0.3419 |
| DIFF1 | 0.8780 | 0.6672 | 0.1313 | 0.5588 |
| HAAR | 0.8579 | 0.6578 | 0.2376 | 0.5844 |
| FIR | 0.8232 | 0.6480 | 0.2382 | 0.5698 |
| DILATED | 0.7700 | 0.6495 | 0.2168 | 0.5454 |
| LMP_DIFF1 | 0.7879 | 0.6082 | 0.3263 | 0.5741 |
| LMP_FIR | 0.8132 | 0.6368 | 0.3429 | 0.5976 |
| LMP_HAAR | 0.8467 | 0.6518 | 0.3437 | 0.6141 |

REAL VUS-PR 配對差（均值 [95% CI]；A3／A4／NAB／macro）：

| 比較 | A3 | A4 | NAB | macro |
|---|---|---|---|---|
| LMP_HAAR − BASE_LMP | +.494 [.468,.517] | +.431 [.390,.472] | −.109 [−.149,−.072] | **+.272 [.251,.292]** |
| DIFF1 − BASE_LMP | +.525 | +.447 | −.321 | **+.217 [.186,.246]** |
| LMP_DIFF1 − BASE_LMP | +.435 | +.388 | −.126 | **+.232 [.211,.254]** |
| HAAR − FIR | +.035 [.022,.048] | +.010 [−.006,.025] | −.001 [−.004,.003] | +.015 [.008,.022] |
| LMP_HAAR − LMP_FIR | +.033 [.021,.046] | +.015 [.0005,.030] | +.001 [−.004,.008] | +.016 [.010,.023] |
| LMP_HAAR − LMP_DIFF1 | +.059 [.032,.086] | +.044 [.005,.082] | +.017 [−.004,.040] | +.040 [.023,.057] |
| HAAR − DIFF1 | −.020 [−.040,.000] | −.009 [−.053,.033] | +.106 [.074,.144] | +.026 [.006,.045] |

- point AP（`ap_all`）：`LMP_HAAR−BASE_LMP` macro +0.1950；`LMP_HAAR−LMP_DIFF1` macro +0.0073 [−0.015,+0.030]（含零）；`LMP_ROLL32` 的 macro point AP 0.4938 高於 `LMP_HAAR` 0.4120。
- NAB >64 點 masked AP：`LMP_HAAR−BASE_LMP` −0.128；`HAAR−FIR` −0.0007 [−0.004,0.003]。
- 判讀：macro +0.2721 中，Yahoo 兩組貢獻 +0.3085（(0.4941+0.4313)/3），NAB 貢獻 −0.0363。單獨的 `|diff|`（沒有 kNN、沒有 CLIP）就拿到 +0.2169，`LMP+|diff|` 拿到 +0.2322，也就是 `LMP_HAAR` 這個 macro 增量的 85% 可由一行差分取得。Yahoo A3/A4 是合成 benchmark，`|diff|` 單獨 VUS 就達 0.878／0.667，這是 benchmark 本身對數值偵測器過於友善，三 benchmark「等權」又讓同一生成器的 A3、A4 占 2/3 權重。我的結論：+0.2721 確實是「把 Yahoo 上強勢的數值偵測器加進去」，在 Yahoo 上 Haar 並未勝過簡單差分（HAAR−DIFF1 A3 −.020、A4 −.009），只在 NAB 上勝 DIFF1（+.106），後者是多尺度的效應，FIR 也有（FIR 0.238 與 HAAR 0.238 相同）。
- DEV WS（30 base；詳見 CSV）：`LMP_HAAR−BASE_LMP` weak-local AP +0.1862 [.136,.234]、VUS +0.0591 [.034,.084]、weak recall +0.3176、strong coverage −0.1833 [−.210,−.158]。同表其他比較：`LMP_HAAR−LMP_DIFF1` weak-local +0.1481、VUS **−0.0442 [−.059,−.028]**、strong coverage −0.1012；`LMP_DIFF1−BASE_LMP` VUS **+0.1032**、weak recall +0.3083、weak-local +0.0381。`HAAR−FIR` weak-local −0.0125、VUS +0.0062；`LMP_HAAR−LMP_FIR` weak-local −0.0085、VUS +0.0075。已封存的非小波數值臂 `NUM_knn1_m4` 單獨就有 weak-local 0.8836（`LMP_HAAR` 0.8805）、VUS 0.7998（`LMP_HAAR` 0.7562）。也就是 DEV 上 Haar 融合勝過 `LMP+|diff|` 的只有 weak-local AP，VUS、point AP、強覆蓋都輸。
- bootstrap：DEV 以 base（n=30）、頻率夾具以 base（n=12）、REAL 以 series、macro 以 benchmark 內 series 重抽再平均。配對方式（同條件才取差）正確。限制：(i) macro CI 只反映各 benchmark 內的序列抽樣，三個 benchmark 本身只有 3 個，且符號為 +、+、−；(ii) A3、A4 由同一生成器產生，series 並非完全獨立；(iii) 26 組比較 × 多指標 × 多層沒有多重比較校正；(iv) DEV、REAL 都已曝光且用於設計決策。

### 2.6 頻率夾具 `frequency_fixture.py`

- 構造：事件取代 N0 中同一位置的正常 packet，背景與其他 packet 完全相同；兩個 component 的去均值 RMS 以 `target_rms` 精確相等（`frequency_fixture.py:110-115`）。觀測序列 event/normal 比（`frequency_match_diagnostics.csv`，各族 12 base 平均）：RMS 0.988／0.998／1.013（BURST／FREQ／PHASE）、peak-to-peak 0.982／0.995／1.019、slope RMS 0.996／0.992／1.027，沒有系統性偏向。
- 系統性差異（README 部分已揭露）：FREQ 的 component peak-to-peak 比 0.78–1.00（平均 0.853）、component 峰斜率比 0.71–0.89（平均 0.795），事件的極值比正常 packet 低約 15–20%。這是對「依賴極值的偵測器」的系統性不利，不是捷徑。BURST 事件是無抖動的相干窄頻 packet，正常 packet 含抖動（σ=0.26）與兩個非諧波頻率，所以 BURST 同時改變能量集中度與雜訊，不是純頻率。FREQ 的正常 packet 是基頻加第三諧波，事件是單音，因此事件同時改變頻率與波形複雜度（單音 vs 雙音）。三族的事件寬度固定且與族別完全相關（FREQ 96、BURST 24、PHASE 64），族別與寬度無法分離。
- 能否被振幅捷徑解釋：RMS、整體 ptp 與 slope RMS 的平均比接近 1，無系統性振幅差；但沒有控制波形複雜度與寬度，所以 README 已寫的「不是純頻率可辨識性」是準確的。
- 檢定力（n=12 base，`pr99_audit_recompute.csv` 的 `FREQ_FIXTURE`）：配對差的標準差很小的比較檢定力高：`HAAR−FIR` VUS FREQ −0.0081（sd 0.004，80% 檢定力最小可偵測 ≈0.003）、PHASE −0.0066、BURST −0.0033（不顯著），也就是 Haar 在 FREQ、PHASE 上顯著**輸**同支援 FIR（Wilcoxon p ≈ 0.001），不只是「沒有增益」。相反，`LMP_HAAR−BASE_LMP` 的配對標準差大（FREQ 0.068、BURST 0.26、PHASE 0.13），最小可偵測差約 0.055／0.21／0.10，所以 FREQ 的 +0.0203 [−0.0153,+0.0558] 是「無法判定」，不是「無差異」。
- `DIFF1` 在夾具上遠輸多尺度臂（FREQ 0.146 vs HAAR 0.284），這是夾具的斜率匹配設計所致，說明夾具能分開單差分與多尺度，但對 Haar 與 FIR 沒有分辨力。

### 2.7 `interaction.py`

- 定義：`lamp = uniform_filter1d((lmp>1).astype(float), size=61, mode="nearest")`、`weight = clip(1−lamp,0,1)`、`GATED = lmp + weight·max(haar,0)`、`POS = lmp + max(haar,0)`（`interaction.py:16-27`），與 README §7 和 PROTOCOL 完全一致。結果數字重現：DEV WS GATED_HAAR−POS_HAAR weak-local −0.1966、VUS −0.0642、weak recall −0.1463、strong coverage +0.0339；REAL macro VUS −0.0819。
- ISSUE（影響 §7 的結論強度）：我在 1,080 個 DEV WS 條件上計算閘門權重。LMP z>1 的點占全序列 27.7%，閘門平均權重 0.723；但在**弱事件位置**平均只有 0.088（中位數 0.004），強事件位置為 0.000。LMP 在弱事件上的 z 最大值中位數 5.4 > 1，所以閘門在弱事件上幾乎完全關閉 Haar 分支。這與 PROTOCOL 所述「僅在短或不明顯區域讓 local 分支補分」相反：在 DEV 的共存條件下，弱事件正是 LMP 已有回應之處。因此 `GATED−POS` 的 −0.1966 幾乎是「把 Haar 權重在弱事件處降到 ~0」的必然結果，並不能檢驗「情境交互」假說；`GATED_HAAR−BASE_LMP` weak-local −0.0090 [−0.052,+0.032] 也印證 gated 後只剩 LMP。
- 對照公平性：`POS` 隔離了正半軸截斷，但沒有「固定標量權重」對照（例如 `lmp + 0.09·max(haar,0)`），所以無法區分「閘門的條件性」與「單純降低 Haar 權重」。GATED_HAAR 與 GATED_FIR 用同函式，所以 Haar vs FIR 的對比仍公平。
- 結論：§7 的「停止本候選」是對這一個事後規則的反證，合理；但標題「情境交互反證」若被解讀為「小波與 CLIP 之間不存在情境交互」，不被支持。這只是「這個閘門設計無效」。

### 2.8 過度宣稱與遺漏

被結果支持不足或偏強的句子：

1. README §1「等權 `LMP_HAAR` 在 DEV 共存的弱定位／recall 及 Yahoo 排序有實用增量」：相對 `BASE_LMP` 成立，但相對 `LMP+|diff|` 在 DEV 的 VUS −0.0442、point AP −0.0758、強覆蓋 −0.1012，weak recall 相近（1.0000 vs 0.9907）；Yahoo 上單獨 `|diff|` 即 +0.217。README §1 只說 A3/A4 的 diff「近似或更高」，沒有講 DEV。這句話應加上「此增量不需要 Haar，一個差分融合即可取得大部分」。
2. README §1／§4「固定等權」與「可重放的融合基線」：實際為重尾 z 單位等權，前 2% 排名由 Haar 決定（第 2.3 節）。應改為「robust-z 等權（Haar 主導高分區）」，並註明沒有權重／rank／截斷敏感度。
3. README §1「A3 確有 Haar 相對同支援 FIR 的特定增益」：數字（+0.0347 [.0224,.0481]）成立，但 (i) 同一比較在 DEV weak-local（−0.0125）、頻率夾具 FREQ／PHASE（−0.0081／−0.0066，顯著）方向相反；(ii) A3 是 spike 型合成資料，箱形 vs 斜坡核的差異可解釋為「對單點尖峰的平坦權重」而非多解析度或小波性質，沒有消融。「特定增益」可以保留，但不能被讀成 Haar 優於 FIR 的一般性質。
4. README §7 標題「情境交互反證」：見 2.7。
5. §1 沒有提到 false episodes：相對 `BASE_LMP`，`LMP_HAAR` 在 N0/N1 的 false episodes/1k 從 0.28/0.23 升到 3.10/3.26（約 11–14 倍），BEN_AMP 0.56→4.44。§4 正文有列，但 §1 的「實用增量」措辭沒有帶上這個代價。

已揭露、正確的陳述（不是過度宣稱）：Yahoo 帶動 macro、NAB −0.1090、NAB 事件長度與來源混雜、無 REAL FAR、無 CONFIRM、頻率夾具「不是純頻率可辨識性」、`LMP_ROLL32` 的 point AP 較高。

Issue #98 要求但**未做**（不等於做錯；README 對其中部分已有說明）：

| 項目 | 狀態 |
|---|---|
| CLIP＋wavelet adapter／CLIP＋ordinary adapter／任何訓練 | 未做（有理由：未過決策門檻；Issue 允許合理收尾） |
| 小波家族：只測 Haar（最不平滑），未測平滑小波、CWT、db 系 | 未做 |
| approximation／局部能量特徵（bank 不含 approximation 欄；`ROLL32` 是殘差，不是能量） | 未做 |
| 不經 per-band self-scaling 的版本當作 arm（只有 `scale_audit` 的診斷，未進 DEV／REAL 比較） | 未做 |
| 同一 profile 管線下的單 band／單差分 kNN 控制（`rep["DIFF"]` 有算但未 profile；`DIFF1` 是無 kNN 的 `|diff|`） | 未做：無法分離「kNN 管線」與「多尺度」 |
| `LMP + NUM_knn1_m4`（既有非小波 kNN 基線）的融合 | 未做 |
| 單 band 消融（2/4/8/16/32 各自）、權重／rank／截斷敏感度 | 未做 |
| 沒有 FIR 以外的 CNN-only 對照；沒有等容量 CLIP-only | 未做 |
| normal-calibrated operating curve（只有 1%／2% 兩個點） | 未做 |
| 未曝光來源或 fresh seed 的確認 | 未做（README 明說） |

## 3. 對兩項主結論的影響

1. 「Haar 無小波特異增量」：**不翻轉，但措辭要收斂**。PR 的證據是「沒有一致的 Haar 特異增益」：REAL 融合 VUS 上 Haar 比 FIR／DILATED／DIFF1 高 0.016／0.041／0.040（CI 排除 0，A3 帶動）；DEV VUS +0.0075 同向；但 DEV weak-local、頻率夾具 FREQ／PHASE 反向且顯著。總效應量 ≤0.035 VUS，且 Haar 與 FIR 是相關 0.87–0.97 的近同濾波器，只測了 Haar。因此可說「沒有建立」，不能說「已證明不存在」。我找不到會使 Haar 相對 FIR 變成大幅且一致優勢的程式錯誤。
2. 「等權融合在 DEV／REAL 有實用增量」：**不翻轉，但歸因要改**。相對 `BASE_LMP` 的增量用我的重算全部複現（DEV VUS +0.0591、REAL macro +0.2721），評估管線沒有標籤或 prefix 錯誤。但這個增量不是 Haar 帶來的：單獨 `|diff|` 或 `LMP+|diff|` 取得 REAL macro 增量的 80–85%，在 DEV 上 `LMP+|diff|` 的 VUS、point AP、強覆蓋都勝過 `LMP_HAAR`，Haar 只勝 weak-local AP。另外融合是 Haar 主導的（重尾 z），false episodes 增加一個數量級。應改述為：「對 LMP 加一個 robust-z 融合的數值分支，在 Yahoo 與 DEV VUS 上有增量；這個結果對差分、FIR、Haar 都成立，不能歸因於小波」。
3. 會影響細部結論的項目：§7 的情境閘門（閘門在弱事件上關閉，反證力度低於標題）；頻率夾具上對 `LMP_HAAR−LMP` 的「無差異」實為檢定力不足。

## 4. 建議（可用即可，不要求）

1. 補一個 rank 平均或 z 截斷（如 clip 到 ±5）的融合敏感度，直接用現有分數重放，0 encode。
2. 補 `LMP+NUM_knn1_m4` 與 `rep["DIFF"]` 走同一 profile 管線的單欄控制，分離「kNN 管線」與「多尺度」。
3. 加一個固定標量權重的 `lmp + c·max(haar,0)`（c 取 0.09）作閘門的對照，才能判斷閘門的「條件性」是否有任何貢獻。
4. 在 README §1 補上 DEV 上 `LMP_DIFF1` 的 VUS／point AP／覆蓋較高，以及 false episodes 的倍率。

## 附錄 A：暴力驗證程式（摘要）

```python
# x: 長 300 的隨機序列；X(i) 以 clip 做端點 replicate
H = [(mean(X(t+1..t+h)) - mean(X(t-h+1..t))) * sqrt(w)/2          for t]   # Haar
D = [(X(t+h) - X(t-h+1)) * sqrt(2)/2                                 for t]   # dilated
r = arange(h)+.5
F = [sum(r[k]*(X(t+1+k)-X(t-k)) for k in range(h)) / sqrt(2*sum(r**2)) for t]  # FIR
# 與 representations(x)["HAAR"/"DILATED"/"FIR"][:, band] 比對，最大絕對誤差見 §2.1
```

## 附錄 B：測試

`PYTHONPATH=<main 的 i96 code>:<vendor_i94>:code pytest test_bank.py test_evaluate.py test_frequency_fixture.py`：13＋4＋3＝**20 passed**（本機，2.7 秒）。`test_evaluate.py` 經 `probe.py` 匯入 `i96_core`、`stageA_run`，PR 分支本身沒有這些檔案，需從 main 補上；`ARCHIVE=~/i96_r1` 在本機不存在但測試不需要。

## 附錄 C：產出檔

- `pr99_audit_recompute.csv`：`set`（REAL／DEV／FREQ_FIXTURE／INTERACTION／FUSION_GATE_DIAG／LABEL_CHECK）、`kind`（level／paired_diff／diagnostic）、`stratum`、`metric`、`arm`、`ref`、`mean`、`lo`、`hi`、`n`；頻率夾具另有 `sd_pair`、`mde80_approx`、`p_t`、`p_wilcoxon`（探索性，未預先登記）。`FUSION_GATE_DIAG` 與 `LABEL_CHECK` 的數字取自 kuo 上的唯讀統計（中位數或計數）。
