# O1 決策層（G2 / H3 / H4 / H5 / S1 / S2）批判性回顧 — 桌面審計報告

> 審計錨點：`kuo1234/time-series-research-discovery@bf848e8`（private，研究目錄 `research/vlm4ts_o1_temporal_scale/`）；上游 `ZLHe0/VLM4TS@0be0fc5`（論文時期）與 `8ab8c16`（現行 HEAD，已核對 `harmonic_aggregation`/`make_mask` 與 0be0fc5 同款）。
> 性質：唯讀桌面審計。**0 GPU、0 模型權重、0 image forward、0 重跑 pilot、0 讀取 Yahoo/NAB 原始序列與標籤**；GitHub 只做 GET；不改 repo。所有數字皆來自我讀到的 committed 檔（`no_label_preflight.json`、`h4_aggregate.json`、`s2_candidates.csv`、`g2d0_coverage_cost.csv` 等）並重算，或來自上游程式碼。
> 證據標籤：CONFIRMED / SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED / PLAUSIBLE / UNVERIFIED / CONTRADICTED；程式碼或方法未讀到者標 UNVERIFIED_CODE / UNVERIFIED_METHOD。
> 以 **修正後（amended）結論**為準：S2 以 `S2_REVIEW_AMENDMENT.md` 為準；S1 以 `S1_RESULT.md` 勘誤為準；G2 以 `O1_REAUDIT_FINDINGS.md` 與各 reviewer 留言更正為準。

## 0. 結論先行

1. **H5「只 verify 1 次」是效用縮放的確定性結果。** 直接讀 `B_action_trace`：第 9/10 回合 10 次決策、83 個 verify 候選中**僅 1 個**增益大於同回合 `G_new`；每回合最佳 `G_verify/G_new` 中位 0.23；λ=2 → 4/10 回合會 verify，λ=5 → 7/10。原文件的 "plausible mechanism" 可升為 **CONFIRMED（動作選擇）**；仍**不是**模型品質失敗。
2. **「0 pair-VERIFIED」主要是 1 次嘗試的樣本量問題。** 同次 run 的 G3（10 次隨機 verify）有 **5 個 component 通過、15 個失敗**（Wilson 95% CI 0.11–0.47）；B 只試 1 個 anchor（3 個 component 全失敗），p≈0.25 時機率 0.42。STOP 條件 `pair_verified==0` 使整個 gate 取決於稀有事件（Type-II 風險）。
3. **`τ_raw` 在 fine 分數上≈中位數而非 1% 尾端**（median/τ：TS2 0.65、TS4 1.01、TS5 1.11、TS13 1.02、TS23 0.96）→ 跨尺度未校準 CONFIRMED。
4. **branch rank 閘門結構上每 view 至多 ~1 個 component 可過**（~25 時點、rank≥0.9＝前 3 名），且是 view 內相對量、不表達「是否有異常」；stable 僅 4/108。
5. **（回應 lead）上游 `idx+1` 使 L/M 相對 P 決定性左移 1 patch**；H5 文件只當 NaN support 處理，從未傳導到 d/rank/±1 規則。我的 toy（逐字複製上游聚合）顯示：乾淨單尖峰下 stable 0.40→0.50（aligned）、pair 0.71→0.99；窄尖峰 stable 0.26 vs 0.52、pair 0.54 vs 0.99。方向確定、量級在 committed 資料下不可辨識（PLAUSIBLE）。
6. **H4「averaging helps」證據弱且自相矛盾**：MEAN−OWNER +0.0554（4/5 正；sign test p=.19；bootstrap CI [−.017,.115]；陽性 18 點），但 RANDOM_OWNER−OWNER **+0.165**，且 RANDOM_OWNER>MEAN 於 4/5；post-EWMA 退化由 TS4 一條造成（排除後 +0.0075）。
7. **S1/S2 被過早概括的是路線，不是算子**；corrected oracle（A3 +0.095；NAB +0.080＝+1 TP/−2 FP）只證明 K10 動作空間有 headroom；agree/fcon/shift 需先算 fine 分數，不降成本。
8. **最穩固的跨階段現象：EWMA × overlap × α 耦合**（G1 raw +0.245 → EWMA +0.064；α=.01 F1 仍 .473→.649，FP 22→132）；「保尖峰 ⇒ FP 增加」在 A3 自己也成立。
9. **「錯層」：部分成立**——H5 專屬的可靠度閘門把表示層缺陷當決策輸入；coarse→K10 選窗則是有真訊號的決策層（D0 覆蓋 0.531 vs random 0.165）。

申報：縮減範圍與限制見附錄 C；toy 為 scratch 計算，僅示方向。

## 1. 逐階段回顧

### 1.1 Hypothesis → Intervention → Baselines → Evidence → STOP → 學到什麼

| 階段（commit/檔） | Hypothesis | Intervention | Baselines | 關鍵證據 | STOP / 失敗理由 | 實際學到（與不能學到） |
|---|---|---|---|---|---|---|
| **G2-D0**（`g2/G2_D0_FEASIBILITY.md`, 4cb60a4） | coarse w240 分數能指向該細看的 w28 窗，≤2× 預算 | CPU 反事實：K 個 coarse top 窗換成 full-memory w28 分數（moment matching） | random-K、uniform-K、ACF `find_length` | A3(100) K=10：point coverage **0.531** vs random 0.165 / uniform 0.157；hybrid M1 0.223 vs random 0.096（取回 65% vs 12% 的 w28 增益）。NAB：refine 單調傷害；**NAB 上 random 的 hybrid M1 ≥ coarse-top-K**（Art 0.249 vs 0.239；AdEx 0.343 vs 0.314）。ACF 抓到的是週期（A3/AdEx 24、Art 288），不是事件尺度 | `G2_D0_REFRAME`（memory 237 超預算；NAB 傷害；新穎性弱） | coarse 有選窗訊號，但 K10 只摸到 53% 的 A3 異常點（recall 上限）；coarse 引導在 NAB 反而更傷（把 w28 精準放到長事件上）。**圖(b)只是 optimistic full-memory counterfactual，非上界** |
| **G2-P0**（`g2/G2_P0_RESULT.md`, 50b795d） | sparse memory（12/25 窗）不破壞局部 hybrid 增益 | 同 K10、同 fine embedding，只換 memory：F(237)、FmK、U/UX/H 12/25 | F（含受評窗） | gain F 0.1918 → U12 0.1981、UX12 0.1938、H12 0.1957（皆 RETAINS）；FmK−F −0.0012；TS5 單條 0.50 主導；逐窗 Spearman 中位 0.93–0.94、argmax 一致 0.80–0.82 | `P0_APPROX_VIABLE`（僅 5 條 A3、point AUPRC、局部 hybrid） | memory 來源（同序列內）對局部 raw AP **不敏感**；增益來自「選 K10＋換用 w28 分數」。**沒測**：跨序列/平坦 memory 對照、EWMA 後、NAB sparse |
| **G2-P1**（`g2/G2_P1_DECISION.md`, ce02cc3） | 以 coarse 高分段寬度（≤240）當「不細看」gate（H-CS 脈絡饑餓） | GATE vs ALWAYS/MAXFUSE/RANDK | ALWAYS、RANDK(20 seeds)、MAXFUSE | gate **從未觸發**（A3/Art/AdEx 最長高分段 97/169/37 < 240）；RANDK 在 NAB 也傷害（Art −0.013、AdEx −0.032）；ALWAYS A3 α=.1 FP 106→360；MAXFUSE（事後）FP 190、F1 0.633 | `P1C_GATE_FAIL`（設計錯誤：未先查峰寬量級） | w240 coarse 不把長事件表成長高分區；NAB 傷害**不是**「落在事件內的窗」單獨造成（隨機窗也傷）→ H-CS 被削弱 |
| **G2-FC**（`g2/G2_FC_RESULT.md`, b7d640f） | focus+context 非均勻時間軸，同時保留 w28 定位與 context | PL vs FC（焦點 120px、左右各 106 點脈絡），同 K10/M12 | C、PL、PL_MAX/FC_MAX | A3 top-1% 比例 C .107 / PL .302 / **FC .126**；A3 M1 FC .0566 < C .0722；NAB ΔM1 FC−C −0.033；FC−PL 在 A3 為 0/20 | `FC_PILOT_STOP`（A、N1 失敗；N2 +0.007 無意義） | 只否定「這一種」FC 幾何＋取代式合併；不能分辨失敗來自焦點解析度減半或脈絡區干擾 token |
| **H3**（`h3/O1_H3_DESIGN_NOTE.md`, 9351c07） | paired-reference 下的 1% empirical tail 校準 fine 證據 | **無實驗**（5 條 cache 盤點，0 forward、0 score） | — | 候選/記憶排除後可取互不重疊窗 32–34 個 → rank 解析度 1/(N+1)≈0.029–0.030 > 1% | `H3_DESIGN_STOP`（僅限 1% 直接 empirical rank 版本） | 純算術結論；對方法品質**零資訊**。「≥99 校準單位」只對「rank-p 值」成立，並不否定其他尾端估計 |
| **H4**（`h4/H4_CPU_ATTEMPT2_RESULT.md`, 64aeedb） | 固定 P5（5 anchors×2 相鄰 view）下，平均聚合保住定位 | A 組：同 V、同 M12，OWNER/MEAN/MAX/MIN/CENTER/RANDOM_OWNER；B 組：P5/S10/UNIFORM10/RANDOM10 | OWNER；S10 | fine-U AP MEAN−OWNER **+0.0554**（4/5，陽性共 18 點）；方法 screen FAIL：post-EWMA AP 0.0703 vs 0.0941、pooled F1 .366 vs .429、FP 10 vs 7（guard 9）；P5 觀測 18/48 events、S10 28/48，完全丟失 10 個 | `H4_AVERAGING_HELPS / LOW_NOVELTY / METHOD_SCREEN_FAIL`；attempt1 為 `KeyError` 技術失敗（labels0） | 局部 raw 聚合效應小於「owner 選擇」雜訊；P5 以 10 個事件換 5 對冗餘視角是淨虧損。FP guard 差 1（10 vs 9）；F1 差 = 2 TP＋3 FP（極小計數） |
| **H5**（`h5/H5_RECOVERY_CPU_RESULT.md`, 737866c） | 8 個分散 anchor + 2 個依「風險消解」效用選 new/verify；stable 或 pair-verified 才加警示 | `_select_b_actions`、`admit_fine_components`、23 arms | S10/P5/uniform/random/G3/G3m/G4/G5 | 400×7 parity PASS（max Δ 0）；verify 0/1/0/0/0；anchor J 108；pair-VERIFIED 0；fine-added 3；`labels_read=0` | `H5_NO_INCREMENT`（prelabel；全五序列無 pair-verified） | 數值整合成功；**方法品質 NOT_ASSESSED**。本報告 §2 證明 STOP 對應的是 utility 縮放與 gate 結構，不是方法已被證偽 |
| **S1**（`s1_score_to_alert/S1_RESULT.md` 含勘誤） | 證據守恆（CON）與多尺度 SCAN 在警示層保住短峰 | C1 CON+E16、C2 REP+SCAN、C3 CON+SCAN | COARSE+E16、REP+E16、REP+RAW、REP+E7、MAX+E16 | A3 α=.01：REP+E7 F1 .566、M2' .209；C1 .409/.139；C2 .546/.189；NAB REP+E7 FP 7→27；SP(5) 上 REP+RAW M2' .293 最高 | `S1_NO_NOVEL_METHOD`（僅限 3 個預登記算子） | 後處理層不存在「A3 全得、NAB 不傷」的已測算子；E7 vs E16 的優劣隨 α 翻轉。**CF 並非同預算**（237 次編碼） |
| **S2**（`S2_REVIEW_AMENDMENT.md`） | 候選層級 label-blind 特徵能預測「細看是否有益」 | 5 個固定方向特徵 × 中位數規則；1024 子集 exact Shapley | 同大小隨機子集、全/不細看 | A3 ccon AUC .683（我重算 .683；序列內 .689）但規則−隨機 +.002；extent 方向相反（.316）；φ_F1>0：124/200，其中 68 個 φ_FP>0；**exact pooled oracle：A3 +0.095、NAB +0.080（Art 0；AdEx +0.112；+1 TP/−2 FP）** | `S2_NOT_IDENTIFIABLE_STOP`（唯一有效理由：5 個規則未同時在 A3、NAB 勝過隨機 ≥0.02） | coarse 置信度可排序候選，但 A3 上「細看多數」就近最優；headroom 存在於 K10 動作空間，不等於可達 |

### 1.2 勘誤全表（以 committed 文件與 GitHub 留言為準）

**G2 / O1 reaudit**
1. D0：「上界」→ optimistic full-memory counterfactual（非數學上界）；「取回 65%/88%」非保證比例（reviewer 6386081219）。
2. D0 的 P0 草案同時改 memory、覆蓋、stitch、校準四變數；「約 1,000 次編碼」低估（P0 改為 1,185）。
3. P0：「memory 可壓縮約 20 倍而無損」撤回；247 vs 22 是未共享 forward 的概念性計數；cache-對-cache 成本為 **1.88×**（非 1.44×），m=25 為 2.40×。
4. P1：F-hybrid no-cache 成本漏算 K → 287/5.74× 更正為 **297/5.94×**。
5. P1：G-W gate 從未觸發＝操作化設計錯誤（未先查 D0 峰寬量級）。
6. reaudit：43 點 α 網格「oracle 上界」→ 不是上界；「任何評估器都到不了 0.906」撤回；exact sweep 在 α≤0.5 最大 0.862；**不限 α 時 unweighted contextual F1 退化為 1**（任何分數皆然）。
7. reaudit：M2 落差歸因由「座標對應」改為「全窗 4 重疊聚合 vs 局部 sparse 插入」（G1global M2 .1062；P0local .0627；FCcols .0663）；「最佳尺度取決於事件尺度」改為「與資料集特性相關，因果未隔離」。
8. 論文 w28 附錄 0.906 無法重現（pooled 0.663；per-series-max 0.787）；Phase R 只重現 w240。

**S1**：(i) 「序列內部沒有 label-free 訊號可分」為過度推論；(ii) REP+E7 最強僅在 A3、α=.01；(iii) CF 的「同預算」措辭不成立（237 次編碼）；(iv) Art 與 AdEx 不可合併推論長事件機制。

**S2**：(i) `ORACLE_F1` 是 per-series heuristic，非 pooled 上界；(ii) 「NAB 無空間」撤回（exact +0.080）；(iii) φ_F1>0 ≠ 不增 FP（A3-CF 68/124、SP 14/26、AdEx 7/16、Art 0/6）；(iv) permutation null 中心≠0.5，A3 agree p 0.0385→**0.074**；(v) 「Art 任何子集 F1 皆同」錯誤；(vi) agree/fcon/shift 需先算 fine 分數。

**H3**：inventory 的 protocol/script/result 同一 push，無獨立 pre-run commit；只有 5 條有 `np.load` finite 校驗，其餘 26 條僅檢查存在（reviewer 6398013547）。

**H4**：attempt1 `KeyError: S10_candidates`（plumbing；labels0）；固定 P5 的陽性只有 18 點；A/B 不同 memory/fusion，禁止跨組增益；coarse 歷史 SHA 為 UNAVAILABLE。

**H5**：首跑 `cedd333` 的 `finite` 斷言強於 P0 語意（TECH_BLOCKED 非方法失敗）；`80% floor` 為 nonprotective（reviewer R1）；`G_verify/G_new` 的 λ=1 為任意量綱；`d·e` 可靠度與 `τ_raw` 跨尺度可比性皆「未證」（design 自己列為風險，reviewer 6400386106 預先指出 no-action 風險）。

### 1.3 我另外找到、現有文件尚未寫入的問題（新勘誤/過度推論）

| # | 項目 | 內容 | 標籤 |
|---|---|---|---|
| N1 | O1 review §5.1「G_verify 偏置為 plausible mechanism」 | 讀 committed action trace 後可確認：83 個 verify 候選中 1 個勝 `G_new`；結果對 λ 極敏感 | CONFIRMED |
| N2 | 技術手冊 §4.3 「216/240 有效 branch columns 會收窄證據」 | 失效的 24 欄是**最右側**（px 216–239，≈最後 3 個時點，e≥0.78），非隨機；所以 `G_verify` 與 rank 排除了單側最高 edge 區（我用 `bilinear_valid_support` 重現 216/240 與 25 個有效時點） | CONFIRMED（演算）|
| N3 | H5 文件對 `idx+1` 只談 NaN support | 沒有傳導到 d/rank/±1 規則（grep 全 h5/*.md、O1 review、GX audit、GitHub 留言 6406955112/6407404179：只有「shifted matching/alignment」一句帶過） | CONFIRMED（文件檢索）|
| N4 | H4「AVERAGING_HELPS」標籤 | 與 RANDOM_OWNER 對照矛盾（見 §0.6）；sign test/CI 不支持 | SUPPORTED（統計）|
| N5 | H4 post-EWMA FAIL | 由 TS4 單一序列驅動（其餘四條平均 +0.0075） | CONFIRMED（重算）|
| N6 | `τ_raw`≈fine 中位數 | 文件稱「跨尺度未證」，實測顯示 4/5 序列 τ 落在 fine 分數的中位數附近，TS2 則高於其 80% 以上的點 | CONFIRMED |
| N7 | G2-P0 的「增益來自選窗而非 memory」 | 只顯示同序列內 memory 選擇不敏感；沒有跨序列/平坦 memory 對照，不能推「memory 內容無關」 | UNVERIFIED |

### 1.4 過度推論清單（證據撐不起的敘述）

| # | 敘述（來源） | 為何不成立 | 標籤 |
|---|---|---|---|
| O1 | 「H5 證明重查/驗證機制無增益」（若被如此讀） | 僅 1 次 verify、3 個 component；G3 顯示 pair 規則可通過 | CONTRADICTED |
| O2 | H4 MEAN 優於 OWNER 為「聚合機制」 | RANDOM_OWNER 更高；n=5、18 陽性；CI 含 0 | CONTRADICTED（作為機制）|
| O3 | P1/H-CS：長事件內部窗抹除 coarse 證據 | RANDK 也傷 NAB；mean(s_B−s_A)=−0.002/−0.004 量級無意義 | 被削弱（UNVERIFIED）|
| O4 | FC：「解析度–脈絡取捨無法靠非均勻時間軸解決」 | 只測一種幾何；FC 的 A3 M1 低於 coarse，疑為 OOD/解析度減半，不可分辨 | UNVERIFIED |
| O5 | G2-P0 PROCEED 只憑 5 條、TS5 佔 0.50 | 已自承；但後續 H4/H5 沿用同五條 | — |
| O6 | S1「最強同預算方法是 REP+E7」 | 僅 A3、α=.01；CF 非同預算；α=.1 下 E7 F1 .505 < E16 .608 | 已更正 |
| O7 | S2 oracle 當作「天花板」 | per-series heuristic；exact 值仍是 1024¹¹ 組合用標籤挑最佳，必偏樂觀 | 已更正 |
| O8 | H5 O1 review：「五條 A3 探索 gate 為 pre-registered」 | `.9/.5/8+2/λ=1` 在讀完 H4 結果（含 TS4 故障探針）後才設定；五條 A3 已被 H3/H4/H5 反覆使用 | CONFIRMED（探索污染）|
| O9 | 「fine 缺 context 造成 NAB 傷害」 | FC 失敗；RANDK 傷；A3 與 AdEx 週期同為 24 而符號相反 | CONTRADICTED（作為唯一原因）|
| O10 | 「d＝三尺度不確定性」 | d 含決定性 1-patch 偏移與池化對比差異（§2c） | PLAUSIBLE/未證 |

## 2. H5 深入分析（不把 `H5_NO_INCREMENT` 讀成模型品質失敗）

資料來源（全為 label-free、committed）：`h5/results_cpu_recovery/no_label_preflight.json`（12.0 MB；`series[ts].prelabel_summary` 含 `B_action_trace`、`view_stats`、`B_anchor_components`、`G3_anchor_components`、`BRANCH_ONLY_stats`…）。程式：`h5/h5_recovery_policy.py`、`h5/h5_cpu_contracts.py`、`h5/h5_recovery_scoring.py`、`h5/h5_recovery_numerics.py`、`h5/h5_recovery_runner.py`。

### (a) `G_new` 與 `G_verify` 是否可比？是否結構性地 `G_verify ≤ G_new`？

**程式定義**（`h5_recovery_policy.py`）：
- `_new_candidate`（L591–603）：`gain = Σ w_t · 1[t ∈ U(j) \ U(paid)]`；K10 之間距 ≥4 個 fine-index（=28 點），故新 anchor 窗與已買窗不重疊，**`G_new(j)=W(j)`＝該 28 點窗的完整 proposal mass**。
- `_verification_candidates`（L545–588；L571–582）：`support = anchor.mask ∧ anchor.diagnostic_mask ∧ masks[q] ∧ (f_k>τ_raw)`；`gain = Σ_{support} w_t · d_k(t) · e_k(t)`。
- `_select_b_actions`（L645）：`min(candidates, key=(-gain, new 先於 verify, index))`；λ 固定為 1，不含任何校準。

**解析推導**（`w_t=(c_t−med c)₊/Σ(c−med c)₊`，Σ_t w_t=1）：
- `G_verify(k) ≤ W(U(k)∩U(q)) ≤ (21/28)·W(k)`（k±1 的名目重疊 21 點，且右側 3 個時點因 diagnostic 無效被排除）。
- 乘上 `d·e·1[f>τ]` ∈ [0,1]。我算出 overlap 內有效時點的平均 `e`：q=k+1 時 **0.35**、q=k−1 時 **0.43**（`e=1−min(u,239−u)/119.5`，u=i·239/27）。三個 branch 的 rank 若獨立均勻，`E[d]=0.5`（相關時更小）。故量級上 `G_verify ≈ 0.75×(0.35–0.43)×E[d]×P(f>τ)×W(k)`，在 `E[d]≈0.3–0.5`、`P(f>τ)≈0.5` 時約 **0.04–0.08·W(k)**。
- 因此 verify 要勝 new，需 `W(k)/W(j) ≳ 12–25`（同一序列內「第 1–8 名 anchor 的窗質量」要比「第 9/10 名」大一個數量級以上）。這在 K10 依 coarse 窗最大值排序、而 A3 的 coarse 峰值質量差距通常不到此量級下，**結構上不典型**——除非 `d` 與 `e` 同時接近 1。
- 單位意義：兩者都是「w 質量」，但 `G_new` 計「新取得多少 proposal mass」（不問其是否異常），`G_verify` 計「已取得 mass 中被判為有風險的部分」。沒有共同的「預期決策變化（value of information）」單位；reviewer 6399809651 與 6407619762 也已指出 λ=1 是任意比例／結構性偏向 new coverage。

**實測（`B_action_trace`，10 個決策回合）**

| 序列 | 回合 | G_new | 最佳 G_verify | 比值 | 所需 λ 才翻轉 | 實際選擇 | verify 候選數 / 超閾點數中位 |
|---|---|---|---|---|---|---|---|
| TS2 | 9 | 0.0320 | 0.0004 | 0.012 | 80 | new | 8 / 2 |
| TS2 | 10 | 0.0443 | 0.0009 | 0.021 | 47 | new | 9 / 2 |
| TS4 | 9 | 0.0133 | **0.0176** | **1.32** | — | **verify**（anchor 181→q180）| 8 / 12.5 |
| TS4 | 10 | 0.0133 | 0.0086 | 0.64 | 1.55 | new | 7 / 10 |
| TS5 | 9 | 0.0126 | 0.0072 | 0.57 | 1.74 | new | 8 / 14.5 |
| TS5 | 10 | 0.0325 | 0.0072 | 0.22 | 4.5 | new | 9 / 14 |
| TS13 | 9 | 0.0530 | 0.0088 | 0.17 | 6.0 | new | 8 / 10 |
| TS13 | 10 | 0.0142 | 0.0088 | 0.62 | 1.6 | new | 9 / 10 |
| TS23 | 9 | 0.0531 | 0.0107 | 0.20 | 5.0 | new | 8 / 7 |
| TS23 | 10 | 0.0452 | 0.0107 | 0.24 | 4.2 | new | 9 / 7 |

- 83 個 verify 候選中 **只有 1 個**增益 > 同回合 `G_new`；`G_verify/G_new` 的分位：P10 0.006、中位 0.063、P90 0.29、P99 0.77；每回合最佳值之中位數 **0.23**。
- λ 敏感度：λ=1 → 1/10 回合 verify；λ=2 → 4/10；λ=5 → 7/10；λ=10 → 8/10；TS2 即使 λ=47–80 也不翻轉（見 (b)：TS2 的 fine 分數幾乎不超過 `τ_raw`）。
- 賭注大小：第 9/10 名 anchor 的 `G_new` 僅 0.013–0.053（占 proposal mass 的 1–5%/個）。**兩個決策 slot 能改變的上限只有 ~3–10% 的 proposal mass**；即使策略完美，在 48 個事件的五條序列上可偵測的增量也很小（低檢定力）。
- 標籤：「B 的動作選擇由 gain 縮放決定」**CONFIRMED**（程式＋trace）；「此縮放是錯的/不合理的效用」是設計判斷（SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED，因為沒有任何 λ≠1 的結果）。

### (b) 驗證規則是否過嚴？

規則（`h5_cpu_contracts.py` L17–18、L311–326、L389–415；常數 `BRANCH_RANK_THRESHOLD=0.9`、`EDGE_EXPOSURE_MAX=0.5`）：
1. J：`f>τ_raw ∧ diagnostic_mask` 的連續成分（`h5_recovery_policy.py` L1131–1165）。
2. STABLE：peak 處三個 branch 的 rank 皆 ≥0.9，且 `e≤0.5`。
3. VERIFIED_PAIR（anchor 非 stable）：q 必須有成分，其 peak 與 anchor peak 相距 ≤1 個原時點、q peak 處三 branch rank 皆 ≥0.9，且兩成分區間有非空交集（q 不要求 `e≤0.5`；q-only 不可獨立 admit）。

**逐條件估計**
- **rank≥0.9 的算術**：rank = average-tie 名次/N，N≈25（25–26 個有效時點）→ rank≥0.9 ⇔ **前 3 名**。每個 view 每個 branch 只有 3 個時點可通過 ⇒ **每個 view 至多 ~1 個 component 能通過 rank 閘門**（其餘 component 的 peak 必低於 view 內前 3 名）。B 共 49 個 anchor view（+1 個 q），因此 108 個 J 的通過上限約 49；再乘 `e≤0.5`（有效時點中 56% 滿足）→ 約 25–27 個。實測 stable = **4**（B）；S10 靜態的 BRANCH_ONLY 同樣 **4/110**。→ 觀測通過率約為「結構上限」的 15%。
- **rank 是 view 內相對量**：任何 view（即使全是正常）都有前 3 名；rank≥0.9 只檢查「三個 branch 的峰是否重合」，**不能表達「此 view 是否真有異常」**；而 J 本身（見 (c)/N6）近半數點在 `τ_raw` 之上。→ stable 是「一致性」閘門而非「異常存在」閘門（SUPPORTED）。
- **`f>τ_raw`**：TS2 的 fine 中位數只有 τ 的 0.65（各 view 最大值中位 1.30τ），所以 verify gain 與 J 都極少（超閾點中位 2）；TS4/5/13/23 的 median/τ=1.01/1.11/1.02/0.96，約一半的點超閾，閘門幾乎不篩選。
- **pair 規則實測**：G3（隨機 anchor、10 次 verify）**5 個 component 成功、15 個失敗**（TS2 2/2、TS5 1/4、TS23 2/3、TS4 0/2、TS13 0/9；Wilson 95% CI 11–47%）。B：1 次嘗試、3 個 component、0 成功。p≈0.25 時 P(0/3)=0.42（Beta(6,16) 後驗預測 0.40）。→ **pair 規則並非不可能通過**；全批 `pair_verified==0` 的主因是 B 只嘗試了一個 anchor（1 次）。
- **哪個子條件殺掉**：committed 輸出**無法拆解**——`admit_fine_components` 把「無合格 q peak（含 rank<0.9 或距離>1）」與「交集為空」都計入 `verify_failure`（L398–415），且逐 component 的 rank/e tuple 未保存（只有 G4 的置換 SHA）。→ UNVERIFIED。
- **對真異常的通過率**：需標籤，prelabel gate 之設計即禁止；toy（§2c）顯示在「乾淨單尖峰」下，pair 通過率受偏移影響可由 0.99 降到 0.54–0.71。
- 設計脆弱性：`H5_NO_INCREMENT` 由 `totals["pair_verified_components"]==0 ∨ fine_added_intervals==0`（`h5_recovery_runner.py` L585–650）觸發。該條件讓整個 gate 取決於「罕見事件（pair 驗證）是否在 1 次 verify 內發生」，與 `STABLE_SINGLE_VIEW` 路徑（可新增警示）脫鉤。Type-II 風險：**PLAUSIBLE**。

### (c) Large/Mid/Patch 分歧是不確定性，還是決定性的空間平滑差？

**上游程式（0be0fc5，且 8ab8c16 相同）**
- `clip_vision.py` L33–34：Large=`kernel_size=48`（3×3 patch，stride 1）→ 13×13=169 token；Mid=`32`（2×2）→ 14×14=196；Patch 15×15=225。L/M token 是**同一批 patch token 的平均池化**（`pool_tokens`: `selected.mean(dim=1)`），並非獨立證據。
- `model_utils.py` L62–111：memory 是 `torch.median(mem, dim=0)`（逐維、逐 token index 的 median），query 與**全部**memory token 做 cos 相異度取 min（`row_wise=False`）；`0.5×min`。
- `model_utils.py` L43–59（`harmonic_aggregation`）：對每個輸出 `idx∈[0,224]`，取「mask block 含 **`idx+1`**」的所有 block 做調和平均；而 `make_mask` 的 id 是 **0 起算**（L26 `torch.arange(0, …)`）。
- **代數**：輸出格 `idx=15r+c` 實際聚合「含 patch id `15r+c+1`」的 block，即 (r,c+1)（c<14）或 (r+1,0)（c=14，換列）；`idx=224` 找不到 id 225 → 0/0=NaN。因此 **L、M map 相對 P map 向左（較早時間）位移 1 個 patch=16 px**，並在最後一欄換列。在 w28 view（239 px/27 間隔≈8.85 px/pt）= **≈1.8 個時點**；在 w240 coarse view（1 px/pt）= **16 個時點**。lead 的 CPU 重現（impulse test：M (0,−1) 41/45、L (0,−1) 37/45、其餘為換列；融合峰 argmax 位移中位 −15.5 px）與此一致，我只重導代數、未重跑其腳本。
- `h5_recovery_numerics.py` L21–45（`mask_support`）把 `idx+1` 當作**固定語意**（`output_ids = arange(225)+1`），`H5_NUMERICS_RECOVERY` 只處理 NaN support；reviewer 6407404179 明寫「source is not silently fixed to 0-based alignment」。

**H5 文件是否考慮過？** 只有三處一句帶過：`H5_NUMERICS_ROOT_CAUSE.md` L14（"Other locations use shifted matching"）、留言 6406955112（"suggests a shifted alignment for other patch locations"）、`GX_SOURCE_GEOMETRY_AUDIT.md` L17（"known harmonic idx+1 defect is preserved"）。**沒有任何文件把偏移與 `d(t)`、rank≥0.9、±1 規則或 `G_verify` 連起來。**（grep `idx+1|shifted|off-by|one-patch|左移` 於 research 目錄全部 md/py 與 63 則 Issue #20 留言。）

**Toy 模擬（我的 scratch 計算，非真實分數）**：用 numpy 逐字複製 `make_mask`（`unfold`）與 `harmonic_aggregation`（含 `idx+1`／對照 `idx`），單尖峰（patch 分數 + 高斯 spill σ）、L=3×3 平均、M=2×2 平均，經 `(L+M+P)/3→nan_to_num→bilinear 240→top-25% 欄平均→28 點`；以 `bilinear_valid_support` 重現 **216/240 有效欄與 25 個有效時點**（與 committed 的 216/240、25–26 一致，作為實作校驗）；peak 取官方融合分數的 argmax；rank 在有效時點上計。n=400–3000/格：

| spill σ / 振幅 / 噪音 | 變體 | rank 閘門通過 | stable（含 e≤0.5） | pair 通過（給定嘗試） | peak ±1 匹配 | 峰處 d 中位 |
|---|---|---|---|---|---|---|
| 0.6 / .25 / .02 | as-run `idx+1` | 0.66 | 0.40 | 0.71 | 0.99 | 0.08 |
|  | aligned `idx` | 0.86 | 0.50 | 0.99 | 0.99 | 0.00 |
| 0.6 / .06 / .03 | as-run | 0.49 | 0.28 | 0.48 | 0.88 | 0.08 |
|  | aligned | 0.82 | 0.51 | 0.89 | 0.92 | 0.00 |
| 0.4 / .25 / .02 | as-run | 0.53 | 0.26 | 0.54 | 0.98 | 0.08 |
|  | aligned | 0.84 | 0.52 | 0.99 | 0.99 | 0.00 |
| 0.4 / .06 / .03 | as-run | 0.38 | 0.18 | 0.22 | 0.74 | 0.12 |
|  | aligned | 0.72 | 0.43 | 0.70 | 0.84 | 0.04 |

- L/M 峰相對 P 峰的位移中位數：as-run −2 個時點、aligned 0；as-run 的 `d` 在「完美一致」的訊號上已有 0.08–0.12（aligned 為 0–0.04）。
- **解讀**：決定性偏移 (i) 使 stable 閘門通過率下降約 20–60%（相對）、pair 通過率下降約 30–70%（相對），主要透過「q 峰處三 branch rank 皆 ≥0.9」這一關；(ii) 對「peak ±1 點匹配」影響小（兩個 view 的官方融合峰受相同偏移，偏差大致抵銷），僅在低 SNR 時降低；(iii) 即使 aligned，toy 的通過率（0.4–0.6）也遠高於實測的 4/108，故**偏移不是唯一原因**；真實分數的低 SNR 與多個次峰（上面算的「每 view ≤1 component」結構）才是主因。**toy 的絕對值不具外推意義**；量級不可由 committed 資料辨識（無逐 component 的 rank tuple、無 branch map 值）。
- 另一點：toy 把 L/M 對比度設為池化稀釋（1/9、1/4），融合峰留在 P（位移中位 0 個時點）；lead 的 impulse test（對比相等）給出 −15.5 px。真實融合峰位移取決於 L/M 與 P 的實際對比度，committed 資料無此值。
- **對 `d` 的詮釋**：d=max−min of relative ranks 在「峰重合」時為 0，在「峰錯位 ≥1–2 個時點」時迅速變大；因此 d 同時含 (1) 上游決定性偏移（所有 view 同向、同量）、(2) P 分支的噪音（未池化，對比低而多峰）、(3) 池化/調和平均的對比度差，**不是三個獨立證據的不確定性**。把它乘上 `e` 當「重查價值」，等於以一個上游實作偏差當風險代理。標籤：偏移存在 CONFIRMED（程式碼＋lead 重現＋我的重導與 toy）；對 d 的決定性貢獻 SUPPORTED；對實際 gate 失敗的量級 UNVERIFIED。
- 附帶假說（不屬 H5，但屬「錯層」證據）：w240 coarse 同樣受此偏移（16 個時點），再加 P 的 patch 解析度 16 pt、L 的 48 pt 足跡，**A3 的 w28 定位增益的一部分（top-1% 0.13→0.54）可能來自這些量在時間軸上縮小 9 倍**，而非「更好的決策」。PLAUSIBLE/UNVERIFIED；最小檢驗：用既有 P0 cache（5 條）label-free 地比較「aligned 版 vs 官方版」的 L/M/P 峰位移，再（需授權）算 AP 差。

### (d) 28 點 fine view 是否缺少時間 context？（NAB 傷害、週期）

- **週期事實**（`g2/results_d0/g2d0_find_length_summary.csv`）：ACF `find_length` 中位數 A3=24、AdEx=24（皆每小時取樣、日週期）、Art=288。w28≈1.17 個日週期（A3、AdEx），≈0.097 個週期（Art）。
- **反證**：A3 與 AdEx 週期相同、w28 涵蓋的週期比例相同，但 G1 的 ΔAUPRC 符號相反（A3 +0.245；AdEx −0.163；Art −0.098）。→ 「w28 是否涵蓋 ≥1 個週期」**不能**單獨解釋 NAB 傷害（CONTRADICTED 作為唯一解釋；資料集在事件型態、標籤粒度、序列長度、異常占比上同時不同）。
- **FC 實驗**（保留 context 的唯一一次嘗試）：A3 定位增益完全消失（top-1% .126 vs PL .302），NAB 傷害只略減（ΔM1 −0.033 vs PL −0.041），N2 僅 +0.007（4/11 序列為正）→ 對「context starvation 是主因」不利，但**只測一種幾何**（UNVERIFIED 其他幾何）。
- **隨機窗也傷 NAB**（P1 的 RANDK：Art −0.013、AdEx −0.032）：傷害與「取代式＋moment matching 把 w28 分數換進任何區域」有關，不只是 coarse 選中長事件內部的窗。D0 同樣顯示 NAB 上 random 的 hybrid M1 ≥ coarse-top-K。
- **與 H5 的關係**：H5 的 fine 證據只允許**加**警示、不能否決 coarse，且 NAB 完全 NOT_ASSESSED；H5 的 gate 全部在「view 內相對量」上運作（見 (b)），28 點窗內沒有 normal baseline，無法判斷「窗內所有點都在事件內」。**H5 沒有任何設計成分處理 NAB 的長事件風險，只是預先宣告 guardrail 為 STOP 條件**（`H5_METHOD_CANDIDATES.md` §7）。
- 結論：28 點缺 context 對 **view 內相對 rank 的語意**確有影響（PLAUSIBLE，結構性）；對 **NAB 傷害的因果**證據是否定性的（FC、RANDK、週期反例），標 SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED：傷害與 w28 表示（極端拉伸 8.85 px/pt、patch=1.8 點）＋取代式合併相關，未被分離。

### (e) coarse w240 分數能否選出關鍵 fine view？

| 證據 | 數字 | 解讀 |
|---|---|---|
| D0（A3 100 條；`g2d0_coverage_cost.csv` 我重算）| K=10：point coverage 0.531（R1）/0.540（EWMA） vs random 0.165 / uniform 0.157；K=25：0.832 vs 0.423 | coarse top-K 為 random 的 **3.2×**；但 K=10（16.7% 時間）**只摸到 53% 的 A3 異常點**＝在 ≤2× 預算下任何 fine 政策的 recall 上限 |
| D0 NAB | K=10：event-hit Art 0.667 vs random 0.650 / uniform 1.000；AdEx 0.727 vs 0.482/0.546；hybrid M1 random ≥ coarse-top-K | 在 NAB，coarse 引導**不優於隨機**，且傷害更大 |
| H4 B（5 條 A3，identity fusion，同 M）| S10 raw AP **0.303** vs UNIFORM10 0.083、RANDOM10 0.103、P5 0.197；S10 pooled F1 .482（TP20/FP15/FN28）vs coarse .339（10/1/38）| 選窗確有價值，但 FP 由 1 升到 15 |
| H4 P5 vs S10 | 觀測事件 18/48 vs 28/48；P5 完全丟失 10 個 S10 觀測事件、新增 0 | 以冗餘視角換掉第 6–10 名候選＝淨虧；說明**第 9/10 名仍有事件** |
| S2 ccon | A3 AUC .683（序列內 .689），但「取較高一半」規則−隨機 +0.002 | 候選間的相對次序有訊號，但 A3 上細看 62% 的候選有正 φ_F1，**剪枝得不償失** |

- 對 H5 的含意：決策 slot 只落在 coarse 排名最低的 2 個 anchor（`G_new` 0.013–0.053），**coarse 已經決定了 80% 的視角（前 8 名），而 coarse recall 上限 ≈53%**；H5 的 conditional policy 可改動的只有最邊緣的 20% 預算。標籤：coarse 作為「優先序」CONFIRMED 有效；作為「recall 保證/能找出關鍵 view」CONTRADICTED。

### (f) M12（12 個固定參考窗）與上游 all-window median memory 的差異

- **上游**（`model_utils.py` L62–111；`vision_inference_subproc.py` L69–77）：memory＝該序列全部窗 token 的逐維 median（transductive，含異常窗），query 對全部 memory token 取 min。**coarse w240 在 A3（T=1680）只有 nA=25 個窗**，所以上游 coarse 的 median 本來就只有 25 個樣本、事件密度 1.55/窗；w28 的 G1 才用 237 窗。
- **M12**（`H5_METHOD_CANDIDATES.md` §3.1；`h5_recovery_scoring.py` 的 geometry）：從「23 個 arm 的所有候選聯集 ±3 之外」的 pool 以固定 seed 抽 12；committed `source_geometry` 顯示 pool=78–86（TS4 78、TS13/23 82、TS2/5 86）、被排除 151–159 個窗。→ memory 取自**遠離所有 arm 候選（含 uniform10/random10/K10±1）的位置**，因此對 K10 anomalies 較「乾淨」，但同時是被選過的子集（selection，對 normal 的代表性不保證）。
- **統計量**：逐維 sample median 的變異數 ∝ π/2·σ²/n；237→12 約 **20× 變異（SD 4.4×）**（高斯假設下的量級，PLAUSIBLE；token 維度不獨立）。G2-P0 的實測則顯示：U12/UX12/H12 的局部 raw AP 增益 0.194–0.198 vs F 0.192（逐序列 25 組比例最低 0.656，其餘 ≥0.91），逐窗 argmax 一致僅 0.80–0.82（TS13 僅 0.58–0.72）。→ **對局部 raw AP 不構成可見問題，對逐窗排序有明顯擾動**。
- **「ghost prototype」問題（PLAUSIBLE，未驗）**：逐 token-index 對**不同相位**的窗取逐維 median，得到的向量不對應任何實際影像（A3 日週期 24，stride 7，各窗起始相位不同）。查詢對 memory 的 min 匹配是 position-agnostic（不需對齊），但 prototype 的形成假設了跨窗內容在同一 index 上「對齊」，這對 MVTec 類對齊物件成立，對線圖相位漂移不成立。證據：memory 來源（F/FmK/U/UX/H）幾乎不影響結果＝**memory 內容的資訊量可能很低**（也可能只是 memory 不是瓶頸）。缺少的對照：**跨序列 memory／平坦線 memory／shuffle-memory**（我在 research 目錄 grep 不到任何這類對照）。
- **NAB sparse**：H5/H4/G2-P0 都沒有 NAB sparse 的 H5 結果（NOT_ASSESSED）；P1 文件自己估計 12 窗 memory 在 NAB 約 1.2 窗落在事件內。
- 結論：M12 **沒有被證明**造成額外分佈問題（P0 對 raw AP 反證），但 (i) 它與 G1 full-memory 不可直接比（技術手冊 §3.2 已寫）；(ii) 與 H5 的 `d`/rank/`τ_raw` 這類**對 memory 敏感的相對量**的交互作用沒有被測（GX 顯示 memory 渲染不一致可使 MAD 0.08–0.14 且排序不恢復）。標籤：SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED（影響小於選窗）；ghost-prototype UNVERIFIED。

### (g) 表示/記憶層問題是否被推到決策策略層？

**最強的「是」論證**
1. 增益的來源在表示層：G1 同 memory 設定、同模型下 w28 vs w240 raw AP +0.245；決策層（G2→H5）全部是在**補償其 9.48× 成本與 NAB 副作用**。NAB 傷害在「隨機窗」下仍存在（P1 RANDK）→ 它不是選窗問題。
2. H5 的決策輸入 `d`（含 1-patch 偏移）、`e`（含單側失效欄）、`τ_raw`（≈fine 中位數）、rank≥0.9（view 內相對量）都是**未校準的表示層量**，被賦予「可靠度」語意；每一個都有已知結構缺陷（§2a–c）。
3. 後處理層：EWMA(span 16) 把 w28 的 top-1% 事件比例由 0.542 砍到 0.235（w240 .129→.127），raw→post 的 AP 增益 .245→.064（G1 confirm）；S1/H4/FC 都在這層打轉。
4. 五條 A3、n=18–48 事件，使所有決策層微調（gate、λ、span）都缺乏檢定力，而每次又被拿來設計下一階段（探索污染）。
5. GX 顯示渲染/參考庫幾何對分數有可見影響，rank 不恢復——表示層的穩定性問題尚未解，卻先建立決策規則。

**最強的「否」論證**
1. 預算約束（≤2×）本身迫使「去哪裡看」成為決策問題；D0 的 3.2× 覆蓋與 H4 的 S10 vs UNIFORM（raw AP 0.303 vs 0.083）是真實的決策層訊號。
2. 表示層也被探測過且失敗：FC（非均勻軸）失敗、P0 顯示 memory 不是瓶頸、GX 另開線；決策層是在表示層方案失敗後才進入。
3. H5 設計明確把「表示層量當可靠度」標為待證假說並預登記 NO_ACTION/NO_INCREMENT 退出（reviewer 6400386106）。

**判定**：SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED。*H5 專屬的可靠度閘門*確實是把表示層缺陷推進決策層；*coarse→K10 的選窗*則是合理的決策層、且是整條線唯一有穩定正證據的部分。要判斷「錯層」的決定性實驗是 label-free 的表示層檢查（aligned 版 branch、跨序列 memory 對照、`τ` 校準），而不是更多 gate。

## 3. S1 / S2 重新評估

### 3.1 有沒有過早關閉？

**S1（score→alert）**
- 已測且被否定的僅是 CON+E16、REP+SCAN、CON+SCAN 三個預登記算子（`S1_NO_NOVEL_METHOD_ACCEPTED`，限 C1/C2/C3）。
- **未被測的相鄰設計**（因此「後處理層無解」不成立）：(i) 雙通道（coarse 用 EWMA、fine 通道用 raw/短 span 並以 OR 合併）——H5 的 `DUAL_CHANNEL` arms 設計了但**因 prelabel STOP 從未評估**；(ii) α 與 span 的聯合最佳（S1 把 span 固定為 {16,7,raw}，α 固定 .01 作主判定；G1 confirm 顯示 α=.01 時 B 的 F1 .649 vs A .473，α=.1 時差距縮到 .672 vs .623）；(iii) 評估在 CF（237 次編碼）上，與真實 sparse（僅 5 條）方向並不一致（SP 上 REP+RAW M2' .293 最高；E7 .134）。
- **EWMA 的線性代數**（協定 §1；reaudit C(iii)）：單點尖峰經 span=16 的 EWMA 後峰高約 2/(16+1)=0.12 倍，寬 30–40 點的 coarse 峰幾乎不變，因此「短 span 保尖峰、增加 FP」是必然的操作點移動；S1 §3.4「凡保住 A3 尖峰者在 NAB 增加 FP」是描述性事實，不是 NAB 專屬機制（A3 自己 FP 也由 6 升到 28：REP+E16 vs COARSE+E16）。
- 結論：S1 關閉的是「三個算子」，不是「score-to-alert 層」。**未過早關閉的只有算子；被過早概括的是路線**（原文勘誤 1 已更正）。

**S2（候選層級）**
- 我重算 `s2_candidates.csv`：A3-CF 200 候選中 φ_F1>0 者 **124（62%）**、<0 者 76；NAB 110 候選中 61 個 φ=0；A3 有 68/124 個正 φ_F1 同時 φ_FP>0。→ A3 上「細看多數」就是近最優動作，剪枝（中位數規則）要贏 random 需要極高的精度。
- 動作空間限制：S2 只在 **K10 內**做 2¹⁰ 選擇，路徑固定 REP+E16、α=.01、CF 分數。**從全部 237 窗（或不同 K）選擇的候選層級訊號未被測**；coarse 本身就是一個已使用的候選訊號（D0），S2 的 `ccon` 只是 coarse 分數的二次使用。
- 五個規則的失敗是「在 A3、NAB 雙邊 ≥0.02」這個條件；NAB 僅 AdEx 有 headroom（+0.112），Art 0。**沒有任何證據顯示 NAB 的 headroom 可由 label-blind 訊號抓到**，但同樣沒有證據顯示不可能。
- 結論：STOP 的唯一有效範圍＝「這 5 個規則」。「選擇性細看路線」在 #20 內暫停是合理的工程決定，不是科學否證（S2 amendment R4 已寫）。

### 3.2 corrected oracle 能與不能授權什麼

| 數字（exact pooled oracle；α=.01；REP+E16；K=10；CF；使用標籤）| 值 |
|---|---|
| A3-CF(20)：none→all→oracle | F1 .363 → .523 → **.618**（TP/FP/FN 98/4/117；對照 all 86/28/129）|
| NAB(11)：none→all→oracle | .545 → .465 → **.625**（10/5/7；對照 none 9/7/8）；Art +0.000；AdEx +0.112 |
| A3-SP(5)：none→all→oracle | .339 → .378 → .622（23/3/25）|

**授權（可說）**
- 在該動作空間內，**存在**子集同時提高 TP、降低 FP（A3：相對 all +12 TP、−24 FP）；故「全細看」不是 A3 的最優決策，headroom 為正。
- 「NAB 完全沒有空間」被否定；但 NAB 全部 headroom ＝ 單一資料集（AdEx）的 **+1 TP、−2 FP**。

**不授權（不可說）**
- 不可說「可達成」：1024 子集/序列、用標籤逐序列挑最佳，多重選擇必然偏樂觀；31 序列的 pooled 最佳是 1024³¹ 組合上的 max。
- 不可說「label-blind 可辨識」：ccon 的 within-series AUC .689 但規則−隨機 +.002（NAB −.072）。
- 不可外推到真實 sparse（只有 5 條 A3-SP）、其他警示路徑、其他 α、NAB 的 sparse 實測（無）。
- φ_F1>0 是 Shapley 平均邊際，不是「安全採用」；REP 在每個子集重做 moment matching，候選效應耦合。

### 3.3 哪些 S2 特徵需先算 fine 分數（不能降低 fine 成本）

| 特徵 | 需要的資訊 | 可否用於「是否去細看」 |
|---|---|---|
| ccon | 只用 coarse | 可（但等同縮小 K，Jitkrittum 型 confidence deferral）|
| extent | 只用 coarse | 可（方向與預期相反：A3 AUC .316）|
| agree / fcon / shift | 候選窗內的 **fine 分數** | **不可**——只能決定「fine 已付費後是否採用」，不降低編碼成本（S2 amendment §B.3-6；reviewer 6393576773 P2）|

這與 H5 的 `d·e` 相同：需 fine 分數才能算，所以 H5 的 gate 本質上也是 post-acquisition 的採用規則；唯一能省成本的是 coarse 端訊號。

## 4. 跨階段模式與候選根因

### 4.1 模式

1. **「保住 A3 單點尖峰 ⇒ FP 上升」**：G1（α=.1：FP 81→514；α=.01：22→132）、P1（ALWAYS α=.1 FP 106→360）、S1（NAB REP+E7 FP 7→27）、H4（B-S10 FP 15 vs coarse 1；P5 6）。A3 自己也成立；NAB 的差別在於 TP 不增反減（P1 Art TP 5→4）。
2. **平滑 span × overlap × α 三者耦合**：G1 raw +0.245→EWMA +0.064；FC 的 PL M2<C；reaudit：M2 取決於「全窗 4 重疊 stitch」vs「局部 sparse 插入」（.1062 vs .063–.068）；S1：E7 vs E16 隨 α 翻轉；H4 TS4 post-EWMA −0.149。這三個旋鈕從未被**聯合**地、在同一 sparse 構造下系統化比較。
3. **評估器效應**：Phase R 發現 repo pair-count 與 Orion unweighted 在 A3 一致（0.6141）但長事件計數會膨脹；H4/H5 用 Orion unweighted 的 non-one-to-one 計數；**不限 α 時 F1 退化為 1**（reaudit §A.6）；α=.01 的 pooled 計數極小（H4：TP 10–17/48；F1 差 0.06＝2 TP＋3 FP；FP guard 10 vs 9），guardrail 觸發在 1 個事件的尺度。
4. **探索污染**：A3 TS2/4/5/13/23 先後用於 G2-P0、FC（20 條含）、H3 inventory、H4 設計與結果、S1(SP)、S2(SP)、H5 設計與執行；H5 的 `.9/.5/8+2/λ=1` 在 H4 結果（含 TS4 作「故障探針」）之後才凍結。A3/Art/AdEx 的 31 條在 G1→D0→P1→FC→S1→S2 持續重用。只有 G1 的 80 條 A3 confirm 是 held-out，且只對 w28 vs w240。
5. **surrogate 閘門耦合**：H4（≥.02 AP 差）、H5（pair-VERIFIED≥1、λ=1、`.9/.5`）都以未校準的 surrogate 當 STOP 條件，而後續品質評估被禁止（prelabel）。優點：避免 test-label 洩漏；代價：Type-II（H5 的 STOP 與方法是否有用只有間接關聯）。
6. **流程**：一次性 claim 使 H4 attempt1（`KeyError`）與 H5 attempt1（finite 斷言）**2/2 首輪因工程錯誤報廢**；H5 的結構性 NaN 在首跑才暴露（推論：mock fixture 未涵蓋上游 `idx+1` 的 0/0；PLAUSIBLE），若有不消耗 claim 的真 token dry-run 即可提前發現（流程意見）。

### 4.2 候選根因（標籤）

| # | 候選根因 | 證據 | 標籤 |
|---|---|---|---|
| R1 | EWMA(span=⌊1%T⌋) 線性濾波抹除 w28 的銳利峰，使 raw 增益在警示路徑流失 | reaudit C(iii)：top-1% 0.542→0.235（w240 .129→.127）；G1 M1 +.245 vs M2 +.064；FC PL M2<C | CONFIRMED（現象與線性代數）；與 α、overlap 的因果分解 SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED |
| R2 | coarse 導出的 `τ_raw` 在 fine 尺度未校準（≈fine 中位數；TS2 上則幾乎不超過）| `view_stats` median/τ：0.65/1.01/1.11/1.02/0.96；reviewer 6400386106 預警 | CONFIRMED（觀測）|
| R3 | `G_verify` 與 `G_new` 不可比、λ=1 任意 → 結構性偏向 new | 1/83 候選勝出；λ=2→4/10；兩 slot 賭注僅 ≤10% mass | CONFIRMED（動作選擇）；「因此方法無用」UNVERIFIED |
| R4 | 上游 `idx+1` 造成 L/M 相對 P 的決定性 1-patch 左移 → d、rank 閘門、pair 規則被污染 | 程式碼＋lead 重現＋我的重導/toy；H5 文件從未傳導 | CONFIRMED（偏移存在）；對真實 gate 失敗的貢獻 PLAUSIBLE（量級 UNVERIFIED）|
| R5 | view 內相對 rank（top-3/25）使每 view ≤1 component 可過，且不表達異常存在 | `_average_rank`、contracts L311–326；4/108（BRANCH_ONLY 4/110）| CONFIRMED（結構）；效應量 SUPPORTED |
| R6 | pair 規則過嚴 | G3：5/20 成功（CI .11–.47）；B 僅 1 次嘗試 | CONTRADICTED（作為「已證過嚴」）；過嚴與否 UNVERIFIED |
| R7 | 28 點缺 context 是 NAB 傷害主因 | FC 失敗、RANDK 也傷、A3/AdEx 同週期反號 | CONTRADICTED（作唯一主因）；部分角色 UNVERIFIED |
| R8 | median-of-embedding memory 為「ghost prototype」，memory 內容資訊量低 | memory 來源不敏感（P0）；無跨序列/平坦對照 | PLAUSIBLE（UNVERIFIED）|
| R9 | M12（12 窗）造成額外分佈問題 | P0：局部 raw AP 不敏感；argmax 一致僅 .80–.82；NAB sparse 無資料 | UNVERIFIED（raw AP 面向傾向否定）|
| R10 | coarse 選窗是真訊號，但受 recall 上限 0.53 限制，且在 NAB 不優於隨機 | D0/H4 B/S2 | CONFIRMED |
| R11 | 五條 A3 探索污染使所有決策層判定缺乏獨立性 | 文件自承；§4.1-4 | CONFIRMED |
| R12 | A3 w28 增益部分來自「L/M/P 偏移與足跡在時間軸縮小 9×」而非更佳決策 | `idx+1` 位移 16 pt→1.8 pt；P 解析度 16→1.8 pt | PLAUSIBLE（UNVERIFIED）|
| R13 | 評估器：α=.01 計數極小、non-one-to-one、F1-max 退化 → guardrail 過度敏感 | H4 計數；reaudit §A.6 | CONFIRMED |
| R14 | 決策層被用來補償表示層缺陷（錯層）| §2(g) | SUPPORTED_BUT_NOT_CAUSALLY_IDENTIFIED |
| R15 | 預登記 STOP 與 surrogate 耦合，Type-II 風險 | P(0/3)=.42；STOP 條件 `pair_verified==0` | PLAUSIBLE |

### 4.3 對「轉向原生 image AD」的有限含意
本回顧不能判斷 image AD 是否更有前景（未讀其資料／baseline；PatchCore/WinCLIP 僅依 repo 文件所引名稱，UNVERIFIED_METHOD）。可支持的僅是：最可疑的缺陷多屬**時序線圖特有**（相位漂移下的 per-position median memory、極端水平拉伸、EWMA/α 後處理、事件標籤粒度）；`idx+1` 位移屬 WinCLIP 式 L/M/P 實作，若沿用同一聚合碼會帶入影像 AD（UNVERIFIED_CODE）。轉向前宜先做 §2(c)（aligned vs official）與 §2(f)（跨序列 memory）兩個 label-free 單元對照。

## 5. 無法由 committed 的 label-free 產物評估的項目

1. **逐 component 的 branch rank tuple、`e`、peak 位置**（只有 G4 置換 SHA 與聚合計數）→ 無法拆解 stable/pair 失敗是 rank、edge、距離還是交集；無法量化 `idx+1` 偏移的真實貢獻。
2. **window 質量 `W(k)`、`w_t` 向量**（只有 gain 值）→ 無法直接驗證 `W(k)/W(j)` 比值假設（§2a 的量級推導依賴獨立性假設）。
3. **各 branch map 的數值與對比度**（只保存 parity 摘要）→ 融合峰位移的真實值未知（lead 的 −15.5 px vs 我 toy 的 0 pt，取決於對比度）。
4. **對真異常的 stable/pair 通過率**（需標籤；prelabel gate 之設計禁止）→ P(pass | anomaly) UNVERIFIED。
5. **H5 的 AP/F1/FP/coverage、G3/G3m/G4/OR/S10 的品質差、fine-added 3 個區間的 TP/FP**（`labels_read=0`）→ NOT_ASSESSED。
6. **NAB Art/AdEx 的 sparse（M12）結果**（H5/H4/P0 皆無；FC 有 sparse NAB 衍生 CSV 但 per-window 證據未保存）。
7. **memory 內容敏感度**（跨序列/平坦/shuffle memory）：未做。
8. **λ≠1、不同 `τ`、aligned `idx` 下 H5 的行為**：未做（也不可事後做而稱原 H5 confirmation）。
9. **私有 token cache（每條 ~478 MiB）與原始序列**：不在 repo；我未取得、也不得取得。
10. **GX（renderer/幾何）實驗與 NAB/A4 held-out**：不在本任務範圍。

## 附錄 A：重算清單（來源 → 結果）

| 項目 | 來源 | 結果 |
|---|---|---|
| G_new/G_verify、λ 翻轉 | `h5/results_cpu_recovery/no_label_preflight.json` → `series[ts].prelabel_summary.B_action_trace` | §2a；1/83；λ 翻轉 80/47/0.76/1.55/1.74/4.5/6.0/1.6/5.0/4.2 |
| component 計數 | 同檔 `B_/G3_/G3m_anchor_components`、`BRANCH_ONLY_stats` | B 108/4/104/1/3/0；G3 88/3/80/10/15/5；BRANCH_ONLY 110/4 |
| fine/τ | 同檔 `view_stats`、`coarse_thresholds.raw["0.01"]` | 0.65/1.01/1.11/1.02/0.96 |
| overlap 內 e；有效欄 | 公式 `e=1−min(u,239−u)/119.5`；`bilinear_valid_support` 重寫 | 0.35/0.43；216/240 欄、25 有效時點 |
| H4 | `h4/results_cpu_pilot_attempt2/h4_aggregate.json` | +.0554；+.1654；p=.1875；CI [−.017,.115]；post-EWMA 差 +.0063/−.1493/+.0325/−.0084/−.0002 |
| S2 / D0 | `s2_candidates.csv`；`g2d0_coverage_cost.csv` | 124/76、68、AUC .622/.540/.683/.316/.548；K10 .531 vs .165 |
| toy | 自寫 numpy（未 commit；上游 `make_mask`/`harmonic_aggregation` 逐字複製；seed 20261027）| §2c 表 |

## 附錄 B：主要程式碼位置
上游 `VLM4TS@0be0fc5`：`src/models/model_utils.py` L20–29（make_mask）、L43–59（harmonic_aggregation；`idx+1` 於 L51）、L62–111（few_shot；median L101、min L111）；`src/models/clip_vision.py` L33–34；`src/models/vision_inference_subproc.py` L69–77（HEAD `8ab8c16` 同款）。H5：`h5/h5_recovery_policy.py` L443–505、L545–603、L606–692、L1131–1165；`h5/h5_cpu_contracts.py` L17–18、L311–326、L329–437；`h5/h5_recovery_scoring.py` L467–511、L714–792；`h5/h5_recovery_numerics.py` L21–45、L168；`h5/h5_recovery_runner.py` L585–650。

## 附錄 C：未讀／部分讀取與限制（deviations）
- **未全讀**：`h4/H4_CPU_PROTOCOL.md`、`h5/H5_CPU_PROTOCOL.md`、`H5_RUNNER_*`、`h4/h4_cpu_harness.py`（93 KB，僅核對被引用函式與結果）、`g2/*_harness.py`、`s1_harness.py`、`s2_harness.py`（僅讀 amendment 前段）、所有 `test_*.py`；`h5_recovery_runner.py` 只讀 gate 函式。
- **GitHub**：列出 Issue #20 全部 63 則標題；完整或節錄閱讀 #43、#48、#51、#52、#53、#54、#56、#57、#58、#60–62；#41、#45–47、#49、#50 等僅存檔／看標題。PR #21/#28/#29 本文已讀，PR 內 review 留言 0。
- **無外部查證**：repo 文件所引先例（CrossAD、COGNOS、CGAD、AgentIAD、ProCon…）未獨立查證（UNVERIFIED_METHOD）；本報告未做 web 搜尋。
- toy 假設：L/M＝patch 分數平均、高斯 spill、靜態背景、單尖峰；不是對真實分數的測量。我未重跑 lead 的 impulse test，只重導代數並以獨立 toy 驗證方向。
