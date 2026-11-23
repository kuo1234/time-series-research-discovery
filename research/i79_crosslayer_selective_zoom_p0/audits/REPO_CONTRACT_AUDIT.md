# REPO_CONTRACT_AUDIT — Issue #79（跨層分歧引導選擇性 Zoom）唯讀來源／契約稽核

範圍與限制（先看）：唯讀、只讀 bundle 文字檔（`repo_text_bundle.tar.gz`）。沒有跑模型、沒有下載資料、沒有讀標籤檔。
路徑前綴：`MR/` = `main_research/vlm4ts_o1_temporal_scale/`；`PR76/` = `pr76_next_round_2026_11_13/`；`PR77/` = `pr77_independent_review_2026_11_14/`；`PR78/` = `pr78_ecause_2026_11_14/`。
**上游 VLM4TS 原始碼（`stitch_anomaly_maps`、`multi_scale_aggregation`、`draw_image`、`align_anomaly_vector`）不在 bundle 內**；這些的行為只能引用 `disc_discovery_2026-11-10/subagent_reports/ARCH_dataflow_and_bottlenecks.md`（下稱 ARCH，子代理讀上游 0be0fc5 的轉述，標 second-hand）與 repo 內複本呼叫處。
`mm_score.py` 在 `MR/mm/mm1/`、`MR/paper11_ma_p0/`、`MR/elayer/run/`、`PR77/eread/`、`PR78/ecause/` 的 5 份複本 md5 皆為 `6dc1e95a…`（逐位元相同，本次實測）。
本報告的敘述按使用者偏好以繁體中文撰寫，識別字與檔名保持原文。未能追溯的項目列在文末。

---

## A. 組件清單（緊湊表）

| # | 組件 | 現況 | 契約（file:line） | 狀態 |
|---|---|---|---|---|
| A1 | 多層 token 抽取 | 同一次 forward 內以 hook 取多層，各實驗 ln_post 處理不同；**生產 token 快取只有 final** | `PR77/eread/eread_score.py:24,43-62`（FINAL/PENULT/B9/B6/B3/B6RAW/ID*，B3/B6/B9/PENULT 皆 `ln_post`，L49,57-58；B6RAW 無 ln）；`PR78/ecause/cf_score.py:25-34`（FINAL=`ln_post(x12)`、B6=`ln_post(x6)`，同一個 for-loop）；`PR76/g2/encoder.py:148-167`（B3 hook=`resblocks[2]`，affine-free `_unit_ln` eps 1e-5，L32-34,161；另 B0=conv1，L165）；`PR76/layer_probe/probe.py:26-41`（層 3/6/9/12；raw / shared `ln_post` / unit-LN 三種；形狀 `(4,225,896)`；`B12_shared_ln` 對 final 的誤差閘門 ≤1e-6，L39-41）；`MR/elayer/run/elayer_score.py:27-28`（B6/B9 = `resblocks[5]/[8]` 的 `o[:,1:,:]`，**無 ln_post**；ERRATA E-b `MR/elayer/ERRATA_2026-11-04_Ea_Eb.md:6`）；`MR/mm/mm1/mm_score.py:41-46`（`vit_tokens` 只取 `model.encode_image` 的第二回傳值＝final，ln_post 後、CLS 丟棄、896 維，ARCH row 4b） | DONE（技術上）；PARTIAL（資料：見 E） |
| A2 | patch／像素欄／時間點索引、池化、讀出、縫合 | 完整、已 parity 驗證 | 15×15=225 patch，16 px/patch（ARCH 4a）；L=3×3→169、M=2×2→196（ARCH 5a,5b）；`MR/mm/mm1/mm_score.py:70-77`（`(L+M+P)/3` → bilinear 240×240 → `mu.stitch_anomaly_maps(.,4,0.25)`）；列→欄 = 每欄 240 列取最大 60 個的平均（ARCH 9b；E-LAYER prereg 寫「0.25 row quantile」為名稱錯誤，ERRATA E-a）；縫合 step 60、逐點等權平均（ARCH 9c）；`nwin(T)=int((T-240)/60)+1`（`MR/paper11_ma_p0/p11_common.py:30`）；尾端不足一步的點沒有窗口，`align_anomaly_vector` 線性外插（ARCH 1d,9d）；FIXED harmonic `isin(idx)`（`mm_score.py:24-28`；上游 `idx+1` 錯位，ARCH 5c） | DONE |
| A3 | 正常參考匹配器 | 見 §D(i)、下表 | M0：逐座標 median 原型含自己（`mm_score.py:48-54,93`）；**OEWK = `AP_k3_ovl`**：`d_ijp=0.5·min_r(1−cos)`（r 遍歷 window j 的**全部**token，位置無關，L56-60），`ovl={j:|i−j|>3}`（L29,81；`p11_common.py:31`），取第 `k=min(3,m)` 小（L62-68，`kthvalue`）；窗口須 n≥5 才有 ref；E-CAUSE/G2 的是 **reference-only 無異常 bank**，`d_oewk` 固定 `topk(3)[...,2]`、沒有 k_eff（`PR78/ecause/cf_score.py:60-65`） | DONE（transductive 與 reference-only 兩種合約並存，**不可互換**） |
| A4 | Zoom／細渲染器 | 7+ 種實作，皆在 final token 上評分，**沒有任何一種支援「只選部分 tile」** | 見 §A4 細表 | PARTIAL |
| A5 | 分數校準／融合 | 只有「per-series robust-z（全序列 stitched 向量）」「rank/T」「被選點聯集 moment-matching」三種 | `MR` DX-2 `disc_discovery_2026-11-10/experiments/dx2.py:42-43,58`；E-HYB `MR/ehyb/E_HYB_PREREG.md` §1；G2-P0 `MR/g2/G2_P0_MEMORY_FIDELITY_PROTOCOL.md` §3 步驟 D | PARTIAL（沒有 per-layer、normal-only 校準） |
| A6 | 評估合約 | 見下 | VUS-PR = `generate_curve(lab, score, win, "opt", 250)[7]`，`win=find_length_rank(x.reshape(-1,1),rank=1)`（`disc_discovery_2026-11-10/experiments/pxd1.py:144-146`）；M1 = 零容忍 `average_precision_score(lab, v)`（pxd1.py:146）；E-CAUSE 另報 EVT（事件層 AUROC，±8 點）與 APT（標籤膨脹 ±8 的 AP）（`PR78/ECAUSE_REPORT.md` §2、§3.5）；F1 有 repo 計數與 Orion unweighted 兩種（`MR/README.md` E1 表）；label reader = `g1_pilot_metrics.labels(p["data"], f, an)`（pxd1.py:141；dx2.py:51）；bootstrap 單位：E-READ 為「每 benchmark 內以 series 重抽、再 11 benchmark 等權平均」（`github_threads/pr_77_reviews.md` P0-C）、E-CAUSE 為 30 個 base（3 family×10 seed）分層（`pr_78_reviews.md` A.1）、E-LAYER 為 series／SMD machine cluster | DONE |

「已讀」資料的意義：paper-11 的 492 條（E-READ：245 DEV + 243 HOLD 有標註 = 488 條有標註；DX contrasts n=364+44+80=488）、Yahoo、NAB、NASA、SMD proxy…全部標籤都已被讀過（`PR77/audits/AUDIT_C_PRIOR_EXPERIMENT_TRACE.md` §0 第 5 點；issue_79.md §4 item 7）。**沒有任何已記錄為「乾淨」的 confirm 來源**（AUDIT_C §0.5）；E-READ 的 HOLD 也不是盲測（`PR78/ECAUSE_REPORT.md` §1 第 1 點）。

### A4 細表：每一種 zoom／fine 渲染

| 實作 | 窗長／步長 | 版本數 | 畫布 | y 軸正規化 | 記憶庫 | 縫回方式 | 成本相對 coarse |
|---|---|---|---|---|---|---|---|
| PXD-1 `T60`（`disc_discovery_2026-11-10/experiments/pxd1.py`） | tile=60 點、stride 60、不重疊（L3-4,21,40-42），`nt=len(v)//60` | 1 | 240×240，4 px/pt，`draw_image(..., (240,240),100,('-',1,'*',0.1,'black',(0,1)),'line')`（L37） | **整條序列** detrend+min-max（`mm_common.py:7-9`，pxd1.py:29），`ylim(0,1)`，窗內不重縮放（ARCH 1c） | 同序列**全部其他 tile**，`|i−j|>3`（L102）；`min(len(V))<3` 就 SKIP（L103）；k3（L78） | 每 px 欄→每點平均，**不重疊**，尾端以最後值補（`place()` L86-91） | tile 數 25,533（492 條，`results/pxd1_score_info.json` 加總）對 coarse 窗 24,057（`PR77/eread/EREAD_RESULT.md` §1） |
| PXD-1 `WIDE_*` | 4 tile 串成 240×960，一次編碼，pos-emb interp 或 repeat（L57-66,107-114） | 1 | 240×960 | 同上 | 同上 | 拆回 4 tile | ≈ nt/4 次 forward 但 OOD |
| PXD-1 `W240_1V` | 取快取 w240 token，每 4 窗取 1 窗（L119-121） | 1 | 240×240，1 px/pt | 同上 | OEWK（所有 stride-60 窗） | `place(span=240)` | 0 新 encode |
| DX-2 `ZMEAN/ZMAX_T60_*`（`dx2.py:56-58`） | 同 PXD-1 | — | — | — | — | 兩個**已縫合**向量各自 robust-z（中位數／1.4826·MAD，整條序列，L42-43）後 mean/max | 0 新 encode（重用 PXD-1 向量） |
| E-CAUSE config **C**（`PR78/ecause/cf_render.py:25-28`，`cf_common.py:48-65`） | 60 點畫在 240 畫布 1/4 寬（其餘空白），`xlim=(start,start+239)`；每個 240 窗 4 個 tile | 1 或 4 | 240×240 | 以**參考段**範圍映射到 [0.2,0.8]（`cf_common.py:4,31`） | **reference-only 無異常 bank**（`REF_LEN=2880`，`bank_units` C：每 240 點 4 tile，L61-64） | `unit_points`（cf_score.py:91-95） | 見 §D(iii) |
| E-CAUSE **U** | 60 點先畫 60 px 寬再 `np.repeat(...,4,axis=1)` 最近鄰放大（cf_render.py:28） | 1（stride 60）或 4（step 15） | 240×240 | 同上 | 同上 | `colvec.reshape(60,4).mean(1)`（cf_score.py:92） | 同 B |
| E-CAUSE **B** | 60 點 4 px/pt 重畫（cf_render.py:29） | **V4：每 15 點起一個 tile（`query_units` L59）；V1：start%60==0**（`in_v1` L60） | 240×240 | 同上 | 無異常 bank：稀疏 48 tile（step 60）；`B_DB` 稠密 189 tile（step 15）（cf_common.py:64；cf_score.py:126） | `stitch()` 對 view set 取 mean（cf_score.py:96-102） | CONFIRM：q_B 23,446、b_B 1,440、bd_B 5,670 張／30 base（`PR78/results/confirm/render_CONFIRM.json`），整個 CONFIRM 編碼 141,116 張、1,432.9 s（`score_CONFIRM.json`） |
| E-CAUSE **D** | 240 點 @4 px/pt，240×960，pos-emb 重複（cf_score.py:29） | 1 | 240×960 | 同上 | 無異常 bank | — | 同 A 的窗數 |
| G2-P0/FC/P1 w28 fine（`MR/g2/…`） | w28、stride 7、240 px（G2_P0 protocol §2；8.6 px/pt） | K=10 個候選窗 | 240×240 | 全序列 min-max | 子抽樣 m=12/25 窗或 F=全 237 窗（G2_P0 §2） | 被選點聯集 moment matching、未選處保留 w240 | H4 記帳：25 coarse+12 ref+10 view=**47 張=1.88×**（`MR/h4/H4_CPU_ATTEMPT2_RESULT.md`） |
| G2（PR76）masked-context（`PR76/g2/encoder.py`） | 每個 240 窗 1+2·15=31 views（L189） | 31 | 240×240，`plot_params=("-",1,"*",0.1,"black",(0,1))`（L103-108） | 參考尺度 [0,1] | 33→117 窗 chronological bank | 逐點 | 31× |

**文件與程式不一致**：(1) marker 大小：RAM 分支文件寫 2，程式實際 0.1（ARCH M1；`pxd1.py:37`、`cf_render.py:19`、`encoder.py:107` 皆 0.1）；(2) E-LAYER prereg「0.25 row quantile」vs 實際 top-60 mean（ERRATA E-a）；(3) `PR76/waveform_probe/run.py` 的 y 範圍是 `(-2,2)`，與生產 `(0,1)` 不同（run.py 的 `plot_params`），因此 waveform 診斷與生產渲染不可直接比；(4) E-LAYER B6 無 `ln_post`，E-CAUSE／E-READ 的 B6 有（cf_score.py:34、eread_score.py:57）——PR77 報告稱 ln_post 的實測差約 +0.010（`PR77/INDEPENDENT_REVIEW.md`，摘要引述，未逐行核）；(5) G2 的 B3 用 affine-free unit-LN，不是 `ln_post`（encoder.py:32-34,161）。

---

## B. issue_79.md §4 逐項對照（已做／部分做／未做）

| §4 項 | 要求 | 判定 | 證據 | 不得當成新法的既有工作 |
|---|---|---|---|---|
| 1 | 詳讀 source、盤點 B3/B6/Final cache、index、matcher、renderer、calibration、exclusion、stitch | **本報告＝DONE（唯讀盤點）**；組件本身見 A | A1–A6 | — |
| 2 | prior-art／novelty matrix（2024–2026，讀全文與官方程式） | **PARTIAL（repo 內只有片段）、本審查範圍不含網路** | `github_threads/issue_71.md` 補充留言列 5 篇 2026 多層 CLIP 工作（MLFL、AWAD、TunCLIP、VisualAD、AA-CLIP），標明「僅摘要」；`github_threads/issue_6.md` 列 Lu&Zhang 2026 Sci. Rep.（retrospective top-ρ vs causal gate）、CGAD；`issue_17.md` 列 conformal/uncertainty 方法；`PR76/reviews/LITERATURE_REVIEW.md`、`PR78/audits/PRIOR_ART_DENSITY_TILING.md`、`MR/o1_prior_art_window_scale.md`。**沒有一份處理「rendered-TS 的跨層分歧→ROI 重編碼」**；這不能解讀為不存在，只是 repo 內未查 | two-stage／top-K／budgeted zoom／generic uncertainty gate 本身（issue_79 §1 已承認非新） |
| 3 | 定義 deployable scores（同一 240 影像的 B3/B6/Final 的 normal-only reference 分數、層別校準、ln_post、維度、公平性） | **PARTIAL** | 每層、每記憶規則、每尺度的 label-free 分數已存在：`eread_score.py:112-121`（`<FEAT>\|<MEM>\|…`）；維度 896、ln_post 契約 `probe.py:36-41`；**層別 normal-only 校準未做**：OEWK 的 reference 是同序列、含異常的其他窗（`mm_score.py:81`），唯一的 normal-only bank 在合成 fixture（`cf_common.py:6`、G2 chronological bank）；**跨層分歧分數（如 B3 高而 Final 低）全 repo 沒有算過**；跨視角的 robust-z 融合存在（`dx2.py:42-43`；E-READ `DUAL_MAX`，`PR77/eread/EREAD_RESULT.md` §2） | E-READ `B6|OEWK|P`、`DUAL_MAX`（robust-z max）、DX-2 `ZMEAN_T60_PONLY` |
| 4 | 事前指定最小比較（random/periodic ROI、|diff|/slope Top-K、B3/B6/Final-only Top-K、score uncertainty、固定 ROI/點覆蓋預算、同 bank、padding、phase、zoom 窗長、總 encoded images／GPU wall time） | **NOT DONE（作為整套）**；零件部分存在 | 單層 final coarse top-K：`MR/g2/G2_D0_FEASIBILITY.md` §1（A3 K=10 覆蓋 0.531 vs random 0.165 vs uniform 0.157）、`G2_P1_DECISION.md` §5.1（RANDK、MAXFUSE）；數值 DIFF/Chronos 基線：E-HYB、`PR78/ecause/cf_baselines.py`、E-READ addendum A；**沒有任何 harness 在固定 ROI 預算下比較 B3/B6/Final-only Top-K，也沒有 |diff| Top-K→ROI zoom**；總 image／GPU wall 記帳只存在於 H4/H5（47 張）與 E-CAUSE（141,116 張） | 單層 top-K、random、uniform 已在 G2 做過（w28，不是 60 點@4 px） |
| 5 | label-free routing 與事後 oracle 的區分；「coarse missed／fine-only 能救／Router 是否選中」逐項歸因；±8 與 exact AP 不混用 | **PARTIAL（只有候選層級的近似）** | S2（`MR/s2_candidate_discriminability/S2_DIAGNOSTIC_PROTOCOL.md` §3；`s2_harness.py:8-13,74-80`）：每候選窗的 Shapley φ_F1 當「細看是否有幫助」標籤，檢驗 label-blind 特徵——**唯一一個把路由訊號對上 per-candidate 的「細看結果」的實驗**；但結果量是 event-F1 的邊際貢獻（非「此事件被救回」），fine = w28 full-memory counterfactual，coarse 只有 final 層；P1 的 inside/boundary 診斷（`G2_P1_DECISION.md` §5.3）。E-CAUSE 嚴格分開 AP（精確）與 EVT/APT（±8）（`ECAUSE_REPORT.md` §3.5） | S2 |
| 6 | 前置反例與資訊論限制；至少一個會推翻 H1/H2 的受控合成 fixture（含 amplitude/slope-matched negatives、long-event harm、normal regime drift） | **PARTIAL（零件分散）** | E-CAUSE fixture：14 類事件（SPK1/4/16/64 × LO/HI、STK、REV；`cf_common.py:11-13`）、long-event harm 已量到（R_LONG tile −0.101，`ECAUSE_REPORT.md` §3.5）；G2 fixture 有 slope-magnitude matched 的 flipped motif（`PR76/g2/RESULT.md` 合成段）、MSL_P-10 63.54% clipping；G1A 有 `marginal_shift` 情境（`PR76/results/g1a_*/`）；**normal regime drift 的對照只在非 CLIP 的 P07 合成**（`main_research/issue20_integration_design/execute_once_v3/RESULT.md`：drift FPR 0.414915）；**沒有任何 fixture 同時含 coarse 多層路由＋fine 救回＋amplitude/slope-matched 負例** | — |
| 7 | 精確 P1 計畫（最少 arm、快取、預算、事前主指標／CI／STOP、腳本、因果混淆） | **NOT DONE（本窄化稽核不產出）**；可用現成零件見 §E | §E | — |

---

## C. 既有的 label-free 路由／gating／選擇性第二次編碼／自適應融合嘗試

「單位」欄：S=series 層級、W=window／候選窗層級、P=point／episode 層級、—=無路由。
**回答關鍵問題：沒有任何一個實驗在「per-location（ROI／tile／窗）」層級，用「跨層（B3/B6/Final）」訊號，對上「per-location 的 fine pass 是否救回事件」的結果。** 最接近的是 S2（W 層級，但只用 final 層 coarse、w28 的 full-memory counterfactual、outcome 是 event-F1 的 Shapley 邊際）。所有路由訊號都只用最後一層（或 L/M/P 尺度分支，不是不同深度）。

| 嘗試 | 精確訊號 | 單位 | 判定 | 關鍵數字（原文） | 對「per-location 跨層 router」意味／不意味 |
|---|---|---|---|---|---|
| **E-HYB** `MR/ehyb/E_HYB_PREREG.md` §1；`resultsA/E_HYB_A_RESULT.md` | κ=max(DIFF)/p99(DIFF) 每序列一個值，門檻 θ∈{2,3,5,10}，切換 A0 與 H_max；rank 融合 r(v)=rankdata/T | S（兩個整條序列向量間切換） | `NO_NONINFERIOR_CANDIDATE`；Stage B `NOT_RUN`（amendment B1） | κ 中位數 A3 1.71、SMD 7.79（方向錯）；H_max A3 +0.376、A4 +0.349、NABDEV −0.072、NABU −0.106、ELB_SMD −0.076；只有 dataset-identity router 處處贏 | 意味：series 層級 label-free regime 識別未解；**不意味**任何 per-location 結論；與 final 層 coarse 無關 |
| **P07（Issue #26）cross-scale 尖峰 S−L** `main_research/issue20_integration_design/execute_once_v3/RESULT.md` | prominence-limited fusion／hardgate（局部 vs 全域連續分數）；**非 CLIP、人工生成器** | P（episode 內） | `POINT_MECHANISM_STOP / METHOD_NOT_ACCEPTED / ALL_CONTROL_SAFETY=false` | spike AP candidate 0.059740 vs local 0.377626；hardgate 0.052712；drift FPR 0.414915、unseen_regime 0.266951 | 意味：合成上 gate 會殺掉尖峰且 drift 下誤報高；**不意味** CLIP 結論。任務清單的「P07 cross-scale spike」即此，不是另一個 CLIP 實驗 |
| **PAPER11-SCALE-P0（H-DIL）** `MR/paper11_scale_p0/result/PAPER11_SCALE_P0_RESULT.md` §0,§4,§5b' | 以 GT 事件長度分層（POINT/SHORT/LONG）檢 L/M/P 稀釋；候選 label-free 訊號＝L/P、M/P 分數幅度比中位數 | S | 事前 `DIL_CONSISTENT`；事後 `DIL_CONFOUNDED_BY_SOURCE`；**不提出 adaptive fusion** | 合併 488 條 ρ(L/P 比, SP VUS)=−0.243，逐 benchmark 符號不一（A2 +0.37、NAB_AWS +0.63、SMAP +0.41、A3 −0.06、A4 −0.09、MSL −0.20）；POINT 層 282 全為 Yahoo、LONG 層 121 中 116 為 NAB/NASA | 意味：尺度路由訊號在 series 層級是 Simpson 型；單一尺度不能在兩大家族同時不輸 FULL |
| **S2** `MR/s2_candidate_discriminability/S2_RESULT.md` | 5 個 label-blind 特徵：agree（s_A 與 fine f 的 Spearman，**用了 fine**）、fcon（fine 峰對比，**用了 fine**）、ccon（coarse 置信）、extent（coarse 高分段長）、shift（fine/coarse argmax 距）；outcome＝每候選的 Shapley φ_F1（K=10 候選窗，1,024 子集全列舉） | **W（候選窗）** | `S2_NOT_IDENTIFIABLE_STOP` | 天花板：A3 +0.0955、NAB +0.0260；ccon AUC 0.683（p<0.001）但「中位數規則 − 隨機」A3 +0.002、NAB −0.072；extent AUC 0.316（方向與預設相反）；φ_F1 A3 正 124／負 76；A3 全細看 F1 0.523、只細看高一半 0.430 | 意味：**最接近 per-location router 測試**，結果為：在 A3 上 coarse 置信排序有訊號但轉不成收益（細看幾乎總有益），NAB 的 oracle 天花板本身很小。**不意味**跨層訊號無效（只測了 final 層與 5 個特徵）；agree/fcon/shift 需要先做 fine pass，**不是**可部署 pre-fine 路由 |
| **G2 D0/P0/P1/FC** `MR/g2/*.md` | D0：w240 coarse window-max 取 K=10 非重疊 w28 窗（greedy）；P1：per-candidate coarse 高分段寬度 gate G-W；FC：focus+context 視圖 | W（K=10 候選窗） | D0 `G2_D0_REFRAME`；P0 `P0_APPROX_VIABLE`；P1 `P1C_GATE_FAIL`（gate 100% 通過、從未觸發）；FC `FC_PILOT_STOP` | D0：A3 K=10 異常點覆蓋 coarse 0.531／random 0.165／uniform 0.157，取回 w28 增益 65%（樂觀假設）；NAB K=25：Art −0.056、AdEx −0.125；P0：5 條 A3、1,185 次編碼、F gain 0.1918、U12 比例 1.033；P1 ALWAYS A3 ΔM1 +0.1565、Art −0.0225、AdEx −0.0612，RANDK Art −0.0127、AdEx −0.0319；FC−PL A3 −0.170（0/20 條為正） | 意味：「coarse top-K → fine 重跑」在 A3 點異常有 candidate coverage 與 refine 增益（**候選召回已測，但 outcome 是點覆蓋／AUPRC，不是逐事件救回歸因**）、對長事件傷害；單層 final、w28、n=5–20 條。D0 本身寫「top-k 粗分數挑區域再重跑本身幾乎沒有方法貢獻」（`G2_D0_FEASIBILITY.md` L96） |
| **S1** `MR/s1_score_to_alert/S1_RESULT.md` | 合併規則 CON（證據守恆）、SCAN（多尺度 scan）、REP、E7/E16 EWMA | —（對所有候選一體適用） | `S1_NO_NOVEL_METHOD` | 最強同預算 = REP+E7（A3 F1@0.01 0.566）但 NAB F1 0.545→0.370、FP 7→27；C1/C2/C3 均 FAIL | 意味：後處理層沒有可挑的新方法；不是路由 |
| **H3/H4/H5** `MR/h3/O1_H3_DESIGN_NOTE.md`、`MR/h4/H4_CPU_ATTEMPT2_RESULT.md`、`MR/h5/H5_RECOVERY_CPU_RESULT.md` | H3：逐序列窗口經驗尾校準（1% empirical-null）；H4：固定 P5 support 的多視角平均／MAX／MIN／CENTER；H5：coarse evidence 引導的 8+2 paid views（B/G3/G3m policy）。（H3/H5 的訊號細節我只讀了結果檔標頭） | W | H3 `H3_DESIGN_STOP`；H4 `H4_AVERAGING_HELPS` 但 method screen FAIL；H5 `H5_NO_INCREMENT`（prelabel，AP/F1 NOT_ASSESSED） | H4：5 條 A3，MEAN−OWNER fine-U AP +0.055355（4/5 正）、EWMA AP 0.070300 vs 0.094108、F1 0.366197 vs 0.428571；每 allocation 25+12+10=47 張（1.88×）；H5：108 anchor components、0 pair-VERIFIED、3 fine-added intervals、400 次 paid scoring parity 全過 | 意味：預算化二次編碼在 5 條 A3 上沒有可證實的 increment；**沒有逐事件救回歸因** |
| **proposal_b_risk_budget_gate** `main_research/proposal_b_risk_budget_gate/REVIEW.md`（Issue #17 Phase 0） | 檔案僅頭段讀過：score-only gate（J-joint 分數對 q99 門檻）+ 擬議 ridge 殘差 sentinel | W（1 小時 block） | `B_DATA_OR_BUDGET_BLOCKED`（300×1h normal calibration 不可得） | 4 個 ranking-loss 事件的 joint 分數 0.006535／0.005071／0.007193／0.018490 均低於 q99=0.0461763057；24 個正例 0 個過門檻、2/24 匹配正常過門檻 | 意味：舊 SWaT/P2 retrospective 上 score-only gate 不可能把 loss 事件撈出來；與 CLIP 跨層無關 |
| **Issue #6／#17** | 設計文件 | — | #6 `NOT_EXECUTED / NOT_PLANNED_IN_CURRENT_SCOPE`；#17 `NOVELTY_UNVERIFIED`→Phase 0 BLOCKED | 無實驗數字 | 兩者的 retrospective top-ρ vs causal gate 區分、total-cost 記帳是 #79 必須沿用的合約 |
| **cross_scale_evidence C1** `main_research/cross_scale_evidence/C1_FEASIBILITY_AND_NOVELTY_GATE.md` | active acquisition policy（未實作） | S | `C1_NO_GO_CURRENT_GATE / DATA_NOT_IDENTIFIABLE_FROM_CURRENT_METADATA` | `n_eff,verified=0`；α=.005 需 ≥199 個校準單位 | 意味：selected-I 的 selection-matched calibration 單位不足是資料契約問題 |
| **real_probe（PR76）** `PR76/real_probe/real_probe.py:20-135` | 候選＝既有 OEWK 分數的 argmax（L73-78），寬 12 的插值介入，8 個 sham | P（**1 條序列**：exchange-2_cpc_results） | 事後未得特異性證據；標籤事件外的候選 | 候選落在標註事件外；插值後 P-only 分數上升；事件中點 oracle 診斷分數稍降但在 sham 範圍內 | 意味：**不是 zoom 路由**；只有「候選＝argmax OEWK」且 n=1 |
| **G2 masked-context（PR76）** `PR76/g2/RESULT.md` | 遮蔽深層情境後的 B3 局部形態偏離參考（逐點評分器） | P | `NO-GO` | mean point AP .05684 vs B3-only OEWK k3 .22714、joint numeric kNN .15457、B3/final OEWK 融合 .11877；原 33 窗 bank 只能取 7/8 窗；MSL_P-10 63.54% 被 clip | 意味：固定「B3 局部＋深層遮蔽」scorer 不行；**不意味**跨層分歧作為 ROI 路由無效（不同用途） |
| **DX-2 兩密度融合** `disc_discovery_2026-11-10/experiments/dx2.py:42-58` | 固定規則 ZMEAN/ZMAX = robust-z(w240 OEWK) 與 robust-z(T60) 的 mean/max | S（整條序列兩向量融合，無選擇） | 探索；八個變體事後選 | ZMAX_T60_PONLY−OEWK：Yahoo +0.0798、NAB −0.0364、NASA −0.0377、ALL(488) +0.0056（`results/dx2_contrasts_ci.csv`） | 意味：fine-everywhere 融合在 Yahoo 贏、NAB/NASA 輸；**不是路由**，也不提供 per-location rescue |
| **E-READ DUAL_MAX／TRIVIEW** `PR77/eread/EREAD_RESULT.md` §2；`EREAD_ADDENDUM_B_POSTHOC_TRIVIEW.md` | per-series robust-z max（incumbent ⊕ `B6\|OEWK\|P`）；addendum B：incumbent、B6、T60 三視角 mean/max | S | `DUAL_GO_EXPLORATORY`；Addendum B 描述性 | HOLD TARGET +0.0949、GUARD −0.0096、ALL11 +0.0094；point AP ALL11 −0.0072 | 意味：depth×scale 有互補，且 T60 第二視角比 B6 視角強（post-hoc）；**fusion，不是路由** |
| **E-LAYER（#54/#55）** `MR/elayer/README.md` | 用 B6/B9 取代 A0（M0 記憶、無 ln_post） | — | `STAGE_A_SIGNAL(B6)` → `STAGE_B_HARM` | Stage A A3 +0.0297 [+0.0017,+0.0511]；Stage B −0.0501 [−0.0889,−0.0124]，11/44 | 意味：直接替換有害；ln_post 與記憶規則混淆（ERRATA E-b、AUDIT_C §0 第 2 點） |
| **E-CAUSE** `PR78/ECAUSE_REPORT.md` | 因子歸因（reference-only bank） | —（treatment effect，非路由） | `METHOD_NO_GO / NOVELTY_INSUFFICIENT` | U−C +0.450 [+0.429,+0.472]；B−U −0.012；R_LONG tile −0.101；EVT 總增益 +0.040；14 類中數值 kNN 13 類未被超越 | 意味：fine 的好處只在 ≤4 點事件；高幅尖峰在 ±8 下增益接近 0（定位而非偵測）；**這就是 #79 的「可救回」上限：可救回的幾乎只是 exact-AP 定位** |
| **i38/i40/i42（Stage-2 候選）** `MR/i38_stage2_candidates/I38_RESULT.md`、`MR/i40_lc_zp/I40_RESULT.md`、`MR/i42_stage2_pilot/I42_RESULT.md` | 送入 VLM 的 `detected_intervals`；i42 為時間對齊局部圖（VLM 看 zoom 圖） | W | 描述性／`INCONCLUSIVE` | i42：37 次呼叫、A3 F1 B0 0.468／B1 0.474／B2 0.500，不經 VLM 的 Stage-1 0.526；新增的 13 個區間全是 FP；三臂都沒調整邊界 | 意味：VLM 局部 zoom 在此 pilot 沒有救回事件；與 CLIP 重編碼 zoom 是不同機制 |
| **G1A（PR76）** `PR76/G1A_RESULT.md` | joint-vs-shuffled NCE 兼容性評分 | — | `NO-GO` | nonlinear AUROC 0.97295、MLP 0.97456；對 joint kNN +0.00712 < 預註冊 +0.02 | 非路由 |

---

## D. 由程式契約可證明的結構性障礙

### D(i) 只對選中 5–20% tile 做 fine pass 時，kNN 記憶庫與校準母體各是什麼

1. **記憶庫要編碼別的 tile**。PXD-1 的 fine 分數是 OEWK over **同序列所有其他 tile**（`pxd1.py:102`，`V=[j: |i−j|>3]`），而且 `min(len(s))<3` 就整條序列 SKIP（L103）。若只編碼 ρ 比例的 tile，bank＝被選 tile 本身。以 T=1680（A3 型）為例：tile 數 `T//60=28`；ρ=5/10/20% → 約 1.4／2.8／5.6 個 tile。能互為 reference 的條件是 `|i−j|>3`（相隔 ≥240 點）；而 coarse 路由挑出的 ROI 會集中在同一事件附近（相鄰被排除），所以 bank 通常 <3 → 照 pxd1 的規則整條 SKIP；`mm_score.ostat` 的 `k=min(3,m)`（`mm_score.py:67`）在 m<3 時悄悄改變 order statistic 的意義（m=1 就是最近一個 tile 的最佳匹配，不是「第三近」），分數尺度和 k=3 不可比。
2. **補救只有兩種已存在、都有代價的做法**：(a) 另外編碼一批參考 tile——G2-P0 的 m=12/25 子抽樣 bank（`MR/g2/G2_P0_RESULT.md`：5 條 A3 上保留 0.98–1.03× 增益），成本記帳為 25 coarse+12 ref+10 view=47 張＝1.88×（H4）；(b) 用外部乾淨 bank（E-CAUSE：anomaly-free 前 2880 點，`cf_common.py:6,61-64`）——真實序列沒有 label-free 的乾淨前綴；E-CAUSE 本身就是「reference-only、非 transductive」合約，Reviewer 已指出其與正式 transductive 流程不同（`PR78/ECAUSE_REPORT.md` §4；`pr_78_reviews.md` D）。
3. **校準母體**：現有的跨視角校準都是對**整條序列的 stitched 向量**取中位數／MAD（`dx2.py:42-43`；E-HYB 的 `rankdata/T`）。只有 ρ 比例的點有 fine 分數時，(a) 若用被選點算 median/MAD，母體已被「coarse 高分」選擇過（selection-conditioned），robust-z 的零點與尺度都偏；(b) 若如 G2-P0/P1/S1 在**被選點聯集上把 s_B 的 mean/std 對齊 s_A**（moment matching，`G2_P0_MEMORY_FIDELITY_PROTOCOL.md` §3 步驟 D；`G2_P1_DECISION.md` §2.2），則 fine 分數的振幅資訊被抹掉、只剩被選點內的排序——這已是 repo 的既有合約，會直接限制「fine 分數是否更高」這個訊號。`pxd1.place()`（L86-91）只處理「尾端補最後值」，沒有任何部分覆蓋的缺值語意。
4. **層別 normal-only 校準**：OEWK 的 reference 是同序列含異常的其他窗（`mm_score.py:81`；ARCH 6e），沒有任何一層是 normal-only；因此 issue_79 §4.3 的「各層以各自正常參考校準」在真實序列上**沒有現成契約**（只有 E-CAUSE／G2 的合成 fixture）。

### D(ii) 多層分數是否同一次 forward 免費取得

- **encode 免費**：是。`eread_score.py:43-62`（hooks 在 blocks 3/6/9/11/12，一次 `model.encode_image`，L45）；`cf_score.py:25-34`（B6 與 FINAL 來自同一個逐 block 迴圈）；`encoder.py:148-167`（B3、B0、final）。E-READ 一次 hooked forward 產出 10 個 token 變體，492 條／24,057 窗，GA/GB/GC/GD/GE parity 皆過（`EREAD_RESULT.md` §1）。
- **分數不免費**：每個層都要重做 `pairdist`（`mm_score.py:56-60`，O(n²·N²·D)）與三尺度融合；E-READ 10 變體×2 記憶×8 讀出的總牆鐘 1,752.6 s、peak CUDA 5.22 GB（`EREAD_RESULT.md` §1）。matching 成本隨層數線性增加，與「少花運算」的訴求相反。
- **契約差異**：各層必須在 ln_post（E-READ/E-CAUSE）、無 ln（E-LAYER）、unit-LN（G2）中固定一種；三者數值不等價（見 A 的不一致 (4)(5)）。
- **既有 token 快取不含中間層**：`mmd_tokens_w240`（145 條，5.2 GB）與 `p11_tokens_w240`（347 條）是 final-only fp32 `.pt`（`mm_score.py:45`；`pxd1.py:23`；`MR/i65_point_bottleneck/MG0_PROTOCOL_v1.md:21`；`RO1_PROTOCOL_v2.md:109`）；E-LAYER 只留縫合後分數（`PR77/audits/AUDIT_B_FEATURE_READOUT_CHAIN.md` 末段）。只有 E-READ 的 maps 含中間層（見 E）。

### D(iii) 影像數算術（用程式中的實際常數）

常數：窗 240、step 60（`p11_common.py:4`、`mm_score.py:29`）、tile 60（`pxd1.py:21`）、E-CAUSE 版本步長 15（`cf_common.py:59`）。令 T=序列長度。

| 方案 | 影像數 | T=1680 | 全 492 條 |
|---|---|---|---|
| coarse（240/60） | `int((T−240)/60)+1`（`p11_common.py:30`） | 25（與 H4 的 25 一致） | 24,057（`EREAD_RESULT.md` §1） |
| fine-everywhere，1 版（tile 60、stride 60） | `T//60`（`pxd1.py:40`） | 28 | 25,533（`results/pxd1_score_info.json` 加總，本次實測） |
| fine-everywhere，4 重疊版（step 15） | `(T−60)//15+1`（`cf_common.py:59`） | 109 | ≈4×（約 1.0×10⁵ 級，**僅算術推得、未直接量**） |
| 選擇性 zoom，預算 ρ（1 版，ROI=60 點） | `≈ ρ·T/60` 個 tile（再加 padding 與 bank，見 D(i)） | ρ=5/10/20% → 約 1.4／2.8／5.6 | — |

意義：fine-everywhere（1 版）只比 coarse 多 ≈6%（25,533 vs 24,057），所以 coarse＋fine-everywhere≈2.06× coarse；選擇性 zoom 要比「固定短窗」便宜，必須同時省掉 bank。已有的 bank 記帳是 H4／G2：總 47 張＝1.88×，而 no-cache 的 full-memory hybrid 是 `2nA+nB+K`＝297 張＝5.94×（`G2_P1_DECISION.md` 勘誤，A3 w28 設定；原表誤列 287／5.74×）。**router 的 coarse 多層分數不另增 encode，但 coarse 仍要先跑完整一輪（25 張）**。

### D(iv) 讀出對粗階段 router 定位 60 點 ROI 的限制

- 解析度鏈：patch 16 點；P-only 圖 15×15→bilinear 到 240×240（ARCH 9a）→ 每欄取 60 列最大者的平均（ARCH 9b）→ 4 窗等權平均縫合（ARCH 9c）；窗起點相對 patch 相位 {0,4,8,12}（ARCH R3）。
- 理想 patch 偵測器的點擴散：**P-only FWHM=20 點、FUSED(FIXED)=29.5、ORIG=37 且峰偏 −8**（ARCH 9e，RAN；與 repo P0-C 摘要一致 ±1；這是子代理在本機用 numpy 重現，非 repo 內程式輸出）。L/M 池化是 48／32 px 的平均（ARCH 5a,5b），再經 harmonic 回投，等於對空間尺寸低通。
- 結論（由契約推得）：coarse router 在最佳情況下只能把事件定位到 ≈ 16–30 點；60 點 ROI 約是 2–4 個 patch，ROI 邊界不確定性大約等於 FWHM；若事件靠近 tile 邊界（tile 邊界在 `i·60`，與窗起點同相位），需要 padding（issue_79 §4.4），而 padding 又增加 tile 數。E-CAUSE 還顯示 B/V4 與 V1（1 版）的差別（V4−V1：標準窗 +0.080、tile +0.108，`ECAUSE_REPORT.md` §3.4）→ 單版 tile 的邊界效應不是可忽略的。
- 尾端：最後不足一步的點沒有 coarse 窗，靠外推（ARCH 1d,9d）；PXD-1 tile 也捨去 `T mod 60` 點並用最後值補（`pxd1.py:40,90-91`）。這些點無法被任何 router 選中。
- ±8 與 exact-AP：高幅尖峰在 ±8 容忍下 fine 增益近 0（`PR78` 報告 §3.5：EVT 總增益 +0.040、跨度 +0.228 vs AP +0.450），所以「可救回」的真正內容多半是 exact-AP 定位，router 的 ROI（≈FWHM 30 點）本身已落在 ±8 之外的粗度——這一點限制了 H1 的可測性。

---

## E. 零 encode replay 可重用的最便宜現成產物（kuo 上；路徑 = 文件所述）

| # | 產物 | 位置（來源） | 內容／粒度 | 是否 per-location 的逐層分數 |
|---|---|---|---|---|
| E1 | **E-READ per-scale maps** | `kuo:~/eread_20261114/run1/`（550 MB，`PR77/eread/EREAD_RESULT.md:91`；寫入處 `eread_score.py:117,133`：`maps/<benchmark>/<series>.npz`，**float16**）；目錄 `maps/` 為由 `OUT/"maps"` 程式推得，文件只寫「run1/」 | key `"<FEAT>|<MEM>|<scale>"`，FEAT∈{FINAL,PENULT,B9,B6,B3,B6RAW,ID1,ID3,ID6,ID12}、MEM∈{M0,OEWK}、scale∈{L,M,P}；形狀 `[n_windows, N_s]`（P=225、M=196、L=169），**讀出前（bilinear/top-60/stitch 之前）的逐窗逐 token 距離** | **是**——這是現成的 per-window per-patch、per-layer 分數；全 492 條、24,057 窗 |
| E2 | **E-READ stitched 向量** | `kuo:~/eread_20261114/run1/scores/<benchmark>/<series>.npz`（963 MB；`eread_score.py:132`），`scores_manifest.json`（L136） | float32，每條 161 個 T-長向量，key `"<FEAT>|<MEM>|<scale>|<row>|<stitch>"`（例 `B3\|OEWK\|P\|TOP25\|MEAN`）加 `ORIG`（L116,121,137）；DEV/HOLD 切分：`PR77/eread/eread_split.csv`；序列清單：`PR77/eread/p11_series_manifest.csv` | 只有 per-point（已縫合） |
| E3 | **PXD-1 T60／W240_1V／WIDE 向量** | job `c0608753` 輸出；**已原樣複製**到 `kuo:~/eread_20261114/pxd1_scores/`（492 條）（`PR77/eread/EREAD_ADDENDUM_B_POSTHOC_TRIVIEW.md:16-17`）；原 OUT 路徑不在 bundle（UNKNOWN） | key `T60_FULL/T60_PONLY/WIDE_interp_*/WIDE_tile_*/W240_1V_*`（`pxd1.py:117,121`），stitched 長 T 的向量；tile i = 點 [60i,60i+60)，stride 60、1 版 | **per-point（等價 per-tile）**；是「fine-everywhere」的 final-layer 反事實 |
| E4 | PXD-1 tile 影像 | `OUT/tiles/<bench>/<f>.npy`（uint8，`pxd1.py:41`）；token 未存（`pxd1.py:118` 的 `del tok`） | 4 px/pt tile 影像，可無損重算 | 重新 encode 才有 token |
| E5 | **final-only OEWK 逐窗 token 快取** | `$RUN/mmd_tokens_w240/{A3,NABDEV,NABU}`（145 條、5.2 GB）、`$RUN/p11_tokens_w240/`（347 條）（`RO1_PROTOCOL_v2.md:109`；`PAPER11_MA_P0_PROTOCOL.md:20`）；fp32 `.pt`，約 0.81 MB／窗（`PAPER11_C_BENCH_PROTOCOL.md:138`） | `[n,225,896]` final（ln_post、未 L2） | 只有 final，不含 B3/B6 |
| E6 | DX-1 欄位分數 | 同 DX-1 OUT（job `01fc239a`，`RESEARCH_DISCOVERY_REPORT.md:124`；路徑 UNKNOWN）；`dx1.py:74,79` 存 `col_<rep>_<mem>`＝P 尺度 `[n,15]`（每欄 15 列取 max） | CLIP/PIX/RAWV/RAWD × OEWK/CLEAN（CLEAN 用 GT，oracle） | 每窗 15 欄（final 層） |
| E7 | 合成 fixture 的 token／response | `kuo:~/tsad_next_round_20261113/waveform_probe_v1`（1.05 GB，18 檔，`PR76/waveform_probe/RESULT.md:5-6`）；已提交 `results/waveform_probe_v1/response_maps.npz`（1040×[225]，B3/B6/B9/B12×3 種 LN）；`results/layer_probe_346e53f/tokens.npz`（4 張影像） | **oracle 配對**（clean vs perturbed），y 範圍 (-2,2) | 是，但為 oracle，不是 deployable |
| E8 | MM-2 label-free 分數封存（來自專案記憶 mem_1bba50e4e49d，**不在 bundle，未在本次核對**） | `kuo:/home/p76141495/.claude-science/.claude-science/jobs/bc986ee3-…/out/` | stitched A4/A3/NAB 向量（含 `AP_k3_ovl`、M0） | 只有 per-point |
| E9 | 標籤讀取器 | `g1_pilot_metrics.labels(...)`（pxd1.py:141） | 事件區間 → 逐點 0/1 | 僅作 outcome |

### 一個零 encode replay 的可行輪廓與缺口
- **可做**（0 encode、純 CPU，輸出必須先落盤再讀標籤）：(1) 以 E1 的 `B3|B6|FINAL × OEWK|M0 × P` maps 重做讀出（`eread_score.py:75-94` 的 bilinear→top-60→mean stitch 可原樣重寫；注意 maps 是 float16，parity 容忍須重設）得到 per-layer per-point/per-tile 分數與跨層分歧；(2) 依事前固定 ROI 預算 ρ∈{5,10,20}% 在 tile 網格（i·60）選 ROI；(3) 用 E3 的 `T60_*` 與 E2 的 FINAL/OEWK 向量，定義「fine 是否救回」＝只作 outcome 的 per-tile（或 per-event）差異；(4) 與 random／periodic／|diff| Top-K／單層 Top-K 在同預算比；分開報 exact AP 與 ±8。
- **缺口**：(a) **fine 的選擇性記憶庫契約**——T60 向量是 full-bank 反事實，不是只編碼選中 tile 的結果；真正選擇性需重 encode（tile 影像 E4 可重算；token 沒存）；(b) **T60 的 B3/B6 層**不存在（PXD-1 只有 final）；(c) normal-only 層別校準的母體不存在；(d) 4 重疊版／phase／padding 只有合成 E-CAUSE；(e) 所有真實資料皆已讀，任何結果只能 EXPLORATORY；(f) 逐事件的「coarse missed／fine-only 救回」標籤要在 outcome 端用 GT 另行建構，repo 沒有現成函式（S2 的 Shapley φ_F1 是最近的類比，`s2_harness.py:74-80`）。

---

## 無法追溯／未驗證的項目
1. `~/eread_20261114/run1/maps/…` 與 `scores/…` 的**子目錄名**是由 `eread_score.py` 的 `OUT/"maps"`、`OUT/"scores"` 推得，文件只說 `run1/`；實際檔案是否仍存在、是否被清理未驗證（未連 kuo）。
2. PXD-1／DX-1 原始 OUT 路徑不在 bundle（只有 job id）；`pxd1_scores/` 複本路徑來自 Addendum B 文字。
3. 上游 `stitch_anomaly_maps`／`multi_scale_aggregation`／`draw_image` 的行號不可得；其行為只引 ARCH（second-hand）。
4. H3 的候選訊號細節、H5 的 d·e 與 paid-view policy、`issue20_integration_design` 的 SIMULATION／POINTWISE／P06 的細節、`g1a/`、`i46/i48`、`gx_geometry` 只讀到標頭或結果摘要，未逐行讀；它們在 C 表中只列判定。
5. issue_79 §4.2 的網路 prior-art（2024–2026 論文全文／官方程式）本稽核未做（不在任務範圍且禁網）。
6. `PR77/INDEPENDENT_REVIEW.md` 的「ln_post 差 +0.010」、`PR78/ECAUSE_REPORT.md` 的 EVT 數字取自文件，未重算；`cf_metrics.py` 的 ±8 實作行號未讀。
7. 「≈4×（約 1.0×10⁵）」的 fine 4 版全 corpus 影像數是算術推導，非量測值。
