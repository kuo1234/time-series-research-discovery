# S4_MAIN 研究日誌（主模型，逐步記錄；非最終報告）

## 2026-12-06 環境
- PR #104 HEAD = `bfbb9d9`（與 Stage 3 審查版本相同）；本機分支 `research/stage4-2026-12-06`（worktree `/Users/kuo/Desktop/code/tsrd-core`）。
- 遠端 GB10：Owner 的 vLLM（gpt-oss-120b）原本占滿統一記憶體，CLIP 連 `model.to(cuda)` 都 OOM。Owner 改以 `--gpu-memory-utilization 0.75` 重啟，保留約 20 GB。之後 smoke：256 張 2.0 s、峰值 1.6 GB。規則：每程序 fraction 0.05、最多 2 個 GPU 程序。
- 本機 MPS venv（torch 2.15、open_clip 4.2.2）：84 img/s；與遠端 CUDA 存的 CONF2 tok12 比對，最大絕對差 9.9e-4、最小 cosine 0.99999976。
- 子代理：`openai/gpt-6-luna#xhigh`（OpenCode models 工具列出此 variant；執行環境無法回報實際 variant 遙測）。

## 歷史證據的第一個修正（主模型親自核對）
- E-EXPAND X 的 UCR 70 條（完整長度）：FIXED VUS .225 < TSB-AD MatrixProfile .340。
- MM P3 的 UCR 82 條（完整長度）：OEWK .483、MP .395、逐序列 Pearson .39；逐序列取較佳者的 oracle 為 .587。
- 因此 Stage 3「UCR 上原始 ViT4TS 排序最好」只在「以標註裁切、且數值對照是 m=4」的條件下成立。完整長度下，周期尺度 discord 是強對手，而且兩者高度互補。

## PROTO-12（已曝光 UCR，刻意挑出 FIXED−MP 差距最大的 6+6 條；只用於發想，不作證據）
- 波形觀察：FIXED 勝的是局部紋理異常（雜訊爆發、尖峰、削頂平台）；MP 勝的是準週期訊號中的單一周期形態異常。
- E1：原生視窗 OEWK-P 平均 VUS .628 vs 本機 stumpy MP .386。FIXED 在形態型案例的失敗大多來自 M0 memory（OEWK 救回大半）。依周期縮放視窗（重取樣）.53、相位對齊的位置記憶 .43–.45，都較差。注意：周期縮放用線性重取樣，會吃掉單點尖峰（id_137 .644→.017），這是實作混淆。
- E2：layer-12 每序列 ZCA 白化 W12 .767、W9 .776、X12 .628、純像素 PIX ≈.01。白化在 6 條 OEWK 失敗案例上全部大幅提升，在 ViT 勝的案例上大致持平（id_137 .644→.552）。
- E3（進行中）：id_30 全域置中後「每位置平均」解釋 53.5% 的 token 變異（id_104 為 57%）。只做每位置置中（POS12）：id_30 .25→.622、id_104 .447→.867；全域置中 G12 .370／.398；置中後白化 PW12 .686／.661。→ 效果的主體是**位置成分**，不是一般的 centering／whitening。
- 歷史上測過的是全域 centering（Paper11-C：INCONCLUSIVE，另 5 組 HARM）與全域 whitening（M-G1：NAB +.007 INCONCLUSIVE、A3 +.02）；都在 NAB／Yahoo，不在 UCR，也沒有做每位置置中。

## 假說（待大規模驗證）
- H-POS：ViT patch token 帶有很強、且所有視窗共用的位置成分 π(r,c)。在跨位置最近鄰比對裡，它對「內容相同但位置不同」的正常 patch 加上一個隨相位而變的距離懲罰，墊高正常 patch 的距離，蓋過形態型異常。每序列估計 π 並減去，可以讓比對只看內容。
- H-AXIS：欄位置（視窗內的時間相位）是純干擾，因為視窗起點相對訊號相位是任意的；列位置（數值高低）帶有振幅資訊（ViT 相對 z-normalized MP 的優勢）。預測：只去除欄成分（COL）可以保住振幅敏感度，同時取得大部分增益 → E4 檢驗。
- 風險：位置去偏可能削弱水準偏移與尖峰的偵測（id_137 在白化後下降）；NAB 類資料可能沒有增益（參考 M-G1）。

## E3／E4 完成（PROTO-12，平均 VUS-PR，lab 慣例 sw=100）
- X12 .628｜G12 .659｜DZ12 ≈G12｜ABT8 .685｜POS12 .580｜W12 .767（λ .01/.1/.5 幾乎相同）｜PW12 **.787**。
- POS12 只在部分形態型案例有效（id_30、id_104、id_69），在紋理型案例上大傷（id_2 .946→.410、id_85 .895→.283、id_202 .884→.616）→ **「位置成分是主因」被否證**。H-POS 修正為：效果來自整體譜的等化（白化），每位置置中只是其中一部分，單獨使用有害。
- E4：COL12／ROW12／ADD12 結果混雜（例如 id_124：COL .365、ROW .059；id_104：COL .418、ROW .648）→ H-AXIS 不成立，放棄。
- 一致的代價：id_137（緩慢正弦上的單點尖峰）任何置中／白化都從 .644 降到約 .55–.57。
- 下一步：E6 視圖干擾白化（重疊視窗同內容 token 對估計 Σ_N），E5 DEV-A 分層隨機樣本（label-free 抽樣，seed 202712060101）。

## E6 視圖干擾白化（PROTO-12，0 encode）
- 定義：相鄰重疊視窗（j=1,2,3，起點差 60j）中，同一段時間內容出現在 c 與 c+3.75j 欄；以欄內插取得同內容 token 對，差值 δ 只含視圖干擾（位置、attention 上下文、渲染相位）。Σ_N=E[δδᵀ]/2，shrinkage .1；NWP = 每位置置中後乘 Σ_N^{-1/2}；NW = 全域置中後乘 Σ_N^{-1/2}。
- 平均 VUS-PR：X12 .628｜W12 .767｜NW12 .780｜PW12 .787｜**NWP12 .827**（同 12 條的 TSB-AD MP ≈ .541，不同 VUS 視窗慣例，只作參考）。
- NWP12 在 5／6 形態型失敗案例大幅提升（id_30 .25→.775、id_104 .447→.843、id_215 .029→.637、id_89 .694→.968、id_69 .677→.953；id_124 .167→.591 略低於 W12 .644），紋理型案例接近持平（id_24 −.021、id_198 −.021、id_202 +.015），id_137 −.091（所有白化共同的代價）。
- tr(Σ_N)/tr(Cov z) ≈ .49–.59：約一半的 token 變異是視圖干擾。
- 理論：高斯干擾下，Σ_N 的 Mahalanobis 是「兩個 token 是否同一內容」的似然比最佳度量（WCCN／NAP、PLDA 的同型問題）；context 引起的 token 位移（Stage 1–3 的 halo 通道）正是 Σ_N 的一部分。
- 新穎性線索：DVT（多 crop 同內容分離位置 artifact）、RASA、WCCN／NAP；我們的差異是每序列、閉式、以重疊滑動視窗的免費同內容配對估計干擾度量，並用在跨位置 patch 記憶檢索。

## E5 DEV-A 分層隨機樣本（51 條，label-free 抽樣；T ≤ 40,000 → ECG 族群與 Exathlon／MGAB 因長度沒有入樣）
- UCR（12）：X12 .506｜W12 .696｜PW12 **.731**｜CW12 .698｜POS12 .516。12 條在 W12 下全部提升。
- 非 UCR（39）：X12 .686｜W12 .688｜PW12 .692（平均持平；SMD .494→.334 下降、OPPORTUNITY .171→.281、NAB .572→.649 上升）。
- 與 M-G1（NAB 中性）一致：白化的效益集中在 UCR 類的準週期形態型資料。

## E6 套用到 E5 樣本：NWP 不推廣（重要負結果）
- UCR（12）：X12 .506｜W12 .696｜PW12 **.731**｜NW12 .693｜NWP12 .672。非 UCR（39）：.686｜.688｜**.692**｜.686｜.568。
- NWP12 災難性失敗：YAHOO .897→.192、NEK .850→.159、SMAP .895→.693。PROTO-12 上 NWP > PW 是挑選偏差。
- 解釋（推論）：Σ_N 只含干擾；在「干擾小、但正常內容會變動」的方向上，Σ_N^{-1/2} 一樣大幅放大，使正常 patch 的最近鄰距離被內容變異墊高。短序列（Yahoo 約 20 個視窗）Σ_N 估計更不穩定。總共變異數（≈Σ_C+Σ_N）白化沒有這個問題。
- 決策：領先候選改為 **PW = 每位置置中＋總共變異數 ZCA 白化**；NWP 保留為負結果與機制對照（E7 檢驗 pooled Σ_N）。

## E5 point-level 核對（PW12 − X12，每條序列屬於不同 group）
- UCR（12）：VUS-PR +.225 [.119,.339]（11/1）；AUC-PR +.179 [.084,.282]（9/3）。
- 非 UCR（39）：VUS-PR +.006 [−.031,.045]（19/20）；AUC-PR −.040 [−.094,.004]（17/22）。
- 非 UCR 受損最大的全部是孤立尖峰（Yahoo id_65、WSD id_83／id_26、Yahoo 合成尖峰、NEK 掉線）；獲益的是形態／水準型（NAB id_24 平台延長、OPPORTUNITY 紋理改變）。圖：`nonucr_contrast.png`。

## E7 對照（PROTO-12）
- NWP_self .830｜NWP_shift（錯位 32 點）.798｜PW .787｜NWP_far .781｜NWP_pool（他序列合併 Σ_N）.767。同內容配對有小幅專屬優勢；Σ_N 不是通用的（pool 在 id_124 掉到 .107）。

## E8 設計（E5 樣本；UCR／非 UCR VUS-PR）
- X12 .506／.686｜PW12 k3 λ.1 **.731／.692**｜k1 .723／.661｜λ.01 .724／.699｜λ.5 .710／.661｜PW9 .730／.687｜PaDiM 式（每位置 Gaussian、不做 kNN）.327／.648。
- → k3、λ∈[.01,.1]、layer 12 或 9 皆可；**跨位置 kNN 記憶是必要的**（白化本身不是偵測器）。

## E9 插值 Σ_α=(1−α)Σ_N+αΣ_tot（E5 樣本）
- UCR：α0 .687｜.25 .719｜.5 .733｜.75 .733｜1 .731。非 UCR：.579｜.655｜.682｜.689｜.692。→ 插值沒有額外好處；**放棄 NWP 方向**，PW（α=1）即可。

## S4_MECH（完成）
- CONF2（合成，T=1440、21 視窗；已曝光）：WS VUS-PR BASE .551｜W .521｜PW .513｜NWP .362；weak local AP .471｜.359｜.333｜.110；SHIFT128 inner64 .620｜.987｜.999｜.934；PW point FAR .096（BASE .020）。NWP 增加遠端 halo FAR（33–60 點 +.489）。
- toy：W／PW 對形態周期 AUC-PR +.125／+.123、水準偏移 +.181／+.198；單點尖峰 PW −.305、NWP −.535；雜訊爆發小幅負。
- patch NN（UCR，label-aware 診斷）：W／PW／NWP 讓異常 patch 排序在 11–12／12 條提升（中位 +.08～+.11）。
- **主模型解讀**：白化把 ViT4TS 的偵測重心從「紋理／尖峰顯著性」移到「形態／水準」。合成 fixture 以尖峰為主 → 白化看起來有害；真實 UCR 以形態為主 → 大幅有利。這是「合成資料造成方向偏差」在 token 幾何層次的直接重現。

## E10 兼顧尖峰與形態的嘗試（E5 樣本）——負結果
- VUS（UCR／非 UCR）：X12 .506／.686｜PW12 .731／.692｜PG25 .601／.561｜PG50 .669／.602｜PG75 .718／.669｜MAXZ .560／.694｜MEANR .602／.700。
- 部分白化不單調、比兩端都差；雙通道融合把 PW 的 UCR 增益稀釋掉大半。→ 接受取捨：PW-OEWK 是形態敏感的 ViT4TS，孤立尖峰變弱（誠實報告）。

## E11 截斷秩 PCA 白化（E5 樣本前 39 條）——負結果
- VUS（非 UCR／UCR）：X12 .683／.592｜PW12 .681／.819｜PR32 .562／.609｜PR64 .578／.642｜PR128 .624／.689｜PR256 .649／.765。
- 「尾端雜訊放大蓋過尖峰」被否證：尾端方向帶訊號。尖峰受損較可能是因為尖峰差異落在高變異方向，白化本來就降低其權重——白化固有的取捨。→ 定案：完全白化（shrinkage .1）。

## E12 DEV-A UCR 全部 T ≤ 40,000（76 條、18 組；納入規則在評分前固定）
- group 層級（10,000 次 bootstrap）：VUS-PR X12 .433 → PW12 .658，**+.226 [.153,.306]，18/0**；AUC-PR .434 → .694，+.259 [.162,.364]，17/1；UCR top-1（±100）.574 → .881，+.307 [.151,.478]，10/0（其餘平手）。
- 註：lab 慣例（VUS sw=100、R ≤ 400 參考視窗、P-only readout）；與強基線的同資料比較待 S4_BENCH 官方結果。

## E12b 同資料對 TSB-AD MatrixProfile（TSB_AD 1.5 原始碼複製；find_length_rank=1；lab 指標）
- VUS-PR：PW12 .658 vs MP .330，+.328 [.189,.468]（15/3）；X12 vs MP +.102 [.000,.213]（11/7）。
- AUC-PR：PW12 .694 vs MP .315，+.379 [.214,.538]；top-1：PW12 .881 vs MP .670，+.211 [−.008,.426]；X12 .574 < MP .670。
- oracle max(PW12,MP)：VUS .677（PW12 .658）、top-1 .946；PW12 與 MP 的 group 相關 .25。
- **解讀（推論）**：原本 ViT4TS 與周期 discord 在 UCR 上的互補缺口（歷史 oracle .587 vs OEWK .483），PW 之後幾乎被補起來；視覺 TSAD 在周期形態型異常的盲點主要來自 token 幾何，而非表徵能力。

## E13 DEV-B 內部重現檢查——執行前預先寫下（2026-12-06，DEV-B 任何分數計算之前）
- 方法固定：PW12 = layer-12 P token，每序列每位置置中 → ZCA（λ=.1）→ OEWK-P（k=3，排除時間重疊，R ≤ 400 均勻參考）→ i96 readout；對照 X12、TSB-AD MP（E12b 實作）。lab 指標（VUS sw=100、AUC-PR、top-1）。
- 資料：(a) DEV-B 中 TSB-AD-U `UCR-linked-source` 且 T ≤ 40,000 的全部序列；(b) DEV-B 非 UCR 族群依 E5 規則（每族最多 3 個不同 group、T ≤ 40,000、seed 202712060501）。
- 預期（重現判準）：(a) PW12 − X12 的 group 平均 VUS-PR 差 > 0 且 bootstrap 95% CI 下界 > 0；(b) 非 UCR 的 PW12 − X12 VUS-PR 差 ≥ −0.02（點估計）。若不成立，回到 DEV-A 分析原因，不直接進入確認。
- 結果不得用來修改方法；只作為是否進入凍結確認的檢查。

## E13 DEV-B 結果（判準已預先寫下）——兩項皆通過
- (a) UCR（76 條、13 組）：PW12 − X12 VUS +.185 [.119,.255]，13/0 ✓；AUC-PR +.180 [.117,.243]；top-1 +.148 [.024,.321]。PW12 − MP：VUS +.207 [.021,.389]（10/3）、AUC-PR +.261、top-1 +.142 [−.030,.332]。
- (b) 非 UCR（37 組）：PW12 − X12 VUS +.010 [−.033,.059] ✓（≥ −.02）；AUC-PR −.008。族群：NAB +.32；IOPS −.08、SMD −.08、YAHOO −.04、OPPORTUNITY −.02。PW12 − MP +.344。
- → 進入凍結確認。

## E14 預訓練表徵的必要性（DEV-A UCR，76 條／18 組；group 平均）
- VUS-PR：CLIP X12 .433｜CLIP PW12 **.658**｜像素 PIX .030｜PIX+PW .088｜隨機初始化同架構 ViT RV12 .130｜RV12+PW .102。top-1：.574｜.881｜.044｜.191｜.245｜.168。
- → PW 不是獨立的偵測器；它釋放的是預訓練 CLIP 已學到、但被主導方向蓋住的形態資訊。

## 正式 harness 重現（S4_BENCH `harness_repro_v1.csv`，12 條 DEV-A，官方 TSB-AD VUS-PR）
- 11 條 UCR：PCW − AP_k3_ovl，P-only +.211（11/0）、LMP +.165（9/2）；Yahoo id_65（尖峰）PCW .633 vs .931。

## 預先登記
- `stage4/PREREG_S4.md`（記錄版；Owner 指示不做逐檔 sha 凍結）於 commit `485bf77`（2026-12-06T21:41:46+08:00）push 到 `origin/research/stage4-2026-12-06`，早於任何確認資料 encode／評分。
- Owner 釋放 vLLM 記憶體；GPU 規則放寬為六程序 × fraction .08。另派 S4_LEARN（DEV-A 無標註自監督度量學習 pilot，DEV-B 評估）。

## Owner 建議：RareCLIP 記憶庫＋MemStream 閘門（2026-12-07；Owner 授權主模型自主決定後續）
- 主模型核對原文：RareCLIP 稀有度＝1 − mean（最高 30% 的「對歷史影像最大相似度」）、只保留最近 200 張、等權（文字分支用到輔助資料訓練的線性層，只有稀有度分支 training-free）；MemStream＝DAE＋記憶庫 FIFO、β 寫入門檻、未來方向為加權淘汰。
- 關鍵連結：OEWK 的 k=3 與 RareCLIP／MuSc 的比例式稀有度，是同一個「每參考視窗最小距離」向量的不同統計量；k=3 不隨序列長度變化，可能被重複異常污染。

## E15／E16 中間結果（2026-12-07 01:xx；DEV-A）
- E16 UCR（54 條／12 組）：PCW_x10 − PCW_k3 −.007 [−.025,+.007]；PCW_x30 − PCW_k3 −.041 [−.081,−.003]；raw 比例在 UCR 上有害（x30 .424 vs k3 .527）。
- E15 多事件（28 條／26 組，尚無 Yahoo／WSD）：PCW_x30 − PCW_k3 **+.119 [.066,.176] 24/2**；PCW_x30 − raw k3 +.063 [.025,.102]；raw x30 − raw k3 +.020（不顯著）。
- 解讀（推論）：PCW 讓同類重複異常彼此更像 → k=3 互相解釋掉；比例式稀有度補回。兩者有交互作用。
- **X 選擇規則（在 E15／E16 完成前寫下）**：X ∈ {.05,.10,.30} 中，取 DEV-A 聯集（E12 UCR＋E5 非 UCR＋E15 多事件，依 group 去重、group 等權）上 PCW_xX 平均 VUS-PR 最高者；平手（差 < .005）取較小的 X。選定後以登記修正案加入確認（解封前 commit）。

## E17 光譜位置理論（DEV-A 診斷，讀標註）
- 推導：正常 token ~ N(0,Σ)、異常偏離 δ，kNN 距離下 SNR_raw ∝ ‖δ‖²/trΣ、SNR_white ∝ δᵀΣ⁻¹δ/D；比值 ρ(δ)=(δᵀΣ⁻¹δ/‖δ‖²)(trΣ/D)＝λ̄/λ_i（沿特徵方向 i）。預測：ρ>1（低變異方向）白化有利，ρ<1（高變異方向，如尖峰）有害。
- 結果（異常 patch 對原始 NN 的偏離，前 20 大）：UCR 76 條 Spearman(log ρ, ΔVUS)=.27（p=.018），方向一致 .96（含基礎率）；非 UCR 33 條 .07（ns），一致 .58；全部 109 條 .35（p=.0002），一致 .84。→ **部分支持**：UCR 上可預測方向與大小；非 UCR（尖峰離所有正常 token 很遠，不符小偏離近似）預測力弱。

## 確認評分改為 prereg_plus_rarity（2026-12-07 01:15）
- 為節省約 6 小時，停止 prereg-only run（輸出保留），以同一程式加上比例稀有度臂（raw／PCW × k3、x05、x10、x30）重跑 131 條確認序列；全部 label-free。X 仍依事先寫下的規則只用 DEV 選定，修正案 A1 在解封前 commit。

## S4_BLINDT（盲測，完成；不知道 PW）
- DEV-A 79 組（TSB-AD-U 62、UCR 17），官方 VUS-PR：TSB-AD-U FIXED .674｜rank-2 融合 .670｜OEWK .667｜NUM_m4 .513｜Sub-PCA .508｜多視窗創新 .445｜相位殘差 .398｜MP .365；UCR OEWK .444｜多尺度 discord .391｜OEWK-P .381｜AB-join .327｜MP .314｜rank-2 .277｜FIXED .207。UCR top-1：MP、MSD 11/17，OEWK 10/17。
- 三個候選（multiwindow innovation、prefix phase residual、rank-2 fusion）皆未勝過 anchor；rank-2 在 UCR 反例明顯。→ 獨立支持「簡單融合補不起 UCR 缺口」，也獨立重現「原始 OEWK 在 UCR 上無法明顯勝過 discord」。

## S4_ADAPT（完成）
- P3（C1=R4@0.75，三 seed 平均）在 DEV-A 99 條、59 組：LMP VUS-PR Δ +.006 [−.007,+.019]、AUC-PR +.003；UCR top-1 −.056 [−.167,0]。週期／頻率候選 29 條平均 Δ +.006。→ **P3 在真實資料上沒有正向轉移**；合成 FREQ/FREQX 增量不外推。

## 確認資料（S4_DATA）
- 取得 MCM（60 檔、9 domain）＋PSM（25 channel、單一 system）：81 條但只有 8–9 個獨立組，未達標。主模型決定：MCM 保留為第二確認來源（不同領域、檢驗不傷害）；PSM 不列入主要確認。
- 新增主要確認來源：PhysioNet INCART（75 筆記錄、32 位病患，逐拍註記；以病患為 group）。先凍結建構協定，再 label-blind 取得。

## 已派出的子代理
| 代號 | 任務 | 狀態 |
|---|---|---|
| S4_BENCH | 真實資料共同 harness＋anchor／基線全量執行；追加 OEWK_PC／W／PCW 臂 | 進行中 |
| S4_DATA | Exposure registry、group 分組、DEV-A／DEV-B、來源分類、Seagate、新確認資料 | 進行中 |
| S4_HIST_R | R1–R6、#77–#103、Stage 1–3 重審 | 完成 |
| S4_HIST_O1 | O1 時期真實資料證據整合 | 完成 |
| S4_LIT | 文獻第一輪（完成）；第二輪：位置偏差／白化先例 | 第二輪進行中 |

## E15 完成與 X 選定（2026-12-07 02:xx）
- E15（DEV-A 多事件 194 條／185 組）：raw k3 .763｜raw x30 .793｜PCW k3 .678｜PCW x30 .769｜因果 raw k3 .608、PCW 因果 k3 .337。PCW k3 − raw k3 **−.085** [−.108,−.063]（40/145）；PCW x30 − PCW k3 +.091；PCW x30 − raw k3 +.006（ns）；raw x30 − raw k3 +.031。WSD：raw .784｜PCW k3 .537｜PCW x30 .847；ECG：.556｜.422｜.643。
- → **修正先前結論**：PCW 單獨使用只對單一異常（UCR）有利，在多事件／重複異常序列上有害；搭配比例式稀有度（X=.30）後，相對原始 OEWK 在 UCR、非 UCR 樣本、多事件三類都不輸，是最穩健的單一設定。因果化代價很大。
- X 規則套用（聯集 222 組）：x05 .701｜x10 .727｜**x30 .753**｜k3 .680 → X=.30。修正案 A1 填入並在解封前 commit。

## E18 光譜分割（完成；負結果）
- 依 E17 理論以 λ̄ 切分（高變異子空間保留原始尺度、低變異子空間白化），各自稀有度評分後取 robust-z 最大值。高變異方向約 81–104 個。
- SPLIT_k3 − PCW_k3：UCR −.059 [−.099,−.022]｜非 UCR −.123 [−.204,−.047]｜多事件分層子集（38 組）−.046 [−.100,−.001]。SPLIT_x30 − PCW_x30：−.043｜−.158｜−.064。只用高變異子空間很弱（UCR .343）。→ 放棄。
- 多事件分層子集（每族 ≤6 組，較不被 Yahoo 主導）：raw k3 .695｜PCW k3 .625｜PCW x30 .761｜raw x30 .748 → PCW x30 − raw k3 ≈ +.066（完整 E15 為 +.006，因 Yahoo 占一半）。

## S4_REVIEW R1（openai/gpt-6.2-sol#high）採用的修正（2026-12-07）
1. DEV-B 曾進入選模：PROTO-12 的 6 條屬 DEV-B 的 4 組（id_89、124、137、24、202、85）。撤回「DEV-B 未用於選方法」；E13 排除這 4 組後 PCW−raw +.166 [.096,.239]（9/9 組）。
2. E15：PCW-x30 − raw-x30 −.024 [−.041,−.008]；交互作用 +.060 [.044,.079]。去 Yahoo（89 組）：PCW-k3 −.138、PCW-x30 − raw-k3 +.053、vs raw-x30 −.011（ns）；再去 WSD（47 組）：vs raw-x30 +.031 [.007,.056]。「三類都不輸」只對 raw-k3 的點估計成立，不是四臂最佳。Yahoo E15 中 16 條檔名帶 Synthetic、81 條 WebService，不可整體稱為合成。
3. E12b oracle 計算口徑錯：逐序列取大再組平均＝.689（PCW .658），缺口 +.030 [.012,.053]；DEV-B +.064 [.008,.149]。「幾乎補起」改為「縮小」。
4. E14 隨機 ViT 保留了預訓練 Q/K/V（open_clip Attention 的 in_proj 只在 _reset_parameters()）→ E14b 以完整重設、兩個 seed 重做（只剩 token 路徑外的 proj 未變）。
5. E17 組級：UCR Spearman .069 [−.40,.54]、非 UCR .065、混合 .374（混合有族群組成混淆）→ 降級為「標註輔助的假說生成」，無穩健組級支持。
6. A1 commit（17:37:25 UTC）晚於含 x 臂的 label-free 確認 runner 啟動（17:25:39 UTC）：A1 是「解封與確認指標前」登記，不是「確認評分前」。未用任何確認分數或標籤選 X。
7. MCM 有 2 條（purchase-01、unavail-01）與 DEV 有局部相似連結 → 報全樣本（登記）與移除兩條的敏感度。
8. 「0 成本」改為「0 額外 encode、0 訓練」；Yahoo id_65 官方數字 P-only .608、LMP .657（.633 是兩者平均）。
9. 比例式稀有度實作的 float32 ceil 問題：X=.30 時 1–1,500 中有 61 個 m 多取 1 個參考；E15 6/194、E16 2/115 條受影響，確認資料 131 條無影響。
10. E15「因果」只限參考時間，仍用整段 Own／PCW 統計量，不是真正的線上成本。
11. 新穎性：MuSc（ICLR 2024）§3.2 的 interval average 預設即 30%，幾乎就是比例式稀有度；ACR 已在 zero-shot AD 用測試批適應性置中。
12. S4_BLINDV 尚未完成，不能寫「兩位盲測代理六個候選都敗」。

## 確認結果（INCART／MCM；解封 2026-12-07 08:0x，評估器 commit 9d51c05 早於解封）
- 評估數：INCART 12 筆／10 病患（50 筆前綴 eligibility 排除、13 筆無正標籤）；MCM 50 條／8 domain（6 條無正標籤）。
- H1 ✗ PCW k3 − raw k3（INCART）−.043 [−.128,+.039] 4/6｜H2 ✗ PCW k3 − FIXED +.120 [−.026,+.290]｜**H3 ✓** PCW k3 − MP +.177 [.063,.318] 9/1｜H4 ✗ MCM PCW k3 − raw k3 −.078 [−.124,−.028]｜H6 ✗ PCW x30 − raw k3 +.067 [−.001,+.146] 6/4｜H7 ✗ +.109 [−.038,+.273]｜H8 ✗ MCM −.053 [−.102,−.002]。
- 描述（INCART／MCM，VUS-PR）：FIXED .118／.537｜raw k3 .280／.533｜raw x30 .317／.562｜PCW k3 .238／.455｜PCW x30 .347／.480｜PCW x30 LMP .355／.473｜PC-only .343／.197｜MP .060／.162｜Sub-PCA .149／.471｜NUM_m4 .080／**.659**。
- 描述對比：INCART raw k3 − FIXED **+.162 [.029,.339] 10/0**；raw k3 − MP +.220；raw x30 − raw k3 +.037 [−.033,+.124]；PCW x30 − raw x30 +.030 [−.001,+.069]。MCM raw x30 − raw k3 +.029 [−.012,+.088]；PCW x30 − raw x30 −.082 [−.141,−.024]；raw k3 − MP +.371。
- INCART 操作點：事件召回 FIXED .543｜raw k3 .699｜PCW x30 .764；point FAR .012｜.046｜.067；false ep/1k .698｜.803｜.671。
- **判讀**：PCW 的增益沒有推廣到這兩個外部來源（ECG 重複異常拍、雲端 KPI 尖峰），和 DEV 上 PCW 在多事件／尖峰型資料有害的證據一致。PCW 是 UCR 類單一形態異常的範圍性改善，不是通用改善。OEWK 相對原始 ViT4TS（FIXED）的增益在 INCART 獨立重現（描述性）。偏差見 `CONF4_DEVIATIONS.md`。

## E14b 完全隨機 ViT 對照（修正 E14；76 條／18 組）
- 重設檢查：152 個參數張量中只剩 `proj`（ln_post 之後的影像投影，不在 patch token 路徑上）未變。
- VUS-PR：CLIP raw .433｜CLIP PW .658｜RV seed1 .131／PW .122｜RV seed2 .128／PW .125；top-1 .574｜.881｜.291／.174｜.296／.170。CLIP_PW − mean(RV_PW) +.535 [.421,.639] 18/0。
- → 「需要預訓練表徵」在正確的隨機對照下成立；未測其他預訓練 backbone（Owner 指示不換 backbone），不能稱「CLIP 特有」。

## S4_BLINDV（盲測，完成）
- DEV-A 33 組（UCR 17、TSB-AD-U 16），官方 VUS-PR：RP row/col .468｜OEWK-LMP .461｜RGB level/slope/curvature .424｜MP .292。RP − OEWK-LMP +.007 [−.061,+.073]；UCR top-1 RP 12/17 vs OEWK-LMP 8/17，+.235 [.059,.471]。
- → 盲測代理獨立找到「把周期／狀態關係變成密集影像紋理」的 recurrence plot 表示，在 UCR 單事件定位上有訊號；列為後續方向（可與 PCW 結合）。

## S4_SELECT（完成，負結果）
- 每序列合成注入（6 種，值域內）→ 注入區間 AUC-PR 為代理，從 raw／PCW × k3／x30 選一。DEV-A 153 條／93 組（= E18 清單）：選擇器 .665 vs 最佳固定 PCW-x30 .716，−.051 [−.082,−.023]；逐序列 oracle .763。UCR、非 UCR 都輸各自最佳固定臂；多事件 −.036 [−.078,+.000]。12,285 forwards（本機 MPS）。
- → 適應性有空間（oracle − 最佳固定 ≈ .047），但合成注入代理選不準；這也是「合成資料引導方向」的另一個例子。

## E19（探索，DEV-A E18 清單 153 條／93 組）：recurrence plot × PCW × 近鄰統計
- 動機：S4_BLINDV 盲測代理獨立提出 soft recurrence plot（R_ij = 1 − exp(−|z_i − z_j|/.10)），UCR top-1 有訊號但 VUS-PR 未確立；PCW 的增益假說是「細微周期形態差異落在低變異方向」。RP 把周期／狀態關係轉成密集紋理，兩者可能互補。
- 設計：Own(x) 同折線圖；240 點視窗、stride 60；uint8 灰階 RP；同凍結 CLIP layer-12 token；同 OEWK 每參考視窗距離（R ≤ 400、排除時間重疊）；readout 依 BLINDV 為 patch grid 的列／行平均。臂：RP_RAW_k3／x30、RP_PCW_k3／x30；折線圖對照取 e18_split_all.csv 同清單。
- 判準（事前寫下）：主要看 RP_PCW_k3 − LP_PCW_k3 與 RP_PCW_x30 − LP_PCW_x30 的組級 CI；分層 UCR／非 UCR／多事件；另報逐序列 max 的互補 oracle（不是可部署方法）。這份清單已曝光且用於選 X，結果只作探索。
- E19 結果（153 條／93 組，lab VUS-PR sw=100，組級 bootstrap 10,000）：
  - RP 對折線圖（LP）：RP_RAW_k3 − LP_RAW_k3 全體 −.044 [−.080,−.009]；UCR +.069 [−.005,+.155] 12/6；多事件 −.025；非 UCR −.112。RP_PCW_k3 − LP_PCW_k3 全體 −.128 [−.173,−.085]（UCR −.080、多事件 −.089、非 UCR −.176）；RP_PCW_x30 − LP_PCW_x30 −.168。→ RP＋PCW 結合為負結果。
  - **交互作用在 RP 上重現**：RP_PCW_k3 − RP_RAW_k3：UCR +.077 [.035,.121] 14/4、多事件 −.134 [−.217,−.059]、非 UCR −.058 [−.105,−.015]。RP_PCW_x30 − RP_PCW_k3：UCR −.114 [−.162,−.071]、多事件 +.088 [.024,.158]。方向與折線圖完全一致 → 「幾何 × 型態」與「近鄰統計 × 型態」不是折線圖渲染特有。
  - 互補 oracle（逐序列取大，非可部署）：max(LP_PCW_x30, RP_PCW_k3) − LP_PCW_x30 全體 +.027 [.015,.041]、UCR +.085 [.040,.136]。
  - 限制：同一份已曝光、已用於選 X 的清單；RP 實作與 BLINDV 不同（Own 正規化、uint8 量化、R ≤ 400、本機 lab readout）。

## E20（等近鄰數分解，探索）——2026-12-07 啟動
- k3→x30 同時改「近鄰數」與「階次→平均」；E20 在同一距離向量上做 2×2：k3（階次, 3）、m3（平均, 3）、o30（階次, ⌈.3c⌉）、x30（平均, ⌈.3c⌉），外加 xall（全部平均）。清單：E15 多事件 194＋E18 的 UCR 75、非 UCR 20（共 289 條／222 組）。parity：與 E15 的 k3、x30 逐值一致；遠端 CUDA 與本機 MPS VUS 最大差 1.4e−4。
- 依 Owner 要求，本機 E20 在 41 條後停止，其餘 248 條移到 kuo（slot4／slot5，lab.py 以環境變數切到 CUDA）。

## E21 規則凍結（2026-12-07T05:36:35Z，任何 E21 數字之前）
- 統計量（label-free，每個 token 空間各一）：s_w^stat = 視窗 w 的前 10% patch 分數平均；ratio_w = s_w^x30 / s_w^k3；top = s^x30 最大的 max(3, ⌈.01n⌉) 個視窗；**RR = median(ratio over top) / median(ratio over all)**。預期：重複或長異常 → RR 高（k3 被自身副本解釋）；唯一異常 → RR 低。
- **主要路由 R1**：PCW 空間內，RR_PCW < τ → PCW-k3，否則 PCW-x30。τ 只在 DEV-A（E20 清單 289 條／222 組，指標取 E20）上選：候選為 DEV-A RR_PCW 的 5%…95% 分位（步長 5%）；目標為組平均 VUS-PR 最大；若有平手的高原，取高原中位的候選。次要 R2：RAW 空間 raw-k3 vs raw-x30（同法）。
- **DEV-B 評估**（234 條／170 組，多事件依 E15 規則重建＋E13 清單）：主要對比 R1 − PCW-x30（DEV-A 最佳固定臂）；另報 R1 − PCW-k3、R1 − raw-k3（OEWK）、oracle max(PCW-k3, PCW-x30) 的缺口補回比例；分層與排除 PROTO 4 組的敏感度。
- 判準：DEV-B 上 R1 − PCW-x30 的 95% CI 下界 > 0 → 值得外部確認；點估計 > 0 且補回 ≥ 30% oracle 缺口 → 弱支持；否則負結果。DEV-B 有 4 組曾進入選模（PROTO-12），不是乾淨確認。
- 相關先例：Ma, Zhao & Akoglu（2023）的內部評估策略回顧（多數無效）；kNN 偵測器 k 值與「遮蔽效應」（clustered anomalies masking）；MuSc 的 interval average。

## S4_LIT 第 4 輪（文獻，2026-12-07）
- E21：本次檢索未找到完整規則（同一 token 幾何下 x30/k3 比值、top 窗／全窗中位數比、逐序列路由）的直接先例；構件有先例：無監督內部選模（Ma, Zhao & Akoglu 2023；AutoUAD ICLR 2025；MetaEns ICML 2026；Idan 2024）、adaptive k（Niihori et al. NeurIPS 2025 的 deep-kNN selective inference 指出「逐點取使分數最大的 k」是常見 heuristic）、比例聚合（MuSc、PatchEAD）。
- **措辭修正（不改規則）**：RR 在推論時不讀標籤，但 τ 以 DEV-A 標註的 VUS-PR 選出 → E21 應稱「測試時 label-free 路由、開發集監督校準」，不是完全無監督選模。
- 未測候選（0 新 encode）：(1) 逐 patch 距離曲線 knee 的局部尺度選擇；(2) E21 RR 的參照集 block-subsample 穩定性閘門；(3) 互惠鄰居支持度；(4) LOF 式局部密度比。依 E20、E21 結果決定是否執行。

## E20 執行紀錄（2026-12-07）
- 遠端（CUDA）完成 241 條、本機（MPS）41 條；遠端 encode 45,412 forwards（本機 cache 未傳輸），已記 ledger。
- **I/O bug**：第一次遠端啟動（每條約 6.5 分鐘，瓶頸是多事件序列的 VUS-PR，單次可達 26 秒）在重啟改用 spawn 指標 worker pool 時，新程序以同名檔案覆寫了 `e20_sr*.csv` 與 `e20_r*.log`，第一次啟動完成的 7 條（Stock 16/18、TAO 3、TODS 1/7/8/9）結果遺失。修正：E20、E21 的輸出改為「續寫既有檔案、跳過已完成序列」，不再覆寫（E21 凍結規則未變）。7 條以遠端 CPU 補算（token 已在 cache；權重路徑停用，確保 0 encode），寫入 `e20_sc0.csv`。
- 本機算的 41 條 token 不在遠端 cache → S4_ROBUST 的 cache-only runner 跳過 39 條；已授權 S4_ROBUST 以 ≤18,000 forwards 把這批補進共用 cache。

## E20 完成（289 條／222 組；fail-closed 通過）
- 輸出：`e20_all.csv`、`e20_contrasts.csv`、`e20_analysis.txt`。全體 VUS-PR：RAW k3 .728／m3 .722／o30 .737／x30 .746／xall .731；PCW k3 .681／m3 .659／o30 .708／x30 .753／xall .755。
- 近鄰數 × 聚合交互作用 I=(x30−o30)−(m3−k3)：RAW +.014 [.006,.023]、PCW +.067 [.044,.090]；幾何 × 近鄰數 × 聚合 I_PCW − I_RAW +.052 [.033,.073]（222 組）。分層見 `e20_analysis.txt`。
- E15 parity（R3 §3.4 更正）：k3 逐值一致；x30 除 `178_SMD_id_1`（VUS 差 .0013，可能來自整數 ceil 修正）外一致。

## S4_REVIEW R3（網頁版 GPT，Owner 轉交；審查 commit 0248350）——全部採用
- 原文：`reviews/S4_REVIEW_R3.md`。E21 執行前必須修正的 11 項 → 下方「E21-A1 修正案」；最終報告類修正（§0/§3/§10/§14、PR 描述、M3 的 RAW 臂 13 次接納、線上 PCW 門檻失效降為未隔離假說、E19 主張限縮到多事件分層的 geometry×statistic 交互作用、E14b 標題、E17 基礎率、E15 Yahoo/WSD 敏感度、INCART episodes 表、MCM app1-01、638/630 對比、D1/D3/D5、Long-Term AF 組數）留到最終報告統一處理。

## E21-A1 修正案（2026-12-07T07:37:56Z；E21 尚未產生任何數字——e21_router.py／e21_analyze.py 從未執行，保留為原始凍結紀錄 commit ef05353）
依 R3 §1–§2、§12 修正；新程式 `e21a_router.py`、`e21a_analyze.py`、`e21a_toy.py`。原 E21 的主要對比、τ 的選法精神與判準層級保留。
1. **計數更正**：清單 523 條全部符合 split manifest、DEV-A／DEV-B 無共用 group；DEV-A 289 條／222 組；**DEV-B 234 條／169 組**（原寫 170；G3af99c13d1c1 跨 MULTI／NONUCR）；排除 PROTO 4 組後 188 條／165 組；PROTO 4 組占 DEV-B 46 條，全部在 UCR 分層（46/76）。
2. **單一計算路徑**：E21-A1 在 DEV-A 與 DEV-B 都由同一次計算產生 RR 與 RAW／PCW × k3／x30 的 VUS-PR、AUC-PR；τ 只用 E21-A1 自己的 DEV-A 指標。與 E20 的 parity 只作診斷。
3. **完整性 fail-closed**：每個清單項目必須恰有一筆結果（status = ok 或 no_positive），group／split／stratum／crop 與清單及 manifest 一致、視窗數與 T 一致、四臂兩指標皆有限；任一不符 → 不選 τ、不輸出任何 DEV-B 數字（`e21a_decision.json` status=INVALID_INCOMPLETE）。
4. **分片與續跑**：分片＝sha256(name) mod N（不可變）；逐序列 JSON／NPZ 以 tmp＋rename 原子寫入；已存在的結果不重寫；不再用 CSV 覆寫或 drop_duplicates 掩蓋缺列。
5. **退化防護**：ok 視窗 = 有效參考數 c ≥ 1、s^k3 > 1e-6、皆有限；n_ok < 10、中位數 ≤ 1e-12 或非有限、PCW token 非有限 → RR 無效；中位有效參考數 ≤ 10（此時 ⌈.3c⌉ ≤ 3，x30 ≤ k3 為結構性）→ 標記 structural。**無效或 structural 一律走 fallback = PCW-x30**（主要對比的比較臂，因此不貢獻增益）。不再把無參考的 +inf 轉成 0 進入 RR。
6. **Top patch**：ceil(.10×225) = **23**（原程式 round 得 22，與凍結文字不符；以文字為準）。另存有效參考數、⌈.3c⌉、ntop、top 視窗占比、top 視窗彼此重疊比例、分子分母中位數。
7. **τ 選擇**：候選 = DEV-A 有效 RR 的**組加權**分位數（每組總權重 1）q5…q95（步長 5），加上兩個固定政策 ALWAYS_X30（= PCW-x30）與 ALWAYS_K3（= PCW-k3）；在 DEV-A 上產生相同路由的候選合併。目標 = DEV-A 組平均 VUS-PR。最大值（容差 1e-9）若包含固定政策 → 選固定政策 → 判定 NEGATIVE_DEGENERATE_TAU；否則取最大值中最長的連續區段，區段等長時取中點最接近 q50 者，再取該區段中點（偶數取較小者）。
8. **RR 的反方對照（只作診斷，不得換成主統計量）**：RRk（以 s^k3 選 top）、RRsym（以 √(s^k3·s^x30) 選 top，對分子分母對稱）、RRrand（200 組同大小隨機 top 的虛無分布，RR_pct = P(RRrand < RR)）；在 DEV-A／DEV-B 報各統計量預測「PCW-x30 > PCW-k3」的 AUROC 與組級 Spearman。合成機制對照 `e21a_toy.py`：S4_ONLINE 同樣的 3 段 DEV-A 正常前綴與 60 點型樣，none／single／repeat5；事前預期 PCW_RR(repeat5) > PCW_RR(single) 於 3 個來源都成立（n=3，只作機制描述）。
9. **主要判決寫在程式裡**（`e21a_analyze.py` → `e21a_decision.json`），唯一主要對比：DEV-B 全體、PCW 路由 − PCW-x30、VUS-PR、組級 paired bootstrap 10,000（seed 202712070211）。
   - **層級 A（路由假說）**：τ 為固定政策 → NEGATIVE_DEGENERATE_TAU；95% CI 下界 > 0 → SUPPORTED；否則點估計 > 0 且 oracle 缺口絕對值 ≥ .01 且補回 ≥ 30% → WEAK_SUPPORT；其餘 → NEGATIVE。
   - **層級 B（是否值得外部確認，全部成立才算）**：A = SUPPORTED；點估計 ≥ **δ_min = +.015**（約 DEV-A oracle 缺口 .048 的 30%，於任何 E21 數字前決定）；排除 PROTO 後 CI 下界 > 0；路由 − PCW-k3、− RAW-k3（OEWK）、− RAW-x30 的點估計皆 ≥ −.010；沒有任何分層的路由 − PCW-x30 之 CI 上界 < 0。
   - 次要（只報告、不得在主要失敗後替代）：RAW 路由、AUC-PR、分層、oracle 缺口與補回比例（分開存絕對值）、診斷統計量、toy。
10. **選樣聲明**：DEV-B 多事件層依標籤事件數（≥3）選樣，是宣告過的標籤相依開發期研究；「多個標註區間」不等於「同形態重複」。DEV-B 有 4 組曾進入選模，不是乾淨確認。E21 只在 PCW-k3 與 PCW-x30 間選擇，不處理「是否該用 PCW」。
11. 原始凍結規則（上方「E21 規則凍結」段與 commit ef05353）不覆蓋；本段為其具名修正案。執行順序：本修正案與程式 commit → toy → 全清單（DEV-B 先、DEV-A 後）→ `e21a_analyze.py`。

## R3 對本日誌既有敘述的更正（不改寫原段落）
- 「E14b … 需要預訓練表徵在正確的隨機對照下成立」→ 只成立到：已測同架構、兩個隨機初始化與此資料契約下，預訓練 CLIP 表徵明顯較強；不能推到所有非預訓練表示。
- 「確認結果 … 判讀：PCW 的增益沒有推廣到這兩個外部來源（ECG 重複異常拍、雲端 KPI 尖峰）」→ 把外部 ECG／KPI 的型態與 PCW 失敗連得過直接：INCART 只有 6/12 筆是 ≥3 區間，區間數不等於同形態重複；MCM 的 CSV 不辨識尖峰形態。
- 「E19 … 方向與折線圖完全一致」→ 錯誤：幾何效應在非 UCR 與全體方向相反；只有多事件分層的 geometry × statistic 交互作用在 LP／RP 相近（+.083／+.084）；LP（E18）與 RP 的 PCW 共變異數契約不同（E18 最多 100,000 token，53/153 條受影響），readout 也不同。
- 「E20 … parity：與 E15 的 k3、x30 逐值一致」→ k3 逐值一致；x30 除 178_SMD_id_1（.0013）外一致。
- 「E21 … DEV-B 234 條／170 組」→ 169 組（見 E21-A1 修正案）。

## E21-A1 toy 機制對照（合成、n=3、只作診斷；2026-12-07）
- 事前預期 PCW_RR(repeat5) > PCW_RR(single) 於 3 個來源都成立：.839 > .796、.961 > .924、.855 > .722。RAW_RR 同向且差更大（1.107/.696、1.119/.887、1.008/.574）。none 的 PCW_RR .89–.95，single 低於 none（唯一異常的 x30 ≈ k3）。
- repeat5 上 PCW-k3 VUS .694／.090／.299，PCW-x30 都高 → 合成重複異常確實產生 k3 遮蔽。這不代表 RR 能在真實序列上路由；真實結果以 e21a_decision.json 為準。

## 方向調整（2026-12-07，Owner 要求跳脫框架）
- 自審：本輪十幾個候選（白化變體、近鄰統計、記憶策略、選擇器、RP）都是「視窗在序列中罕不罕見」的度量變體；最清楚的失效（重複異常被自身副本遮蔽、族群依賴）正是這個框架本身造成的。
- 派出 S4_TRANS：把分數從「罕見度」換成「可預測性」——凍結 token 空間的類比預測（找與前文相似的歷史片段，量當前視窗離其後繼多遠）；先查 Series2Graph／DAMP／contextual AD 先例；toy 對照＋DEV-A 預登記。
- 派出 S4_BLINDX（盲測）：不讀主報告與日誌，只給問題設定與負結果清單，提出 3 個非罕見度框架的假說並做 ≤40 條 pilot。
- 追加 4 個探索代理（共用規則 `agents/EXPLORE_BRIEF.md`）：S4_GRAPH（與主體的圖連通性，取代局部罕見度）、S4_POP（同家族其他來源組的 `_tr_` 前綴作族群參照，取代序列自參照）、S4_WINCLIP（同一 CLIP 的文字塔做 WinCLIP 式語意判讀）、S4_INTERNAL（ViT 內部跨層軌跡／attention／高範數 token 等單窗訊號）。後兩者各 ≤25,000 forwards。全部只用 DEV-A、先 ≤40 條 pilot。
- S4_GRAPH（與主體圖連通性，PPR）：PILOT_NO_SIGNAL_STOP。40 條 pilot（MULTI/UCR/NONUCR 27/10/3）主要對比 MULTI RAW-PPR − RAW-x30 −.384 [−.494,−.269]（3/24）；全體 − RAW-k3 −.236 [−.349,−.116]。toy repeat5 只有 2/3 來源不崩潰（另一個 .053）。0 forwards。依預登記停止。
- S4_TRANS：toy 通過（repeat5 3/3 來源 TS 比 PCW-k3 高 ≥ .10；唯一通過重複異常 toy 的新框架方法）。主模型追加的資源門檻寫得不當：pilot 只有 3 條、MULTI 1 組（−.2095），不足以判去留——主模型的錯。改為 40 條分層 pilot（MULTI 25／UCR 10／NONUCR 5，seed 事先寫入預登記，已曝光內容如實揭露），MULTI 層 TS − RAW_x30 點估計 > 0 才跑全量。
- S4_BLINDX（盲測）：30 組 pilot，CLIP 文字錨定（CLIP_TEXT）與可逆事件／regime 分割（REVERSIBLE）對四個對照臂的 VUS-PR 差與 CI 全負（CLIP_TEXT − RAW_k3 −.363 [−.493,−.237]；REVERSIBLE − RAW_k3 −.177 [−.275,−.084]）；反事實遮除（H2）未實測。9,045 forwards。依預登記停止。

## S4_REVIEW R4（網頁版 GPT，審查 commit 0ad8258）——全部採用
- 原文：`reviews/S4_REVIEW_R4.md`。判決 REVISE_BEFORE_ANALYSIS：E21-A1 研究設計與 router 核心接受；評估器完整性需 E21-A2；凍結的統計量、門檻、seed 一律不改。
- 審查時主模型尚未執行 e21a_analyze.py、未看任何 E21-A1 數字；本段寫入時仍是如此。

## E21-A2 修正案（2026-12-07T13:15:45Z；只改評估器，路由器輸出不重跑）
新評估器 `e21a2_analyze.py`（取代從未執行的 `e21a_analyze.py`），回歸測試 `test_e21a2_analyze.py`（15/15 通過＋分片 log 檢查 3/3）。**凍結不變**：PCW RR 主統計量、top-23、RR 有效門檻（n_ok ≥ 10、1e-6、1e-12）、structural（中位 c ≤ 10）、fallback = PCW-x30、DEV-A 組加權選 τ、DEV-B 主要對比、PROTO 4 組、δ_min = +.015、harm −.010、oracle gap ≥ .01、補回 ≥ 30%、bootstrap 10,000 與 seed 202712070211。
1. **A2-01 完整性與身分**：JSON 的 series 必須等於檔名與清單；清單、split manifest、series manifest 無重複 ID；crop 必須是 bool 且相等；T 必須等於 `data_manifests/dev_series_v1.csv` 的 T（crop 則 min(T, 40000)），n 等於由該 T 推得的視窗數，n_ref 等於參考抽樣規則的值；code_sha 必須等於 `e3b4c158dd2ef6d5`（commit dd49b90 的 router）；no_positive 必須以標籤核驗（--check-labels）否則 fail-closed；記錄清單、manifest、評估器與全部結果檔的 SHA-256。
2. **A2-02 RR 有效性**：valid = RR 有限（isfinite，不是 notna）且 RR_reason == ok 且 structural 為 bool False 且 n_ok ≥ 10；reason=ok 時 RR、structural、n_ok、ntop、c_med、top_frac 必須存在且合法；reason ∈ {too_few_ok_windows, degenerate_median} 時 RR 必須為 null（合法 fallback）；reason = nonfinite_tokens（評分臂本身無效）→ fail-closed，不視為 fallback；未知 reason → fail-closed。固定政策 ALWAYS_K3 不使用 RR，因此不受 RR 有效性限制（數值 τ 政策則 invalid／structural 一律 fallback）。
3. **A2-03 退化與空集合**：DEV-A 完全沒有有效 RR → 只剩固定政策 → NEGATIVE_DEGENERATE_TAU（不再 IndexError）；清單中每個 split × stratum 都必須有合法資料，否則 fail-closed；Level B 的分層傷害檢查以清單中的預期分層為準。
4. **A2-04 τ 規則消歧義（不改選模結果的規則）**：相同 DEV-A 路由 mask 保留最先出現（最低 q）的候選；最長連續區段以去重後候選索引計；等長時取中點 q 最接近 50，再平手取較低 q；區段內取較低的中間元素；固定政策平手時 ALWAYS_X30 優先於 ALWAYS_K3；輸出原始 q→合併對應。
5. **A2-05 反方診斷（只作診斷）**：RR、RRk、RRsym、RR_pct 四者都報逐序列 AUROC 與組級 Spearman，分「有限值」與「operationally valid」兩個樣本，同一診斷的統計量與效能差用同一組樣本，附序列數／組數；各 split／stratum 的 valid、structural、原因碼比例（序列與組加權）；eligible-only 路由效能與 constrained oracle 只作診斷，不取代主要 estimand；frac_k3 分序列與組加權。
6. **A2-06 主要判決隔離**：先計算並原子寫入 `decision.json`（只含 PCW 路由、DEV-B、VUS-PR 的主要判決與 Level A／B），之後才算 RAW 路由、AUC-PR、分層表與診斷，寫入 `secondary.json`／`results.csv`，錯誤以 traceback 記錄、不影響 decision.json；JSON 一律 allow_nan=False（不可計算者為 null）；輸出目錄以結果檔指紋命名（run_<sha12>），舊輸出不會被誤認。
7. **A2-07 遠端輸出證據（不揭露數值）**：523 個結果檔、0 損毀、0 殘留暫存檔、523 個 NPZ；code_sha 全部 `e3b4c158dd2ef6d5`；device 全為 cuda；分片 N=2（278＋245）。正式執行加上 --logs 與 --official：每條序列必須恰好出現在一個分片 log，且分片等於 sha256(name) 前 32 bits mod 2。
8. **A2-08**：本修正案、評估器與測試先 commit，再在遠端以 --official 執行一次；結果原樣回報。

## E21-A2 正式結果（OFFICIAL，結果檔指紋 1fba61013a32；完整性檢查全部通過，含分片 log 分配）
- **層級 A：NEGATIVE_DEGENERATE_TAU；層級 B：NOT_ELIGIBLE。** DEV-A 上 PCW 路由的目標曲線單調：ALWAYS_X30 .7532 最高，q5 .7492 起隨 τ 增大一路下降到 q95 .6912，ALWAYS_K3 .6806 → 依凍結規則選固定政策 PCW-x30，路由 = PCW-x30，主要對比恆為 0（DEV-B 169 組）。
- RR 的辨識力（診斷，PCW，operationally valid）：預測「PCW-x30 > PCW-k3」的 AUROC DEV-A .463（n=285）、DEV-B .590（n=228）；組級 Spearman DEV-A −.130、DEV-B .001。RRk／RRsym／RR_pct 同樣在 .45–.58 之間 → **RR 在真實序列上沒有可用的路由訊號**，toy 上的方向（n=3）沒有推廣。
- 覆蓋：valid 98.6%（DEV-A）／97.4%（DEV-B），各 1 條 too_few_ok_windows；DEV-B constrained oracle 缺口只有 .0149、理論 oracle 缺口 .0156（低於 δ_min 的根據 .048——這份以多事件為主的清單上，PCW-x30 幾乎處處不輸 PCW-k3）。
- 描述（非判決）：DEV-B PCW-x30 − PCW-k3 +.076 [.050,.104]；− RAW-k3 +.018 [−.004,.040]；− RAW-x30 −.003 [−.026,.020]。次要 RAW 路由（τ=q80，非退化）DEV-B − RAW-x30 +.005 [−.003,.014]，同樣沒有可用增量（次要，不得替代主要）。
- E20 parity（診斷）：289 條四臂最大差 ≤ 9.5e−5。
- 判讀：E15／E20 的「近鄰統計 × 型態」交互作用是真實的開發資料現象，但本輪的 label-free RR 無法在序列層級預測哪個統計量較好；在多事件占多數的清單上，固定 PCW-x30 已拿到幾乎全部可回收的增益。
- S4_TRANS（token 轉移意外度，40 條分層 pilot，seed 202712071311，名單在看指標前固定）：MULTI 主要篩選 TS_RAW_K20 − RAW_X30 = −.032（25 組），未過 >0 門檻 → 依預登記停止、不跑全量。次要：UCR TS − PCW_k3 −.384；全體 TS − RAW_k3 +.003。0 forwards。toy 通過但真實序列沒有增益：「可預測性」框架在這個實作下沒有勝過 x30。
- S4_WINCLIP（同一 CLIP 文字塔的 WinCLIP 式語意判讀；與盲測 S4_BLINDX 的 CLIP_TEXT 獨立重複了同一想法）：40 組 pilot 主要對比（WinCLIP+RAW_x30 rank 融合 − RAW_x30）−.370 [−.473,−.270]；WinCLIP 單獨 .147、融合 .268、RAW_x30 .638。toy 機制判準未過（三個來源的注入區分數都低於背景）。12,118 forwards。停止。兩個代理的一致負結果 → 凍結 CLIP 的文字語意對時序折線圖的異常沒有可用訊號。

## 方向調整：從「試新技術」轉為「理解移植失敗」（2026-12-07，Owner 提問）
- 自審：本輪多數負結果都是把其他論文的技術搬到 ViT4TS，卻沒有檢查它在原論文成功所依賴的前提。初步假說：ViT4TS 是沒有乾淨正常參考的轉導式自參照（記憶 = 含異常的測試序列，視窗高度相關），而被移植的方法多依賴乾淨正常參考、訓練、物體語意影像、獨立樣本／低異常比例、長串流或同型態合成異常之一。
- 派出 S4_WHY：逐技術抽出原論文成功前提、建「前提 × 技術」矩陣，並用既有逐序列資料檢驗哪個未滿足的前提能解釋失效。
- Owner 提供 NeurIPS 2026 時序論文整理（未核實）→ 派 S4_NIPS_A（RAMSAD、ViRe、RR-MoA；路由／檢索）、S4_NIPS_B（COMET、TENET、TimeFT、EntroPE；記憶／tokenization）、S4_NIPS_C（Tiny but Trusted、dStructAD、GAPS、STAR、CAPS、Anlu 等；並核實整理本身）。全部先核實存在與收錄，只讀不跑。
- S4_WHY（移植失敗的前提稽核，DEV-A only，0 encode）：主模型的「缺乾淨正常參考」假說**只部分成立**——MuSc 本來就用未標註測試影像互評、BERT-whitening 也可用未標註語料；更關鍵的是**資料單位**（獨立影像 vs 同序列高度重疊的滑窗）、正常 patch 比例、語意對齊、監督訊號與評估契約不同，且多數移植不是忠實複現。新發現（相關、非因果、標籤相依）：MULTI 層內，**事件中位長度**與 PCW-x30 − PCW-k3（rho +.539）及幾何×近鄰統計交互作用（rho +.526）強相關，**事件數**則幾乎無關（+.057／+.043）；全體的 event_count 相關（−.285）是分層組成混淆。→ k3 的「遮蔽」更像是**長異常跨多個不重疊視窗而自我解釋**，不是「事件重複次數」。
- S4_NIPS_A／B／C：清單中 17 篇中 15 篇可在 NeurIPS 2026 官方頁核實（Anlu、NCL 無法核實）；所有被核實的方法都依賴 ViT4TS 沒有的前提之一：監督（歷史效能知識庫、微調、任務標籤）、獨立正常參考（正常為主的訓練資料）或領域結構（離散狀態、多個同領域資料集）。

## E22 規則凍結（2026-12-07T15:16:42Z；Owner 選擇「放寬：引入獨立正常參考」；任何 E22 數字之前）
- 問題：ViT4TS 的失效是否來自「轉導式自參照」（正常記憶＝含異常的測試序列、白化統計量也來自它）？以 TSB-AD 本來定義的半監督設定測：每條序列自己的 `_tr_` 訓練前綴當獨立正常參考。上游 FIXED／M0 是全序列逐位置中位數（同樣自參照），所以這是新的一臂；概念上就是 PatchCore／PaDiM 式「正常訓練集記憶」，不主張新穎算子，主張的是診斷。
- 程式：`e22_prefix.py`（code_sha b2af845e18d5dd85）、`e22_analyze.py`；清單 = `e21_list.csv`（DEV-A 289、DEV-B 234）。0 新 encode（權重路徑停用，cache miss 會報錯而不是 encode）。
- 設計：參考 {SELF＝同序列不重疊視窗（R≤400），PREF＝完全落在前綴內的視窗（R≤400，排除重疊）} × 幾何 {RAW、PCWs＝全序列估計的 PCW、PCWp＝只用前綴估計、套用到全序列的 PCW} × 統計 {k3、x30} = 12 臂。只評估測試段 t ≥ train_end（所有臂同一區段）；沒有任何合法參考的 query 視窗不參與 stitch（不填 0），沒有被任何有效視窗覆蓋的測試點填該臂測試段中位數並計數。
- 資格（label-free）：前綴 ≥ 5 個視窗且至少 1 個 query 視窗；指標可定義性：測試段至少 1 個正點。
- **主要判決**（DEV-B 合格序列、測試段 VUS-PR、組級 paired bootstrap 10,000、seed 202712070221）：在 DEV-A 合格序列上，從 6 個 PREF 臂選組平均最高者（平手依 ARMS 順序），在 DEV-B 比較「選中的 PREF 臂 − SELF_PCWs_x30」（SELF_PCWs_x30 = E21 確認的最佳固定自參照臂）。層級 A：CI 下界 > 0 → SUPPORTED；點估計 > 0 → WEAK_SUPPORT；否則 NEGATIVE。層級 B（值得外部確認，全部成立）：A=SUPPORTED；點估計 ≥ +.015；排除 PROTO 4 組後 CI 下界 > 0；對 SELF_RAW_k3、SELF_RAW_x30 的點估計 ≥ −.010；沒有分層的 CI 上界 < 0。
- **機制預測（事前寫下，次要，DEV-A 與 DEV-B 都報）**：P1 幾何×近鄰統計交互作用在 PREF 下縮小（I_PREF_PCWp − I_SELF_PCWs < 0）；P2 多事件層中「事件中位長度 vs PCW x30−k3」的 Spearman 在 PREF 下低於 SELF（S4_WHY 的長度線索：自我解釋需要測試段內的副本，前綴參考不含它們）；P3 多事件層 PCW−RAW（k3）在 PREF＋PCWp 下高於 SELF＋PCWs；P4 白化統計量來源：PCWp − PCWs 在 SELF、PREF 下分別報。
- 敏感度（只報告）：前綴 ≥ 10 個視窗子集；前綴標籤乾淨子集（prefix_pos=0，標籤只用於這個診斷）。toy（S4_ONLINE／E21-A1 同三個來源，single／repeat5，train_end=1200）只作機制診斷：預期 PREF 臂在 repeat5 上不像 SELF_PCWs_k3 那樣崩潰。
- 限制：多事件序列前綴多半只有 500 點（5 個視窗）；DEV-A 合格多事件約 68 條（≥10 窗）～更多（≥5 窗）；TSB-AD 前綴不保證乾淨（S4_ONLINE：22/59 多事件前綴含異常標籤）；DEV-A／DEV-B 皆已曝光，結果只算探索性檢驗。

## Owner 開啟 Stage 5（2026-12-08）
- 新方向：重新審視 R1–R6、Stage 1–4 所有正負結果；不再侷限於 kNN／白化／距離／記憶聚合；**解除凍結 CLIP 與完全免訓練的硬限制**（可改 attention／token、adapter、LoRA、PEFT、微調、結合其他模型）；仍以 ViT4TS 為基礎、要有明確機制與貢獻、可接受大贏小輸；不要過早收斂成純診斷論文。
- 共用規則：`stage5/STAGE5_BRIEF.md`（可訓練方法的資料切分：訓練／選擇只用 DEV-A 的 group-wise CV，DEV-B 只作一次性開發驗證，確認需要新的來源互斥未曝光資料）。
- 第一批（只讀／設計，不訓練）：S5_HIST（失效機制分類、所有可訓練方案失敗的具體原因）、S5_LIT（可訓練／改架構的視覺 AD 與 TSAD 文獻：AnomalyCLIP、AdaCLIP、InCTRL、SCLIP／ClearCLIP 類 attention 修改、條件式 AD、反事實證據、TSFM 的 AD 微調）、S5_DATA（DEV-A K-fold、未曝光確認資料、輔助訓練資料）、S5_IDEA_A（知情構想）、S5_IDEA_B（盲測構想）。E22 照原規則跑完，結果作為 Stage 5 的輸入。
- S4_POP（族群參考：同家族、不同來源組的 `_tr_` 前綴視窗當正常記憶）：pilot 主要對比 MULTI −.027 [−.061,−.003]，未過 gate、不跑全量。嚴格 `_tr_`-only 修正重播（11 組）後 −.026 [−.059,−.003]；UCR 的 POP_PCW_k3 − PCW_k3 −.606 [−.779,−.420]（跨序列參考完全破壞 UCR 的單一形態偵測）。8,612 CPU forwards。

## E22-A1 修正案（2026-12-08T03:50:31Z；runner 已完成 523/523，評估器尚未執行、未看任何 E22 指標）
- 結果檔狀態：ok 519、no_positive_test 2、**nonfinite_PCWp 2**（只用前綴估計的白化產生非有限值，最可能是前綴平直、共變異數退化）。預登記未寫明此情況；評估器會 fail-closed。
- 修正：`nonfinite_PCWp` 是只由前綴 token 決定、不需要標籤的退化條件，歸為「前綴不合格」（與 ineligible_prefix 同類），從主要分析的合格母體排除並計數報告；其他規則、判準、seed 不變。toy 對照（診斷）已完成。

## E22 正式結果（E22-A1 後執行評估器；結果檔 523/523；合格 DEV-A 286 條／220 組、DEV-B 233 條／168 組）
- **主要：NEGATIVE。** DEV-A 選出 PREF_RAW_k3（6 個 PREF 臂中最高 .763）；DEV-B 測試段 PREF_RAW_k3 − SELF_PCWs_x30 = −.021 [−.048,+.005]；UCR −.137、NONUCR −.125、MULTI +.006；排除 PROTO −.018；對 SELF_RAW_k3 +.000。層級 B 不符合。敏感度：前綴 ≥10 窗 −.045；前綴乾淨 −.033。
- **P2（事前預測，支持且反轉）**：MULTI 中「事件中位長度 vs PCW x30−k3」的組級 Spearman：DEV-A SELF +.517 → PREF **−.512**；DEV-B SELF +.445 → PREF **−.382**。→ 只換參考來源，長度依存就反轉：**長異常的 x30 優勢來自自參照中的異常副本（自我解釋）**——從 Stage 4 的相關升級為介入證據，並在 DEV-B 重現。
- toy（診斷）：PREF 救回 repeat5 遮蔽（SELF_PCWs_k3 .700／.090／.306 → PREF_PCWs_k3 .999／.486／.999）。
- **P1（預測失敗）**：I_PREF_PCWp − I_SELF_PCWs = +.119 [.077,.162]（DEV-A）、+.115 [.072,.160]（DEV-B），交互作用變大。原因：PCWp（前綴估計的白化）在短前綴上極不穩定（PREF_PCWp_k3 .542；SELF_PCWp_k3 .454），x30 平均掉了部分雜訊。
- **P3（預測失敗）**：MULTI 中 PREF 下 PCW − RAW（k3）仍為負（PCWs −.158、PCWp −.278，DEV-A）→ PCW 對多事件的傷害**不是**參考污染造成的。
- **P4**：PCWp − PCWs 整體為負（SELF −.248、PREF −.102，DEV-A），只有 UCR 的 PREF 為正（+.044；UCR 前綴長）→ 白化統計量來源的效應由前綴長度（估計雜訊）主導，「Σ 被異常污染」假說不被支持。
- 判讀：獨立正常參考在機制上有效（解除自我解釋、救回合成重複遮蔽），但真實 TSB-AD 前綴太短（MULTI 中位 5 窗），在排序上沒有勝過自參照；UCR 異常佔比極小，自參照的參考量反而更有利。
- S4_ROBUST（抗污染 PCW，289/289 全量）：主要 MULTI T-PCW-k3(q10) − PCW-k3 = −.132 [−.167,−.098] → H_R（Σ 去污染修復 PCW 傷害）**不支持**。2×2：Σ trimming 主效應 −.098 [−.123,−.073]；參考去污（SoftPatch 式移除最離群的 q% 參考視窗）主效應 **+.116 [.084,.149]**。最佳 SP-REF(q20) MULTI .773（vs PCW-k3 +.095），但 UCR −.158 [−.257,−.069]；q 為事後挑選。與 E22 一致：多事件的 PCW-k3 損失走「參考庫／近鄰」路徑，不是 Σ 污染；label-free 參考去污在 MULTI 上約等於 x30 的效果，但傷 UCR。
- S4_INTERNAL（ViT 內部單窗訊號：跨層軌跡、attention 熵、高範數 token）：40 條 pilot 主訊號（trajectory）− RAW_k3 −.359 [−.460,−.253]；attention entropy、high-norm 也都低於 RAW_k3。toy repeat5 − single 三來源皆正（+.100），但真實序列無效。11,017 forwards。不擴大；Stage 5 若用中間層表示，可做低優先級的可移除 ablation。
- S4_CALIB（label-free 分數校準，196 條、0 新 encode）：依預登記 FAR 誤差排名最佳為 conformal window-p（macro |FAR−α| .0178 [.011,.027]，bias +.005）。同方法同名目 α 下，α=.01 的 PCW − raw 事件召回 +.072 [.029,.119]；α=.005 +.000。限制：非重疊窗 p 值解析度中位約 .026，α=.005 時四臂召回僅 ~1.2%——FAR 指標的勝者不等於兩個操作點都可用。對照 S4_ONLINE 的線上 PCW q99 召回 4%：conformal 校準在離線下讓 PCW 與 raw 的操作點可比，PCW 在 α=.01 有召回優勢。
- S4_BENCH DEV 官方對照（dev_core，600 IDs × 10 方法，官方 TSB-AD VUS-PR，10,000 組級 bootstrap seed 20261208；3 條全零標籤 UCR 的 VUS 標 NA）：Eva 350 PCW_x30 .651 最佳；PCW_x30 − RAW_k3 +.082 [.062,.102]；− RAW_x30 +.062 [.036,.088]；RAW_k3 − FIXED_PONLY +.088 [.050,.125]；PCW_k3 − RAW_k3 −.001（Eva）；最強非視覺 Sub_PCA .423。操作點（q99.5）PCW_x30 召回 .820、FAR .058。
- S4_MUSC（MuSc 的 LNAMD 多尺度鄰域聚合與 RsCIN 視窗級重評分，零訓練移植，289/289、0 forward）：pilot 過門檻後跑全量；24 臂中最佳 PCW_LNAMD_r1_x30 VUS-PR .753176 與 PCW-OEWK-x30 .753177 幾乎相同（差 −6.8e−7）；對 RAW anchor +.007 [−.013,+.028]。最佳臂由 24 臂中事後選出、未校正多重比較 → 無增益，探索性負結果。

## R5 後 E22／CALIB／BENCH 勘誤與 E22B 事後分解（2026-12-08；不改寫以上凍結紀錄）

- **E22 P2 因果用語撤回。** 上方 E22 結果段「只換參考來源」「從相關升級為介入證據」及後續「參考庫／近鄰路徑，不是 Σ 污染」屬過度推論。原始對角比較 `(SELF, PCWs) → (PREF, PCWp)` 同時改變參考與白化統計量來源，不能識別單一 reference 效應或異常副本機制；toy 亦非真實資料因果證據。
- **E22B 方法與來源。** 依 R5 B1/B2，建立 [`E22B_PLAN.md`](E22B_PLAN.md)、[`E22B_REPORT.md`](E22B_REPORT.md) 及 `e22b_out/`。讀取既有遠端 523 份 rows、519 個 grids，CPU-only；沒有新 encode。row code SHA `b2af845e18d5dd85`；12 臂逐序列匯出 SHA `2ef27ebb97aa4b2e6f4fef386bd49853137ee6a372654f5874f3dd4a84edb1af`。DEV-A／DEV-B 的 MULTI 組級 Spearman 及 paired bootstrap 各 10,000 次，seed `202712090101`；完整指紋與所有結果見 [`e22b_out/e22b_provenance.json`](e22b_out/e22b_provenance.json)、[`e22b_out/e22b_rho_results.csv`](e22b_out/e22b_rho_results.csv)。
- **固定統計量來源的 SELF→PREF 相關差。** DEV-A RAW／PCWs／PCWp：−.420 [−.607,−.219]、−.950 [−1.103,−.779]、−.715 [−.901,−.505]；DEV-B：−.622 [−.836,−.390]、−.752 [−.950,−.535]、−.643 [−.865,−.399]。方向一致，所有 CI 均低於 0。固定 reference 改 PCWs→PCWp 時，PREF 的 DEV-A／DEV-B 差為 −.079 [−.220,+.061]／−.076 [−.241,+.092]，CI 跨 0；故「reference 單獨導致反轉」仍未識別。這是事後描述性分析，不變更 E22 `NEGATIVE` 判決。
- **短前綴解讀。** MULTI 且 `n_pre<10`：PREF 的合法參考數 `c` 中位數兩 split 皆為 5，`c=5` query 比例 DEV-A 91.9%、DEV-B 95.8%；x30 實際平均近鄰數分別 2.006、1.972。`c=5` 時 x30 平均兩個近鄰，不是比 k3 多取鄰居。SELF 對照的平均實際近鄰數為 68.742、72.102。逐 query 分布見 E22B 輸出。
- **E22 預測需完整呈現。** P1 的交互作用差預測 `<0`，實際 DEV-A／DEV-B 為 +.119／+.115，未支持；P2 的相關方向在六格固定來源分解下仍一致向下，但不能因果解讀；P3 的跨條件點差 DEV-A −.188、DEV-B −.158，與預測相反。P3 跨條件差沒有另存 bootstrap CI；詳 E22B 報告。
- **Σ trimming 限定。** S4_ROBUST 預登記 `T-PCW(q10)−PCW-k3` 為 −.132 [−.167,−.098]；2×2 factorial 的 Σ trimming 主效應為 −.098 [−.123,−.073]。reference trimming 主效應 +.116 [.084,.149]，但 UCR 有代價且 q20 是事後最佳。結論只限已測策略：「指定 Σ 去污未改善；指定 reference 清理在 MULTI k3 較有益」，不能排除 Σ 污染或推論所有乾淨參考皆有效。
- **CALIB／BENCH 操作點更正。** CALIB 的 Conformal window-p 平均 FAR 誤差 `.0178` 雖為四種實測法最佳，no-alarm 對照 `.0075` 更低且召回為 0；故不是實用校準成功證據。BENCH 的 q99.5 使用指定 `_tr_` 前綴，沒有檢查其純正常性；連到 audit 的 92 條 Eva 記錄中至少 20 條／16 組前綴含異常。應稱「指定前綴校準」，不能稱「正常前綴校準」。排序結果不受此操作點限制影響。
- **保留事項。** 本段只更正解讀與補充既有資料分析；不改 E22 預登記主判決、不以事後分解取代外部驗證，也不覆寫上方任何執行紀錄。
