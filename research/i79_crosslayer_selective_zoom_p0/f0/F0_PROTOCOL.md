# F0_PROTOCOL v2 — Issue #79 跨層分歧 router 的零 encode 否證診斷（封存版）

- 日期：2026-11-20。狀態：**SEALED／封存時尚未執行**（封存 commit 與檔案 SHA 見 `SEAL.sha256` 與 Issue #79 留言）。
- 授權：Issue #79 owner 決策留言 6907813422（`F0_CONDITIONAL_GO`）與 PR #80 review 5915251656。只允許：kuo CPU、已讀 paper-11 資料、零 encode、零 GPU、**一次執行**。F1、新來源、encode／GPU、訓練 router、線上版本、PR merge 均未授權。
- 本文件取代 `CANDIDATE_RESCUE_PROTOCOL.md` 的 F0 段落作為執行依據；原文件保留不改，只在其末尾附加指向本文件的增補段。v1→v2 的完整差異見 §13。

## §0 性質與範圍（owner 要求 e）
1. F0 是**已讀資料上的 retrospective oracle-scoring 診斷**，不是部署評估。理由有三：S_c／S_f 的 robust-z 用**整條測試序列**的 median／MAD；告警門檻 Q_0.99 用整條序列；fine 分數 `T60_PONLY` 的 memory bank 是**全部其他 tile（含未來）**的 transductive bank。選擇性部署時只 encode 命中 tile，無法重建這個 fine 分數。
2. 因此 F0 **不具 streaming deployability**，任何結果都不得寫成因果串流、實際部署品質或實測成本節省。
3. 488 條有標註序列都曾在 E-READ／PXD-1／DX-2 中看過標籤；B6 與 T60 視圖的優勢已由 A3/A4 標籤得知。DEV/HOLD 只是 label-free 的雜湊切分，**不是 unseen holdout**。
4. 最佳可能結果為 `RETROSPECTIVE_SIGNAL_FOUND_EXPLORATORY`，不自動重開 selective zoom、F1 或方法 GO。H1 失敗 → #79 方法線 STOP。

## §1 唯讀 preflight（已完成，未開標籤）
| 項目 | 結果 |
|---|---|
| `~/eread_20261114/run1/scores_manifest.json` | sha256 `7933e287…a9179`，與 `run1/gate.json` 記錄一致；gate status DONE、492 序列、161 arms |
| `run1/scores/<bench>/<series>.npz` | 492/492 存在；逐檔 sha256 與 manifest 一致（0 缺、0 不符、0 多餘） |
| 所需 keys | `FINAL\|OEWK\|LMP\|TOP25\|MEAN`、`FINAL\|OEWK\|P\|TOP25\|MEAN`、`B6\|OEWK\|P\|TOP25\|MEAN`、`B3\|OEWK\|P\|TOP25\|MEAN`、`B9\|OEWK\|P\|TOP25\|MEAN` 全部存在，stitched 長度 = (n−1)·60+240 |
| `~/eread_20261114/pxd1_scores/<bench>/<series>.npz` | 492/492，key `T60_PONLY` 長度 = T；無獨立已提交 manifest，改以原 PXD-1 job 輸出（kuo job c0608753 `out/scores`）逐檔 sha256 比對：492/492 相同 |
| 對齊 | 492/492 經 `align_anomaly_vector` 後長度 = T、全為有限值；6 個分數向量 MAD=0 的序列數均為 0 |
| DIFF | 已存 E-CONFIRM／E-EXPAND baseline `DIFF` 492/492 存在、長度 = T（定義見 §2） |
| tile 數 | ⌊T/60⌋ 總和 25,533（與 P0 T5 一致）；DEV 249／HOLD 243 |
| 程式 | kuo `~/eread_20261114/code/addB_metrics.py` sha `a4798687…`、`eread_split.csv` sha `6e70b90d…`，與 PR #77 已提交版本相同 |
| 判定 | **PREFLIGHT_PASS**，不觸發 `F0_DATA_BLOCKED` |
Preflight 腳本 `f0_preflight.py` 與輸出 `preflight/` 一併提交；它不開 `anomalies.csv`。

## §2 輸入與凍結定義
- 對齊向量（T 點）：INC=`FINAL|OEWK|LMP|TOP25|MEAN`；FINP=`FINAL|OEWK|P|TOP25|MEAN`；B6P／B3P／B9P=`B{6,3,9}|OEWK|P|TOP25|MEAN`；T60=`T60_PONLY`；DIFF=已存 baseline。
- **DIFF 定義**：已存向量為 `concat([0], |diff(MinMax(x))|)`（`ec_baselines.py`／`ex_baselines.py`）。序列內它是 raw `|x_t−x_{t−1}|` 的正比例縮放（首點設 0），tile 內 max 的排序只在浮點並列處可能不同。v1 寫「由原始數值計算，與 Addendum A 同定義」，兩者在 Addendum A 本來就是這個已存向量；v2 明定使用已存向量。
- `rz(v) = (v − median v)/(1.4826·MAD v + 1e−12)`，整條序列（與 Addendum B 相同）。
- **S_c = (rz INC + rz B6P)/2**（= Addendum B `Z2_DEPTH_MEAN`）；**S_f = (rz INC + rz T60 + rz B6P)/3**（= `Z3_MEAN`）。
- 門檻 Q_c = quantile(S_c, 0.99)、Q_f = quantile(S_f, 0.99)（numpy 預設線性內插）。
- 格網：G0 tile i = [60i, 60i+60)，i < ⌊T/60⌋；G30 tile i = [60i+30, 60i+90)，i < ⌊(T−30)/60⌋。尾端不可選。
- **miss-pool**：tile 內 max S_c < Q_c 的 tile。所有 router 只在 miss-pool 內排序、選取。
- 預算：K = ceil(ρ·⌊T/60⌋)（兩個格網都用 G0 tile 數），K_eff = min(K, |miss-pool|)；ρ ∈ {5%, 10%, 20%}，主 ρ = 10%。排序同分時取較小 tile index。
- **Addendum B parity（技術閘，Phase B 第一步）**：S_c、S_f 對已提交 `addB_{DEV,HOLD}.csv` 的逐序列 VUS-PR 差 ≤ 1e−6，且 Phase A 逐序列 hash 重算一致；任一不成立 → `F0_DATA_BLOCKED`，不產出 outcome。

## §3 Router 臂（owner 要求 d：全部事前固定，不得刪除任何對照）
tile 分數 = tile 內逐點分數的 max。z 皆為 rz。
| 臂 | 逐點分數 | 角色 |
|---|---|---|
| **R_D6（主）** | z_B6 − z_FINP | 跨層分歧 |
| R_INC | z_INC | Holm 主族 |
| R_SC | S_c | Holm 主族（共用成分／門檻鄰近對照） |
| R_FINP | z_FINP | Holm 主族 |
| R_DIFF | DIFF | Holm 主族（尖銳度對照） |
| R_SCALE | z_FINP − z_INC | Holm 主族（不涉深度的尺度差） |
| R_B6 | z_B6 | 單獨的 C2 檢定（分歧須勝過淺層分數本身） |
| R_D6rank | rank(B6P)/T − rank(FINP)/T | 變異數匹配對照（描述性，必報） |
| R_D3、R_D9 | z_B3 − z_FINP、z_B9 − z_FINP | 深度劑量（描述性） |
| R_D6plus | z_B6 · 1[z_FINP < Q_0.9(z_FINP)] | 描述性 |
| R_RAND | 20 個固定種子 | M1 = 20 組隨機分數 AUROC 平均；M2 = 20 組隨機選取平均 |
| R_PER | miss-pool 等間隔，位置 ⌊(j+0.5)·m/K_eff⌋ | 只報 M2（它不是排序，M1 依定義 N/A） |

## §4 Outcome（只在 Phase A 檔案寫盤並記 hash 後才開標籤）
- 標籤：`g1_pilot_metrics.labels`，事件為含端點區間 [a, b]。
- **rescuable 事件**：exact 用 [a, b]；±8 用 [a−8, b+8]（截在序列內）。條件：區間內 max S_c < Q_c **且** max S_f ≥ Q_f。兩種定義分開報、不混用。
- 每個 rescuable 事件歸屬一個 tile：區間內 S_f 的第一個 argmax 所在 tile。狀態三選一：`mapped`（tile 在 miss-pool，成為正 tile）、`tail_lost`（argmax 落在尾端）、`tile_not_in_miss`（該 tile 因事件外的點已被 coarse 告警）。v1 說後者「理論上不會發生」，這是錯的；v2 把它計數並報告，不計入正 tile，但在 M2 分母中算作未召回。
- 正 tile = 含 ≥1 個 mapped rescuable 事件的 miss-pool tile；負 tile = 其他 miss-pool tile。
- harmful tile（描述性）：miss-pool 中無標註點且 max S_f ≥ Q_f 的 tile 數。
- 逐事件輸出只含長度、分層、旗標、狀態與 tile index，**不含事件起訖點**。

## §5 可定義性、N/A 與 coverage（owner 要求 a）
- 序列內 M1 只在該序列（該分析）有 ≥1 正 tile 與 ≥1 負 tile 時定義；否則該序列 N/A。
- 若某 benchmark 沒有可定義序列，該 benchmark 在該分析中標 N/A，列名，不得悄悄排除後仍稱 ALL11。聚合名稱寫成「ALL-eligible（k/11）」，只有 k = 11 才可稱 ALL11。
- `coverage.csv` 逐 benchmark 列：序列數、事件數、exact／±8 rescuable 數、各格網 mapped／tail_lost／tile_not_in_miss 數、主分析可定義序列數與狀態。
- Yahoo（A1–A4）與非 Yahoo（MSL、SMAP、NAB×5）分開報。非 Yahoo 的 mapped rescuable 事件（exact、G0）< 30 → 全部結果加 `YAHOO_ONLY_SCOPE` 標籤，不得做一般化主張。

## §6 統計（owner 要求 b）
- 序列內 M1：正 tile vs 負 tile 的 AUROC（Mann–Whitney，同分取平均秩），是完整連續排序指標；M2 為 budget@K 的事件召回（分母為全部 rescuable 事件）。
- 聚合：序列 → benchmark 內平均 → 可定義 benchmark 等權平均。
- 配對對比 d_s = M1_s(R_D6) − M1_s(X)，同一序列集合。效果量以 AUROC 差呈現。
- 推論單位是**序列**，以 benchmark 分層、序列為單位重抽的 bootstrap，B = 10,000。同一分析內所有對比共用 bootstrap 索引（種子 `[79, benchmark index, sha256(分析名)[:6]]`）。30 個以上事件**不視為** 30 個以上獨立樣本；有效樣本數以可定義序列與 benchmark 數報告。
- 單側原始 p 值（H0：θ ≤ 0）：p = (1 + #{θ*_b ≤ 0})/(B + 1)。
- **Holm 族**（C1）：R_D6 對 {R_INC, R_SC, R_FINP, R_DIFF, R_SCALE}，m = 5，以 Holm step-down 得 adjusted p；拒絕條件為 adjusted p < 0.025（單側，相當於雙側 95% 的下界）。另報 Bonferroni 同時下界 = bootstrap 分佈的 0.025/5 分位數。
- 逐對 `ci95_unadj` 一律標為**未校正**，不得稱為 Holm-adjusted。
- **C2**（R_D6 − R_B6）是族外的單一事前檢定，未校正單側 p < 0.025。
- H1 要求 C1 全部五個都拒絕，屬於 intersection-union 結構，本來不需多重校正；仍依 owner 要求採 Holm，結果偏保守。

## §7 凍結判定規則（標籤開啟後不得改寫）
- **Gate 0（可識別性）**：mapped rescuable 事件（exact、G0）≥ 30 **且**主分析可定義序列 ≥ 10；否則 `F0_NOT_IDENTIFIABLE_ON_READ_DATA`，只報描述。非 Yahoo mapped < 30 → `YAHOO_ONLY_SCOPE`。
- **H1 通過條件（全部成立）**：
  - C1：五個主族對比皆為點估計 ≥ +0.05 且 Holm-adjusted p < 0.025。
  - C2：R_D6 − R_B6 點估計 ≥ +0.03 且單側 p < 0.025。
  - C3：C1 五對比加 C2 一對比，在 DEV-only、HOLD-only、G30 格網、±8 定義四個分析中點估計皆 > 0。
  - C4：分層 5–16 點事件（G0、exact，負 tile 排除其他分層的正 tile）下，同六個對比的點估計皆 ≥ 0。
  - 任何必要對比 N/A（無可定義序列）視為**不成立**。
- 判定：Gate 0 不過 → `F0_NOT_IDENTIFIABLE_ON_READ_DATA`；H1 不過 → `F0_H1_FAIL / NO_CROSSLAYER_ROUTING_ADVANTAGE`（STOP #79 方法線與 F1）；H1 過 → `RETROSPECTIVE_SIGNAL_FOUND_EXPLORATORY`。每個判定都附 `RETROSPECTIVE_ORACLE_SCORING_DIAGNOSTIC`、`NOT_STREAMING_DEPLOYABLE`，必要時加 `YAHOO_ONLY_SCOPE`。
- 技術失敗（parity、hash、程式錯誤）→ `F0_DATA_BLOCKED` 或 `F0_RUN_ERROR`，照實回填，不重跑；重跑需 owner 另行授權。

## §8 H2（v1 的端到端代理）本輪不執行
owner 決策已規定：即使 H1 表面通過，也只標 `RETROSPECTIVE_SIGNAL_FOUND_EXPLORATORY`，完整 scorer 的增量效用要另行評估。因此 v1 §F0.6 的 H2 代理（S_sel 的 VUS／AP／事件 F1）**不在本次一次執行內**。H2 需要另封存的增補與 owner 授權。這是範圍縮減，不是刪除對照：§3 的所有 router 對照仍完整執行並回報。

## §9 必報的描述性輸出（不影響判定）
R_D6rank 對主族與 R_B6 的對比；R_D3／R_D9／R_D6plus／R_RAND 的 M1；分層 1–4 與 >16 點；YAHOO／NONYAHOO；G30×±8；各格網 × 定義 × ρ 的 M2（含 R_PER、R_RAND）；harmful tile 數；各分析的可定義序列與 benchmark 數。

## §10 成本報告契約（owner 要求 c；全部為算術推估，非實測加速）
單位：影像數（encode）與 kNN matching＋readout＋stitch 的「matching pass」數。E-READ 實測：hooked forward 每窗 12.2 ms，encode 佔各序列總時間 16.9%（293.8 s / 1,740.7 s；P0 `T5b`），matching 與 readout 佔大宗。B6 只有**特徵取得**和 final 同一次 forward；B6 的 OEWK matching、校準與 stitch **不是免費的**，每個 coarse 窗多一次 matching pass。
| 管線 | 影像數 | ×coarse（影像） | matching pass（coarse 窗等價） |
|---|---|---|---|
| final-only（INC） | 24,057 | 1.000 | 1 |
| coarse + B6（S_c） | 24,057（同一 forward） | 1.000 | 2 |
| fine-only（T60 全 tile） | 25,533 | 1.061 | ≈1.061 |
| full dual（coarse+B6，再 fine-everywhere，= S_f） | 49,590 | 2.061 | ≈3.061 |
| routed，ρ=10%，未含 bank | 24,057 + 2,760 | 1.115 | 2 + 選中 tile 的 fine matching |
| routed，ρ=10%，每序列補 16 個參考 tile 的 bank | 1.337×（P0 T5 算術） | 1.337 | 同上，再加 bank 建置 |
「fine-only 很便宜（+6.1%）」與「selective 相對 dual-everywhere 的節省」是兩個不同的比較基準，報告時分開寫。F0 本身只量測 router replay 的 CPU wall time（Phase A／B 各自記錄），不量測任何部署成本。

## §11 執行順序（一次執行）
1. 封存 commit：本文件、`f0_core.py`、`f0_router_replay.py`、`f0_stats.py`、`f0_preflight.py`、`f0_phaseB_smoke.py`、`test_f0_synth.py`、`preflight/`、`SEAL.sha256`；Issue #79 留言公告 SHA。
2. kuo：`sha256sum -c SEAL.sha256` → `phaseA`（label-free）→ 產生 `phaseA_hashes.json`（含 series／tiles／roi／Sc-Sf manifest 與三個程式的 sha）。
3. 把 Phase A 的 hash 檔提交到 PR #80 分支（**在開標籤前**）。
4. kuo：`phaseB`（建立 `f0_phaseB.claim`，存在即拒跑）→ 驗 Phase A 檔與程式 sha → 逐序列重算 Phase A hash → 開標籤 → parity 閘 → outcome。
5. `f0_stats.py` → `stats/`（`f0_decision.json` 等）。
6. 結果 commit 與 `F0_RESULT.md`，Issue #79 留言；所有不利判定、錯誤與預測落空照實回填。PR 維持 Draft。

## §12 事前預測（封存時凍結）
1. H1 C1 會在 R_SCALE 或 R_SC 上失敗。
2. 非 Yahoo 的 mapped rescuable 事件 < 30，結果帶 `YAHOO_ONLY_SCOPE`。
3. 最可能的判定為 `F0_H1_FAIL / NO_CROSSLAYER_ROUTING_ADVANTAGE`。
預測落空照實記錄。

## §13 v1（CANDIDATE_RESCUE_PROTOCOL.md F0 段）→ v2 差異
| # | v1 | v2 | 依據 |
|---|---|---|---|
| 1 | 未驗證快取存在 | §1 preflight 已完成並記錄 SHA | owner 1 |
| 2 | 只含 rescuable 序列，未定 N/A | §5 序列／benchmark N/A 規則、「ALL-eligible（k/11）」命名、coverage 表、Yahoo／非 Yahoo | owner 2a |
| 3 | 「Holm 校正 95% CI 下界 > 0」，未定實作 | §6 單側 bootstrap p、Holm adjusted p、Bonferroni 同時下界、未校正 CI 標示、C2 族外 | owner 2b |
| 4 | 成本只寫「分鐘級」 | §10 五種管線分列，B6 matching 非零 | owner 2c |
| 5 | grid shift 與 ±8 在 C3 內 | 保留；另明列全部對照與 R_D6rank 必報 | owner 2d |
| 6 | 只在 F0.7 列限制 | §0 明示 retrospective oracle-scoring、非 streaming | owner 2e |
| 7 | 「tile 不在 miss-pool 理論上不會發生」 | 改為可發生，計數並在 M2 視為未召回 | 定義修正 |
| 8 | DIFF「由原始數值計算」 | 使用已存 MinMax 絕對差分 向量（序列內與 raw 成正比） | §2 |
| 9 | R_PER 未說如何算 AUROC | R_PER 只報 M2 | §3 |
| 10 | R_RAND「20 種子平均」 | M1 用隨機分數、M2 用隨機選取，各 20 種子 | §3 |
| 11 | C3／C4 未說適用哪些對比，未定 N/A | 六個對比；N/A 視為不成立 | §7 |
| 12 | Gate 0 只看事件數 | 加「可定義序列 ≥ 10」，以 mapped 事件計 | §7 |
| 13 | 含 H2 代理 | H2 不在本次執行 | §8、owner 決策 |
| 14 | parity 在載入向量時做 | parity 放 Phase B 第一步並作為技術閘 | §2 |
