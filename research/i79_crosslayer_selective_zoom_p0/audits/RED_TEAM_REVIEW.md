# RED_TEAM_REVIEW — Issue #79 P0 草稿（`P0_PRIOR_ART_SUBSUMED` + `H1_ZERO_ENCODE_DIAGNOSTIC_ELIGIBLE`）的對抗式審查

審查日期：2026-11-16。立場：嘗試推翻草稿；未執行任何模型／encode、未下載資料、未讀原始標籤檔，只讀 bundle 內已提交的 metric CSV／MD／原始碼與草稿 `p0_evidence/out/T1–T5`。

## 0. 先看這裡（結論與限制）

**最佳支持的標籤：維持 `P0_PRIOR_ART_SUBSUMED`，但僅限「選擇性 Zoom 的骨架／方法層級」；「跨層分歧 router 是否能預測可救回性」應標為「尚未被測、也未被否證」，而不是另立 `H1_ZERO_ENCODE_DIAGNOSTIC_ELIGIBLE` 這個不在 issue §5 四選一之內的偽標籤。** F0 在現行寫法下不能原樣授權（見 §3）。

三個會動搖草稿論證的發現（皆已用 bundle 內檔案重算）：

1. **§3.1 的 oracle 天花板比較不是「router 天花板」。** `E[max(INC,X)] − INC = E[(X−INC)+]` 主要隨 X−INC 的逐序列分散度上升，而不是隨「可被路由」上升：INC+CHR 平均增益 −0.059、逐序列差 SD 0.200、oracle 增益 +0.114；INC+T60 平均增益 +0.010、SD 0.085、oracle 增益 +0.049。更差、更不同的視角天花板更高。所以「完美 Zoom router (0.578) 不比免費 B6 (0.581) 好」「Zoom < DIFF < Chronos」都不能解讀成方法價值排序。而且 **VUS 上 0.578 vs 0.581 的排序在 DEV 與 HOLD 反轉**（見 §2，推翻 ROUTER §3.1「兩半排序相同」）。
2. **§3.2「深度共變 0.35 < 尺度共變 0.52」是對比不對等。** `FINP−INC` 與 Zoom 增益 `(INC+T60)−INC` 共用 −INC 項（單獨 −INC 與 Zoom 增益的 within-benchmark ρ = 0.118／0.231，VUS／AP），且 T60P 本身就是「final 層、P 尺度」的細看版，所以 `FINP−INC` 幾乎是同一個分數的 test–retest。而 `B6P−FINP` 不含 INC。同樣含 INC 的 `B6P−INC` 為 0.529／0.468，與 `FINP−INC` 0.522／0.432 相當 ⇒ 「深度弱於尺度」這個結論不成立。GO_NO_GO §3.6 與 CE8 因此失效。
3. **S2 並未測試「救回 coarse 漏掉的事件」。** `s2_harness.py` 的候選是同一 K=10 個 coarse top-K 高分區間（再以 w28 全記憶反事實精修），指標是 α=0.01 的事件 F1，樣本為 A3 pilot20 + NAB 11 條，規則是「只細看 coarse 置信較高的一半」。#79 的假說相反：coarse 低於門檻、fine 才高於門檻的事件。GO_NO_GO §2、§3.2、CE3 把 S2 當作「這條路線已停止」的證據，是範圍外推。

**偏離／限制（誠實宣告）：**
- `p0_evidence.py` **無法完整重跑**：bundle 缺 `eread_per_series_arm_{DEV,HOLD}.csv`（FINAL-P／B3P／DIFF 臂的逐序列值）與 E-CAUSE 的 `cf_metrics_*.csv.gz`（CI 需要）。我改以 bundle 內有的 `eread_per_series_arm_*_DUAL.csv`（含 INC、B6P）、`addB_*`、`addA_*`、`pxd1_per_series_arm.csv`、E-CAUSE `CONFIRM_table_{AP,EVT,APT}.csv` 部分重算。已重算：T1 全部 12 列（含 ALL/Yahoo4/非 Yahoo7，VUS 與 AP）、T3、T3b 指定格、T2 中含 B6P−INC／(INC+B6)−INC／DIFF−INC／T60P−INC 的列、T4 點估計 60/60 格、T5／T5b。**未能重算**：T2 的 `B6P−FINP`、`B3P−FINP`、`FINP−INC` 三列（缺 FINP、B3P）、T4 的 bootstrap CI（只能核對它們被如實抄入 ROUTER 表：30/30 格與 T4 檔一致）。
- 外部文獻只做 3 次 web 搜尋（§4），未讀全文；結論標為 provisional。
- 我未查 kuo 上檔案是否仍存在，F0 可行性維持未驗證。

---

## 1. 判定挑戰

issue §5 要求自主判定四選一：`P0_GO_BOUNDED_PILOT / P0_NO_IDENTIFIABLE_ROUTING_SIGNAL / P0_PRIOR_ART_SUBSUMED / P0_DATA_OR_BUDGET_BLOCKED`。草稿給了「方法層級」＋「機制層級」兩個標籤，其中第二個是新造的。

### 1.1 為更寬鬆標籤辯護：`P0_GO_BOUNDED_PILOT`（最強版本）
- issue §4 明寫「P0 若值得做，可提出受控 CPU synthetic／既有 cache pilot 設計供下一次決策」；草稿提出的 F0（零 encode、CPU、<30 分鐘、一次性）**就是**這種 bounded pilot。把一個你要建議測試的東西標為 `SUBSUMED` 是自相矛盾的：issue §3 的 `PRIOR_ART_OR_SIMPLE_BASELINE_SUBSUMED` 前提是「H1/H2 成立但既有方法等效」，而此處 H1 根本沒被測過。
- 草稿用以證明「骨架已被覆蓋」的內部證據（S2、G2-D0、H4/H5）全都用 **final 層 coarse 訊號、挑已被 coarse 標出的候選**；#79 唯一新變因（router 訊號、救回 coarse 漏掉的事件）按定義不在其範圍內（見 §0-3）。
- 外部先例中，最像的 CS3F（2606.18749）依視覺側稽核自己的描述，是用 coarse token 相似度挑**參考 fine token**、「no pixel re-render」，且是 3D 醫學影像；它不是「挑 ROI 重編碼」。ViCrop 需要 query、層是用標註驗證集挑的。QueryDet、Lu & Zhang 需要訓練。因此「training-free、無 query、路由訊號為跨層偏離、重渲染 1-D 序列」這個組合確實在已檢索範圍內是空白（只是弱新穎性）。
- 成本極低（CPU、已讀資料）。**這個論證成立的前提是 F0 被修好**（§3）。

### 1.2 為更負面標籤辯護：`P0_NO_IDENTIFIABLE_ROUTING_SIGNAL`（最強版本）
- 可救回事件幾乎只存在於 Yahoo。草稿自己的 T3b 顯示 Zoom 在非 Yahoo 多為淨損失；`pxd1_per_series_arm.csv` 的事件數：A3 939、A4 835、A2 200、A1 178，非 Yahoo 七個 benchmark 合計僅 197 條事件（MSL 36、AWS 30、AdEx 11、Art 6、Traffic 14、Tweets 33、SMAP 67）。A3、A4 是同類人造異常生成器。因此 F0 的「location 層級」結果實質是 **1–2 個生成器家族上的結果**＝正是 owner 說不要再證明的「Zoom/T60 對 Yahoo 短異常有效」。F0 門檻 0（≥3 benchmark、單一 ≤70%）擋不住這件事：A2、A3、A4 就算三個 benchmark。
- Yahoo 每序列事件中位數 9–9.5，而 ρ=10% 時 K=3（A3：28 tile → 3）；一條序列 9 個事件、3 個 tile，M1 的上限與隨機基線都被 K 卡死；router 差異只能來自「選哪 3 個」。
- 每條序列的 Q_0.99 告警門檻（T=1680 時約 17 點）本身就是容量上限：9 個事件在搶 17 個告警點，「可救回」被改寫成「在 top-1% 內排位上升」，與事件是否「被看見」不同。
- 「可救回」若在 ±8 層級定義，E-CAUSE 顯示 zoom − coarse B6 的 EVT 只在 R_SHAPE4（+0.038）有正值、APT 全面為負，意味著比「免費 B6」多救的事件本來就少。
- **但我不採此標籤**：支撐它的最強 series 層級證據（§0-2 的 0.35 vs 0.52）是壞對比；而 location 層級的結果仍未見。宣告「無訊號」與草稿 §2 自己的理由一樣，會超出證據。

### 1.3 其餘兩個標籤
- `P0_DATA_OR_BUDGET_BLOCKED`：只有在 kuo 上 `run1/scores`、`pxd1_scores` 已不存在時才成立；草稿誠實標示「未驗證」。**這是 F0 的前置事實，應先查，而不是留給 owner 自己發現**（P1 項目）。

### 1.4 我的裁決
1. 方法層級：`P0_PRIOR_ART_SUBSUMED` 可保留，**但證據鏈要改**：刪去 S2「0.523 vs 0.430」當「選擇性已劣於全面」的證據，改為「S2 在 coarse-flagged 候選上停止；它不涵蓋漏判救回」；並刪除以 oracle 天花板排序為據的論證（§0-1）。剩下的支柱是：骨架的通用先例（QueryDet／ViCrop／VLM4TS Stage 2 之「加入漏掉區間」）、repo 內 G2/H4/H5 對 coarse-top-K 的停止、T3b 的資料族依賴、T5 的成本算術。這些足以支持「不建方法」，不足以支持「router 訊號不可識別」。
2. 機制層級：不要用 `H1_ZERO_ENCODE_DIAGNOSTIC_ELIGIBLE` 當判定標籤；寫成「`ROUTING_SIGNAL_UNTESTED`；F0 修正後可作為 bounded diagnostic」，並把「是否授權」保留給 owner。若硬要在四選一內，**我比較支持 `P0_PRIOR_ART_SUBSUMED`（方法）而非 `P0_GO_BOUNDED_PILOT`**，因為即使 F0 通過，也是 exploratory、只在 Yahoo、無方法貢獻；但草稿必須承認這個選擇是「價值判斷」，不是「證據已否證 router」。
3. 草稿 §5 的建議（「只有 owner 認為診斷章節值得才做」）合理；但它的先決條件是 F0 先修，否則 owner 授權的是一個可能被定義偏誤決定的實驗。

---

## 2. 逐項數值核對（GO_NO_GO.md、ROUTER_SIGNAL_AUDIT.md）

狀態：**VERIFIED**（我重算或在已提交檔逐字找到）、**UNVERIFIABLE**（bundle 缺原始資料）、**WRONG**。另標 **OVERSTATED**（數字對、詞過度）。

| # | 位置 | 主張 | 狀態 | 依據／正確值 |
|---|---|---|---|---|
| 1 | ROUTER §3.1 / T1 | INC／fine-everywhere／oracle 各臂 VUS 與 AP（ALL11、Yahoo4、非 Yahoo7，如 0.530/0.540/0.578/0.581/0.624/0.644；AP 0.395/0.427/0.467/0.428/0.494/0.549） | **VERIFIED** | 以 DUAL＋addB＋addA＋pxd1 重算，T1 的 12 個 ALL 列皆吻合到 3 位小數 |
| 2 | ROUTER §3.1 | 「DEV 與 HOLD 兩半各自排序相同」 | **WRONG（VUS）** | VUS：DEV oracle{INC,B6P}=0.608 > oracle{INC,INC+T60}=0.597；HOLD 反轉（0.543 < 0.551）。AP 兩半同序（DEV 0.486>0.450；HOLD 0.442>0.397）。所以 GO_NO_GO §3.4「VUS 0.578 vs 0.581」與 CE4 的 VUS 部分，在 HOLD 不成立 |
| 3 | ROUTER §3.1 | 完美 Zoom router VUS 不比完美選 B6 好；Yahoo AP：Zoom 0.384 < DIFF 0.466 < Chronos 0.613 | 數值 **VERIFIED**；解讀 **OVERSTATED** | 逐序列 oracle 增益 `E[(X−INC)+]` 隨差異分散度排序（VUS：T60 0.049，B6P 0.051，DIFF 0.094，CHR 0.114；對應 SD 0.085/0.152/0.170/0.200，而平均增益 +0.010/−0.030/−0.039/−0.059）。更差的視角天花板更高；且 B6P 是替換、Zoom 是融合，可部署性不同 |
| 4 | ROUTER §3.1 | 非 Yahoo：完美 Zoom 只比 INC 多 +0.009 VUS／+0.007 AP | **VERIFIED** | 0.542−0.533；0.515−0.508 |
| 5 | ROUTER §3.1 / GO §3.5 | Zoom 傷害：NAB_Tweets 90%、NAB_Art 83%、SMAP 64%；幫助：A3 98%、A2 86%、A4 81%（>0.02 VUS） | **VERIFIED**／**OVERSTATED** | 重算吻合（0.98/0.86/0.81；0.90/0.83/0.64）。但 NAB_Art n=6（5/6）、NAB_Tweets n=10（9/10），不應與 n=100 的 Yahoo 並列為「族群規律」；A1（n=64）未報 |
| 6 | ROUTER §3.2 / T2 | Spearman：`B6P−FINP` 0.35/0.32、`FINP−INC` 0.52/0.43、`DIFF−INC` 0.23/0.35 | `DIFF−INC` **VERIFIED**（0.232/0.351）；`B6P−FINP`、`FINP−INC` **UNVERIFIABLE**（bundle 缺 FINP）；T2 檔內數字與表一致 | 另核對：`B6P−INC` 0.529/0.468、`(INC+B6)−INC` 0.543/0.498（與 T2 檔一致）。**結論 OVERSTATED／無效**：見 §0-2；共用 −INC 項單獨就給 0.118/0.231 |
| 7 | ROUTER §3.3 / T3 | ALL11：Zoom 融合 +0.010/+0.032；深度融合 +0.002/−0.011；Zoom 上加深度 −0.000/−0.005；A3、A4 加深度約 +0.017 VUS | **VERIFIED** | A3 +0.017、A4 +0.018；AP 在 A3/A4 為 0.000/−0.003（草稿僅報 VUS，可補） |
| 8 | ROUTER §4 / GO §3.4 | E-CAUSE T4 表 30 格點估計與 CI | 點估計 **VERIFIED**（60/60 格對 `CONFIRM_table_*.csv`）；CI **UNVERIFIABLE**；抄寫 **VERIFIED**（ROUTER 表與 T4 檔 30/30 一致） | |
| 9 | ROUTER §2.5 | R_PT：EVT +0.040 [+0.025,+0.056]、exact AP +0.332 | **VERIFIED** | `ECAUSE_REPORT.md` L85、L140 |
| 10 | ROUTER §2.3 / T5 | 24,057 coarse、25,533 fine-everywhere；ρ=10% 總量 1.115×；dual-everywhere 2.061×；16 tile bank 1.337×；Yahoo 100% <8 tile；A3 28 tile → 2/3/6 | **VERIFIED** | `T5_cost_arithmetic.csv`、pxd1 的 T//60 中位數 28、ceil(ρ·28)=2/3/6 |
| 11 | GO §3.8 | fine-everywhere 只比 coarse 多 6% 影像 | **VERIFIED** | 25533/24057=1.061 |
| 12 | ROUTER §2.3 | 12.2 ms／窗；encode 佔 16.9%（293.8/1,740.7 s） | **VERIFIED**（來自 `info.json`）；注意 | `EREAD_RESULT.md` 的 run 牆鐘為 1,752.6 s，與 info.json 加總 1,740.7 s 不同（0.7%），應註明口徑 |
| 13 | GO §3.8 | 「對 492 條序列，fine-everywhere 額外 encode 是分鐘等級」 | **VERIFIED（算術）** | 25,533×12.2 ms≈5.2 分；但這是 GB10 上 E-READ 的 hooked forward，不含 T60 渲染／matching |
| 14 | ROUTER §2.4 | FWHM：P-only ≈20、FIXED 融合 ≈29.5 | **VERIFIED（近似）** | `I65_DIAGNOSIS.md`：P-only 20、融合 27–30；29.5 精確值我未在 bundle 找到 |
| 15 | GO §3.1／ROUTER §5 CE3 | S2：A3 全細看 F1 0.523、只細看 coarse 置信較高一半 0.430、隨機 0.429 | 數值 **VERIFIED**（`S2_RESULT.md` L21、L38、L48）；使用方式 **OVERSTATED** | 範圍：A3 pilot20、K=10 coarse top-K 候選、w28 全記憶反事實、事件 F1@α=0.01、中位數切分。S2 檔頭另有「審查修正（S2_REVIEW_AMENDMENT.md）」指出 ORACLE_F1 是 heuristic（NAB 精確上界 +0.080 全來自 AdEx）；草稿未引用該修正 |
| 16 | ROUTER §5 / GO | S2 ccon AUC 0.683 | **VERIFIED** | `S2_RESULT.md` L38；F0 的事先預測引用它，但 S2 的 ccon 是「候選層級、已被標出的候選」 |
| 17 | GO §2、PRIOR_ART | G2-D0「幾乎沒有方法貢獻」 | **VERIFIED** | `g2/G2_D0_FEASIBILITY.md` L96 |
| 18 | PRIOR_ART | H4 47 張＝1.88×；H5_NO_INCREMENT；P1C_GATE_FAIL | **VERIFIED** | `h4/H4_CPU_ATTEMPT2_RESULT.md` L11；其餘字串在 `paper/appendix/evidence_rows_O1.csv` 等出現 |
| 19 | ROUTER §1 / CE1 | E-READ：B3 GUARD −0.161、B6 GUARD −0.052；GA 0.0 | **VERIFIED** | `EREAD_RESULT.md` L10、L49–50。注意 B6 GUARD 的 CI [−0.076,−0.028] 排除 0，所謂「傷害較小」仍是顯著傷害 |
| 20 | ROUTER §1 | 「P→LMP 單因子 −0.091」 | **UNVERIFIABLE（符號）** | `EREAD_RESULT.md` L25 寫的是 +0.0913（one-factor reversion 的損失量）。請統一符號慣例 |
| 21 | GO §3.5、ROUTER §3.1 | 「E-HYB（κ）與 PAPER11-SCALE-P0 都沒找到 label-free 族群判別」 | **UNVERIFIABLE／可能 OVERSTATED** | E-HYB 的 κ=max(DIFF)/p99(DIFF) 是「spike-gated 融合開關」（`E_HYB_PREREG.md`），不是為族群判別設計；我未在 bundle 看到「族群判別失敗」的檢定。需附出處行號 |
| 22 | ROUTER §5 CE5 | E-CAUSE 數值 kNN 13/14 類不輸 tile | **VERIFIED**（用語要修） | `ECAUSE_REPORT.md` L234、L277：13/14 類「未能勝過簡單數值 kNN」，非「kNN 不輸 tile」的同義全稱 |
| 23 | ROUTER §1 | 「這不是 normal-only 校準…正確名稱是 transductive robust calibration」 | **VERIFIED（草稿自己正確）** | 但 F0.4 內文與 GO §3.3 仍稱「各層 robust 校準後的淺層高／深層低偏離差」，且 issue 用語是 normal-only。建議全文禁用 "normal"；另外 OEWK 距離在平坦序列會 MAD=0，需 ε 規則（草稿未定義） |
| 24 | ROUTER §3.2 | 「必要條件篩檢」措辭；「兩邊都是用標籤算的效能差」 | **OVERSTATED（部分）** | 草稿有如實揭露，但 GO §3.6 又把它升級成「深度差不比尺度差更能預示 Zoom 增益」並放進「證據鏈」。series 層級、label-based、共用 INC 項的共變不是 router 證據，也不是反證，只能作為不下結論的描述。 |
| 25 | GO §3.4 末句、ROUTER §4 末 | 合成 fixture「定義了 router 能爭取的上限」 | **OVERSTATED** | fixture 是 reference-only 記憶、fine-everywhere、`R_*` 人造事件；它不能定義真實資料的天花板。草稿其他處有標示 fixture，此句需降級為「在該 fixture 上」 |
| 26 | README／GO | 「488 條 = DEV 245 + HOLD 243」 | **VERIFIED** | `eread_split.csv`：DEV 249/HOLD 243（含 4 條無標籤）；labeled 共 488 |
| 27 | GO §6 | `T60_PONLY` 為標籤可見下八變體選出 | **VERIFIED（結構）** | `pxd1_per_series_arm.csv` 有 8 個 T60/WIDE/W240 臂 |
| 28 | GO §3 第 7、ROUTER §2.1 | ρ≤20% 時選中 tile 太少、bank 不足、選到的 tile 會聚在同一事件附近 | **UNVERIFIABLE（最後一句）** | 聚集性是推論，沒有 per-tile router 資料 |
| 29 | GO §2 | 「在目標族群，全面細看優於選擇性（S2：0.523 vs 0.430）」 | **OVERSTATED** | 見 #15；且「目標族群」在 S2 是 A3 的 20 條 |
| 30 | GO §3.2 | 「S2 已以 `S2_NOT_IDENTIFIABLE_STOP` 停止『選擇性細看』路線」 | **OVERSTATED** | S2 結論自己限縮：「不代表所有可能的候選層級訊號都不存在」（`S2_RESULT.md` §5） |

**未被草稿核對、值得一提的缺口：**T1 以 11 benchmark 等權；Yahoo A3/A4 同生成器各占權重，非 Yahoo 的 NAB 各只有 5–16 條序列，卻與 A3 等權，ALL11 對小 benchmark 的變異很敏感。

---

## 3. 協定攻擊：`CANDIDATE_RESCUE_PROTOCOL.md` F0／F1

### 3.1 (a) 洩漏／循環：「可救回」定義對各臂的結構性偏袒
定義：e 可救回 ⇔ max_e S_c < Q_0.99(S_c) 且 max_e S_f ≥ Q_0.99(S_f)，S_c=z_INC，S_f=(z_INC+z_T60P)/2。

1. **S_f 含 0.5·z_INC，結果端與 R_INC／R_FINP／R_UNC 共用同一訊號。** 要讓 S_f 過門檻，事件的 z_INC 不能太低；因此「可救回」事件系統性地是 coarse 的「近門檻」事件。tile 分數＝z_INC 的 max 或 |z_INC−Q|，在構造上就會在近門檻處有較高機率。這是**機械性的優勢**（結果由 z_INC 定義，router 又讀 z_INC），不是「預測可救回性」。
2. **R_D6 = z_B6 − z_FINAL 被反向懲罰**：它依定義偏好 z_FINAL 低的 tile，而 S_f 需要 z_INC 高到某程度才能越過 Q_0.99(S_f)。同時 D6 用 FINAL|P，可救回的 coarse 基準卻是 INC(FINAL|LMP)——**兩者尺度不同**，D6 減掉的不是定義「漏判」的那個分數。
3. **另一方向的偏袒：**R_INC 的預算先被「已在告警中的 tile」吃掉（這些 tile 的事件按定義不可救回），這使 R_INC 在 M1 上被**低估**；R_UNC（|z−Q|最小）一半預算花在門檻上方。D6 與 R_SCALE 不受影響。因此整體淨方向不明——這本身就說明定義不公平。
4. **條件 4（harmful tile 比例 ≤ R_INC）**：harmful 要求「coarse<Q_0.99 且 fine≥Q_0.99」；R_INC 的預算大量落在 coarse 已超門檻的 tile，這些 tile 按定義不可能 harmful ⇒ R_INC 的 harmful 比例被機械性壓低；D6 偏好低 coarse tile，恰好落在 harmful 可發生的區間。**條件 4 在構造上對 D6 不利**（與草稿自己預測 H1 會失敗的方向一致，但原因是定義，不是訊號）。
5. **選層用過標籤。** D6 取 B6 是因為 E-READ 帳本顯示 B6 在 TARGET 有益（標籤可見）；F0.7 的限制清單沒列這一項。D3、D6⁺ 的次要地位也是標籤前的選擇。
6. **「max over 5 個對手」比較偏向對手的 winner's curse**：條件 1 是 `M1(R_D6) − max{…}`；若 max 是在點估計上取、再對差值做 bootstrap，比較對象被挑過；若 max 在每次 bootstrap 重新取則 CI 才正確。草稿沒寫。

**我建議的更公平定義（miss-pool 協定）：**
- 令 C₀ = 「無 coarse 告警」tile（tile 內 max z_INC < Q_0.99(z_INC)）。**所有 router 只在 C₀ 內選 K 個 tile**（K 仍由 ρ 與全部 tile 數定）。這樣所有臂都不能把預算花在已偵測的 tile，R_INC 與 R_UNC 退化為「次高分」而非「已告警」。
- 以 **tile 為單位的主指標**：在 C₀ 內，tile 為 rescuable 若其內有一事件，其 `argmax S_f` 落在該 tile，且 max S_f≥Q_0.99(S_f) 而 max S_c<Q_0.99(S_c)。主指標改為 **C₀ 內的 AUROC／precision@K 的「相對隨機提升」**，加上以 router 為共變量的 **conditional logistic／partial AUC**，檢驗 D6 是否在 R_INC、R_SCALE、R_DIFF、R_B6 之外有增量資訊——這直接對應 owner 的成功條件「多深度訊號預測可救回性」。
- 把「coarse 基準」改為**免費最強的 coarse 融合**（INC 與 B6 的 z-mean，零額外 encode），否則可救回事件包含「免費 B6 就已救回」的部分，R_B6 與 D6 會因此被灌水，且違反 issue RQ-B「必須勝過路由分數本身」。
- 事件改用「事件內 S_f 最大點所在 tile」歸屬，避免事件只擦到被選 tile 邊緣就被計為命中（現行「與任一選中 tile 有交集」會高估，尤其對 >16 點事件）。
- 校準改為 **per-series ECDF／rank 正規化後再相減**，並加入 variance-matched 控制（R_ABS = max|z_B6 − z_INC| 的隨機層配對版，或 D9 = z_B9−z_FINAL）：robust-z 只對齊中位數／MAD，不對齊尾部，差分的 max 會偏向高方差 tile。
- 對 MAD=0 的平坦序列定義 ε 或跳過規則。

### 3.2 (b) 協定漏掉的混淆
1. **tile／patch 相位**：tile 格 `[60i,60i+60)` 與 coarse 窗 step 60 同相位，且 coarse patch 為 16 pt、fine patch 為 4 pt，事件落在 tile 邊緣時 fine 的上下文被截斷，可救回性受相位影響；router 的 tile-max 也受同一邊界影響。需要一個「格網平移 30 點」的敏感度分析（router 與 outcome 一起平移，兩者結論不得翻轉）。
2. **事件長度與 tile-max 的關係**：長事件跨多個 tile，命中機率高；F0.7 只做分層報告，應在主指標就以長度分層或加權。
3. **一條序列多事件搶告警容量**（見 §1.2）；Q_0.99 對 T 不同的序列意義不同（T=1680→17 點；SMAP T 數千→更多），需報「每序列告警點數」。
4. **S_f 尾端未定義**：`T mod 60` 尾端點的 S_f 缺失，與 Q_0.99(S_f) 計算相互作用（草稿只說「列為不可救回」，沒說 Q_0.99 的母體是否含尾端）。
5. **T60P 是標籤可見下選出的臂**（已列），且 transductive bank＝全部其他 tile（含其他事件 tile），對事件密集的 A3/A4 與稀疏序列的記憶品質差異極大——這是另一個 benchmark 身分入口。
6. **多重比較**：4 個條件 × 2 半 × 2 事件定義，沒有 Holm／closed-testing 說明。

### 3.3 (c) STOP 門檻是否可達、是否有意義
- 我統計了 pxd1 事件數：全體 2,349 條，A3 939、A4 835、A2 200、A1 178，非 Yahoo 合計 197。可救回事件的絕對數可能 ≥30，**門檻 0 幾乎必然通過**，因此沒有篩選力；真正的風險是**幾乎全來自 A2/A3/A4**。建議把門檻 0 改為「**非 Yahoo 家族 ≥ 30 條可救回事件**，否則 F0 的結論標為 YAHOO_ONLY 並禁止寫成一般機制結論」。
- 等權 benchmark 平均在 NAB 小 benchmark（5–16 條序列）無可救回事件時 M1 未定義；草稿未規定缺值處理。建議以序列為單位的分層 bootstrap、只對事件數≥N_min 的 benchmark 報 per-benchmark，主結論以「Yahoo／非 Yahoo」兩組分開，不做 11 等權。
- 「兩半都必須通過、且 CI 下界>0」使每半的檢定力約減半；而且四個條件為 AND，對 H1 通過的檢定力極低、對 `F0_H1_FAIL` 的先天機率很高；草稿自己事先預測會失敗。這等於一個**幾乎必然給出 NO 的實驗**。建議：預先寫明效力分析（以 DEV 外的可得資訊，例如只用 series 數與事件數做模擬），改為「合併兩半的單一主檢定＋兩半方向一致」。
- M1 在 K=3、每序列約 9 事件時是粗粒度離散量；隨機基線約 K/n_tile≈0.107，+0.05 的差距約為基線一半，但 tie 與同一 tile 多事件會造成大量重複；應以序列為重抽單位（草稿有）並另報有效樣本數。

### 3.4 (d) 讓正向結果偽造的途徑
1. **Benchmark 身分**：A3/A4 的人造尖峰＋序列內事件密度＝router 只要選到 |diff| 大的 tile 就命中；R_DIFF 在此會非常強；任何與 |diff| 相關的訊號（含淺層偏離）都會得到「正」。需要 **DIFF-partial 檢定**（控制 R_DIFF 後 D6 還有增量嗎）與 **僅看 DIFF 未選中的可救回事件**的子分析。
2. **事件長度**：短事件同時令淺層偏離高、令 Zoom 有用（草稿 F0.7-3 已承認）；但只做分層報告，不排除。
3. **相位／格網對齊**：同相位 tile 與 coarse 窗使 B6 的高偏離位置與 tile 重疊程度系統性高於隨機；加平移控制。
4. **樂觀的 full-bank fine 分數**：S_f 用 full bank 計算，使「可救回」集合比部署時大；router 的命中率因此偏樂觀，且不同 router 受影響不同（選擇性部署下，被選 tile 聚集會降低 bank 品質，D6 與 R_INC 的聚集程度不同）。應加「bank 降級」版本（只用 16 個隨機參考 tile）作為敏感度，至少在 F0 內以 CPU 模擬（若 T60 向量為 per-tile，可用子集重算 k3；若否，標 UNAVAILABLE）。
5. **多尺度／多層同源**：B6P 與 FINP 同一次 forward，B6 與 T60P 的相關性（T3 顯示重疊）會讓 R_B6 與 D6 對 T60-可救回事件有天然關聯；需報 `corr(z_B6, z_T60P)` 在事件內與事件外。

### 3.5 (e) F0 是否真的測 owner 的成功條件
Owner 條件：multi-depth signal 預測**局部再編碼的實際可救回性**，而不是「B3 看得到擾動」或「Zoom 對 Yahoo 有效」。
- **部分達成**：以 `rescuable`（coarse 漏、fine 救）當結果，router 為 label-free，方向正確；R_B3 作為「淺層看得到」的對照也在。
- **未達成之處：**
  1. 結果是「選中率（recall at K）」而非「預測」；沒有連續的預測性指標（AUROC／calibration）作主指標；AUROC 只列為 F0.7-4 的「必報」。
  2. 因 §3.1 的循環性，M1 可能量到的是「近門檻」而非「淺層看見深層漏掉」。
  3. 可救回集合以「T60P final 層 fine 視角」為準，而 E-CAUSE 顯示免費 B6 視角已拿大部分偵測增益；「救回」應相對**免費最強 coarse**（INC+B6）定義，否則 F0 偏向測「B6 是否看得見」，也就是 owner 說不要證明的那件事。
  4. 結果端 ≈ Yahoo 專屬（§1.2），所以「Zoom 對 Yahoo 有效」與「D6 預測可救回」難以分離。
  5. F1 的 STOP（負例 (a) 選中率≥真事件 50%）才是真正檢驗 CE1「淺層被正常尖銳結構誤導」，但它被放在 F0 通過之後；F0 若失敗就永遠看不到它。若 owner 重視機制問題，應把「斜率／幅度匹配的正常短脈衝」負例的**零 encode 版本**（用既有 E-CAUSE 的 coarse 分數，看 D6 是否在正常尖峰上抬高）提到最先做，因為它只需要 E-CAUSE 已有的向量。

---

## 4. 先例攻擊

### 4.1 比宣稱更弱的地方
1. **「已被覆蓋」多為通用骨架，個別碰撞強度不一：**
   - CS3F（2606.18749）：是 3D 醫學影像；視覺側稽核自己寫路由是挑「要搜尋的參考 fine token」、fine token 由較細粒度池化得到、**無像素重渲染**。PRIOR_ART_COLLISION §1 把它列為「固定預算＋未選處 coarse fallback」的覆蓋證據，過強；最多算「training-free、transductive、coarse 路由」的類比。
   - ViCrop：需 query；層以標註驗證集挑選（稽核自述）；不是無標籤 router。
   - Lu & Zhang（Sci Rep）：兩階段模型皆需訓練、多變量；是「固定 ρ 保留」的先例，但不是 training-free／frozen-encoder。
   - VLM4TS Stage 2：依 AAAI 版本，它把**全序列圖＋ViT4TS 候選**交給 VLM，請它刪除候選並「加入漏掉區間」；並**不**以 frozen CLIP 對 ROI 重編碼＋融合。就「救回漏判」這個目標，它是更接近的先例；就「機制」是不同的（VLM 推理，非重編碼）。草稿稱它是「候選重繪」的覆蓋，描述需更精確。
   - Q-Zoom（訓練）、Thinking-Once（無重編碼）：稽核已標明；PRIOR_ART_COLLISION 將它們放在「只有 query-conditioned attention 的先例」是公平的。
2. **「none found」的搜尋基礎薄弱**：無引用圖、AWAD／TunCLIP 僅摘要、Qiu et al. 未取得、PatchCore／PaDiM／SPADE／APRIL-GAN／STPM／RD4AD 的層組合來自記憶、OOD／hallucination 層分歧只做過一次通用搜尋；草稿已揭露這些，但 GO_NO_GO §3.3 仍把「唯一未被佔據的元件」寫成證據鏈第 3 項，應註明「SNIPPET／ABSTRACT_ONLY 不得算作無碰撞」（TS 側稽核 §5-6 自己的警告）。
3. **arXiv id 核對只驗標題與日期**（`arxiv_id_verification.json`），不驗內容；摘要用的是「內文碰撞」描述，不應因 id 通過核對而增加信心。
4. 「S2／G2／H4／H5 已把同骨架做過四次」這個說法 **在『救回漏判』這個子目標上不成立**（§0-3）。

### 4.2 可能遺漏的先例（僅 3 次搜尋，provisional）
搜尋記錄（均為 web_search，未讀全文）：
1. `training-free time series anomaly detection rendered image ViT zoom re-render suspicious segment coarse-to-fine 2026` → 命中 VETime、VLM4TS（AAAI 2026 版）、ITF-TAD（2408.14756，影像基礎模型、training-free，但為 scalogram＋PatchCore，無路由）、以及影片異常的 GtS（2608.11260，training-free 由粗到細，用文字引導，非跨層）。**未發現**把跨層偏離用作 ROI 路由的 TS 工作。
2. `intermediate layer vs final layer disagreement guides region re-encoding zero-shot anomaly detection training-free CLIP refinement` → 命中 FiSeCLIP（用中間層 attention 取代最後層 attention，是「改輸出」而非路由）、VisualAD、MRAD、OOD 中間層融合（2510.05782，training-free，但是分數融合）。**未發現**直接碰撞，但 FiSeCLIP／OOD 那條線屬於「中間層對最後層的修正」，draft 的視覺側應引用並說明為何不同。
3. `adaptive resolution line plot rendering time series anomaly detection vision model re-render uncertain windows higher resolution` → 只回到 VETime（Anomaly Context Windows 圍繞異常建立自適應視窗，但是訓練式）、VLM4TS、VAN-AD。**未發現**新碰撞。

結論：我沒有找到能把「跨層分歧作為 ROI router」直接歸零的先例，但檢索深度很淺，且 VETime 的「adaptive windows around anomalies」與 VLM4TS 的「add missed interval」都應放進「救回漏判」列。

---

## 5. 建議修改（優先序）

### P0 必改
1. **刪除或重寫 ROUTER §3.1 的 oracle 天花板論證與 GO §3.4／§3.1 對應句**：加上 `E[(X−INC)+]` 與差異 SD 的對照（§2 #3），說明天花板排序反映視角離散度；明寫 VUS 的 B6P 與 T60 的 oracle 排序在 DEV／HOLD 反轉，並**更正 ROUTER §3.1「兩半排序相同」為只對 AP 成立**。
2. **刪除「深度 0.35 < 尺度 0.52」作為 GO §3.6 與 CE8 的證據**，或改成等價對比（`B6P−INC` vs `FINP−INC` 同含 INC；0.529/0.468 vs 0.522/0.432），並註明共用 −INC 的基線相關（0.118／0.231）。
3. **修正 S2 的引用範圍**：GO §2、§3.2、CE3、PRIOR_ART §1 必須寫成「S2 測的是 coarse top-K 已標出候選（A3 pilot20、w28 CF、事件 F1@α=0.01、中位數切分），不涵蓋漏判救回」；並引用 `S2_REVIEW_AMENDMENT.md`。
4. **不把 `H1_ZERO_ENCODE_DIAGNOSTIC_ELIGIBLE` 當判定標籤**；改為 `P0_PRIOR_ART_SUBSUMED`（方法）＋「`ROUTING_SIGNAL_UNTESTED`（非標籤，敘述）」，並明說這是價值判斷。
5. **F0 在授權前必須改寫**：miss-pool 協定（所有臂只在無 coarse 告警 tile 中選）、tile 層級 AUROC／partial AUC 作為主指標之一、coarse 基準改為免費最強融合（INC+B6）、D6 與 outcome 基準尺度一致（INC vs FINP）、事件以 `argmax S_f` 所在 tile 歸屬、條件 4 改為在 C₀ 內正規化比較。
6. **門檻 0 加入「非 Yahoo ≥30 條可救回事件」**，否則結果標為 `YAHOO_ONLY_NOT_A_GENERAL_MECHANISM`。
7. **先在 kuo 上驗證 `run1/scores` 與 `pxd1_scores` 是否仍在**（一個 `ls`＋sha），再要求 owner 決定；若不在，判為 `P0_DATA_OR_BUDGET_BLOCKED` 的 F0 子狀態。

### P1 應改
1. 在 ROUTER §3.2、GO §3.5 加註：NAB_Art n=6、AdEx n=5、Tweets n=10；補報 A1（n=64）。
2. T1 補一欄「逐序列差 SD」與「E[(X−INC)+]」，避免後人再讀成 router 天花板。
3. 補報 AP 在 A3/A4 的「加深度」增益（0.000/−0.003），與 VUS 的 +0.017 並列。
4. 全文禁用 "normal-only"／"各自正常參考校準"；定義 MAD=0 規則；補 rank-normalised D6 與 variance-matched 控制臂（D9、隨機層配對）。
5. 統一 E-READ 牆鐘口徑（1,752.6 s vs 1,740.7 s）與 P→LMP 的符號。
6. GO §3.5 的「E-HYB／PAPER11-SCALE-P0 找不到 label-free 族群判別」補行號，或降級為「未見」。
7. PRIOR_ART_COLLISION：把 CS3F 改列為「training-free/transductive coarse routing 的類比（無重渲染）」；VLM4TS Stage 2 補「add missed intervals」並說明機制不同；SNIPPET/ABSTRACT_ONLY 項目從「覆蓋」欄移到「未判」。
8. F0 加入：格網平移 30 點敏感度、事件長度分層納入主檢定、bank 降級敏感度、多重比較（Holm）。
9. 把 F1 的「正常斜率／幅度匹配脈衝」負例的零 encode 版（利用已存在的 E-CAUSE 向量）提前到 F0 之前或並列。

### P2 可選
1. 把 `p0_evidence.py` 的輸入缺失（FINP/B3P 逐序列檔、cf_metrics）寫進 README 的「重跑」節，附 sha。
2. 在 GO §3.8 補上「節省計算」只是次要目標：owner 的 RQ 是救回漏判，成本論證不應單獨支撐 NO-GO。
3. T4 加 `B6 tile` 的 APT 列，驗證「APT 全面為負」是否也適用於 B6 tile。
4. 文件間 DEV/HOLD 用語統一：HOLD 不是盲測（草稿已提，F0 摘要處也應重複）。

---

## 附：我實際執行的重算（可重現摘要）
- T1：用 `eread_per_series_arm_{DEV,HOLD}_DUAL.csv`（INC、B6P）、`addendum_B/addB_*`（Z2_DENSE_MEAN、Z2_DEPTH_MEAN、Z3_MEAN）、`addendum_A/addA_*_{DIFF,CHRONOS}.csv`（DUAL_MEAN、DIFF）、`pxd1_per_series_arm.csv`（T60_PONLY）重建 488×arms 表；INC 與 addB 的 INC 逐序列 `allclose`；T1 的 ALL11／Yahoo4／非 Yahoo7 × VUS／AP 的 6 臂全部吻合。
- 逐序列差分散：`E[(X−INC)+]`、SD、平均增益（VUS，11 benchmark 等權）。
- T2：`DIFF−INC`、`B6P−INC`、`(INC+B6)−INC`、`T60P−INC` 與 `−INC` 的 within-benchmark Spearman 平均。
- T4：以 `CONFIRM_table_{AP,EVT,APT}.csv` 的臂×類別平均值重算 4 個對比×5 regime×3 指標＝60 格，與 T4 檔差 <0.004；並比對 ROUTER 表抄寫 30/30 格。
- T3b、T5、T5b：重算吻合。
