# CORRECTIONS_R1_R3 — Paper-P0 文件修正（回應 PR #59 review 5762959811）

> 基準：修正前 HEAD **3239abe**。範圍：docs-only。0 GPU、0 encode、0 下載、0 調參，沒有改動任何封存協定或已執行結果。
> 本輪讀取的已提交檔案（唯讀）：`elayer/E_LAYER_PREREG.md` §2、`elayer/resultsA/elayer_A_result.json`、`elayer/resultsB/E_LAYER_B_APPENDIX.md`、`elayer/resultsB/b0v3_audit.json`、`elayer/runB/elayer_b0_audit_v3.py`（均在 PR #55 head 0997d52），以及 `mm/p3_holdout_run/out/p3_per_series_arm.csv`@ba37afc（已讀的 P3 資料）。另以 raw README 原檔核對 OmniAnomaly README。
> `b0v3_audit.json` 只讀了 `orig`、`status`、`exact_frac`、`affine_frac` 與欄位型別；**沒有統計 720 條的 `has_labelled_anomaly` 值**。

## 1. 必修項目

| 項 | Reviewer 要求 | 我的查核 | 判斷 | 修改位置 |
|---|---|---|---|---|
| R1 | D1 第 9 列 E-LAYER Stage A 的資料寫錯 | `E_LAYER_PREREG.md` §2：A3 100 ＋ NABDEV 11。14 個文件中沒有其他把 A4／NABU 歸到 E-LAYER Stage A 的地方；`evidence_rows_MM_E.csv` E-06 正確；E-HYB Stage A（D1 第 11 列、E-10）確實用了 A3／A4／NABDEV／NABU／ELB，維持不變 | **同意** | `EVIDENCE_MAP.md` 第 9 列 |
| R1+ | 寫明 UCR 73 好／6 差另有 3 平 | 由 `p3_per_series_arm.csv` 重算：UCR AP_k3_ovl−M0 73／6／3（82）；WSD 36／39／4（79）。附帶：UCR AP_k1_ovl−M0 也是 73／6／3（平均不同：0.5153 vs 0.4826） | **同意** | `EVIDENCE_MAP.md` 第 5、6 列；`TRADEOFF_AND_BASELINES.md` §1；`CLAIM_EVIDENCE_GAPS.md` C1 |
| R2 | D5 §3.2 高估 source-disjoint 確認能力 | `E_LAYER_B_APPENDIX.md`：SMD 40 channel 來自 23 台；README：SMD 28 台。由 `b0v3_audit.json` 的 metadata：720 條 `NOT_SELECTED_QUOTA` 分屬 28 台；不在 23 台之內的 5 台為 machine-2-2／3-1／3-11／3-7／3-9，共 121 條 channel | **同意**，並補一點：B0 v3 已依「非常數且 `interpretation_label` ≥ 1 點」預篩全部 784 條 SMD channel（腳本第 3、88 行），所以 720 條在 channel 層級**已有 label-presence 選取**；原文「未經內容測試、渲染、評分」字面正確，但漏掉這一點 | `REVIEW_DECISION.md` §1 IR3、§2 第 2 點、§3.2（重寫，原文逐字保留在 `<details>`）、§4；`CLAIM_EVIDENCE_GAPS.md` G-c；`EVIDENCE_MAP.md` 第 12 列、§3 第 3 點；`THESIS_OUTLINE_AND_POSITIONING.md`「最有價值的補強」；`appendix/evidence_notes_MM_E.md` C5 第 3 點 |
| R3 | SMD 兩種標籤的用語矛盾（D5 vs prior-art） | 確認矛盾：D5 原把 `interpretation_label` 當「主要偵測標籤」，prior-art 第 11 列寫它「不得當偵測 GT 或用於建區間」 | **同意**。改成一個統一定義：(T-M) 標準 machine-level detection 用 `test_label`，須先定義 38 channel → 1 machine score 的 label-free aggregation；(T-C) per-channel attribution proxy 用 `interpretation_label`，只主張代理任務、揭露 label-presence 選取。D5 不指定哪一種是唯一主要確認 | `CLAIM_EVIDENCE_GAPS.md` G-b（新增統一定義，原句保留）；`REVIEW_DECISION.md` §3.2 第 3 點；`appendix/prior_art_positioning.md` 第 11 列與 §3 未核對清單；`TRADEOFF_AND_BASELINES.md` 先例表 SMD 列 |

## 2. 非阻擋的術語與敘事修正（§1 D3、§3）

| 項 | 要求 | 處置 |
|---|---|---|
| D3 術語 | `SMALL_LOSS` 改標為負向點估計／未確認損失 | 改名 `NEG_POINT_EST`（VUS，CI 含 0）與 `NEG_POINT_EST_NO_CI`（F1，無 CI）；`oewk_vs_m0_all_families.csv` 的 `label` 欄同步改名並保留 `was SMALL_LOSS`；F1 表的「小輸」同步改寫 |
| 軸分解 | +0.1235／+0.1650／+0.0016 是固定路徑的算術拆解 | **同意**。M0 的 median 含 query 本身，AP_med_self 排除自己，所以第一步同時改變原型形式與 self-matching set（附錄 C10 早已列出「需 M1 arm 才能分離」）。已在 D1 第 7 列、D2 C3、D3 §2、D4 RQ2 與兩份附錄筆記改寫 |
| k1 進主表 | UCR k1 0.5153 > k3 0.4826 不可藏在附錄 | D3 §2 原本就把 k1 列在 arm 表第一列；另在 D2 G-f 與 D4 第 5 章明寫「方法主表並列 k1，主判定仍為預封存 k3」 |
| 新穎性上限 | 不要預先鎖死為分析型論文 | **同意**。D5 §2 第 1 點改寫，原句在修改處註明 |
| MuSc 公式 | 方法章定稿前核對 | 本輪**未完成**；仍為 `NOT_VERIFIED`，是寫方法章之前的 docs-only 工作 |

## 3. 我保留或部分不同意的地方

1. **「cluster 數 5 → 不足」需要數字支撐。** 我同意 5 台 machine 不能直接拿來做確認性判定，但「不足」目前是定性判斷。D5 §3.2 第 2 點因此要求先用已讀的 23 台 machine 做 design arithmetic（CI 寬度／power），而不是直接宣告「永遠不夠」。若 SMD 之後被用作描述性的 transfer check，結論的強度應由這個估計決定。
2. **E-OEWK-SRC 的價值不只在「跨來源」。** OEWK 從未在 SMD 上評分過，而 SMD 是 A0 很強、|diff| 很弱的 regime（E-LAYER Stage B 描述值 0.426 vs 0.165）。即使只有 5 台 machine，它仍可回答「OEWK 在 vision 已經很強的 regime 是否會傷害 A0」這個安全性問題。這是比「跨來源泛化」弱、但有用的問題。我把它記在這裡，不改變 Reviewer「不封存」的判定。
3. Reviewer 寫「SMD 官方只有 28 台」：已用 README 原檔核對為真（28 台、38 維）。

## 4. 自審清單

- [x] R1：E-LAYER Stage A 只寫 A3 100 ＋ NABDEV 11；全文搜尋 A4／NABU 與 E-LAYER 同列的位置，只有第 9 列一處錯誤。
- [x] R1+：UCR／WSD 平手數由逐序列 CSV 重算後寫入。
- [x] R2：§3.2 第一行寫出 ≤ 5 台上限；`OEWK_GAIN_CONFIRMED_SRC` 撤回；改為需先過資格、power、任務定義三項審查的條件性候選；明寫「本 Paper-P0 不批准封存或執行」。
- [x] R2：所有說「720 條仍未讀／可留給確認」的地方都加上 label-presence 預篩、5 台上限與同一 family 的限制（D1、D2、D4、附錄）。
- [x] R3：兩種任務的定義只寫在 D2 G-b 一處，D5 與 prior-art 引用它，不再互相矛盾；D5 不指定主要標籤。
- [x] 沒有刪除歷史：D5 §3.2 原文逐字保留在 `<details>`；其他句子級修改在原處註明原句或在本檔記錄。
- [x] 沒有新的 GPU、encode、下載、模型選擇、標籤讀取；沒有改動封存協定或結果檔。
- [ ] MuSc §3 公式核對（非本輪必修，留待方法章）。
