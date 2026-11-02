# MM：ViT4TS Stage 1 memory matching（ad-hoc 探索，2026-10-31）

## 目前判定／修正索引（2026-11-02；回應 PR #51 Reviewer 修正任務 comment 6580939919）
- **勘誤與限縮全文：** [`P51_REVIEW_CORRECTIONS.md`](P51_REVIEW_CORRECTIONS.md)。只讀，0 encode、0 label access；下方原文保留不改。
- **封存判定不變：**
  - UCR：`MEMORY_GAIN_CONFIRMED`（+0.2901，97.5% CI [+0.2177, +0.3650]），屬於 `SEQUENCE_DISJOINT_WITHIN_FAMILY_VALIDATION`，**不是** source-disjoint（82 條＝82 個內容群集）。
  - WSD：`INCONCLUSIVE`。
- **下方舊段落被限縮的說法：**
  1. 「增益來自 median → kNN」改為：原型壓縮（+0.1235）與距離聚合 median→k3（+0.1650）兩軸都有貢獻，時間排除約為 0（+0.0016）。
  2. 「勝過 TSB-AD MP」只在 95% 次要指標上成立（97.5% CI 含 0），而且 Facility domain 是反向（−0.0695）。
  3. P1 的「每窗口獨立 min-max」是事實錯誤：上游是對整條序列 detrend + Min-Max，Y 軸固定 (0, 1)。
  4. 「GPU 峰值 29.2 GB」應為 29,187.7 MiB。
- **Reviewer gate：** `UCR_MEMORY_GAIN_PROTOCOL_PASS / CLAIM_SCOPE_REVISION_REQUIRED / MM4_NOT_AUTHORIZED`。PR 維持 Draft。

## 現況（2026-11-02；P0→P3 完成，Draft PR #51）
- **P0**（[結果](p0_holdout_audit/P0_RESULT.md)）：`P0_ELIGIBLE_LIST_FROZEN`。合格 UCR 83／WSD 79；UCR 非 eval 候選中有 58 條與已讀序列重疊，Tuning 集 11 條排除。
- **P1**（[結果](p1_masking_design/P1_RESULT.md)，合成）：
  - `K3_ANTI_MASKING` = SUPPORTED（+0.069），**事前的計數模型被否證**。
  - k1 只在沒有重複異常時略好（R=1 為 −0.015）。
  - 長事件自我遮蔽有方向，但未達門檻。
- **P3**（[結果](p3_holdout_run/P3_RESULT.md)；C* = OEWK，依 P2 規則）：
  - **UCR：`MEMORY_GAIN_CONFIRMED`**，OEWK − M0 = +0.290，97.5% CI [+0.218, +0.365]，73/82 改善；勉強勝過 TSB-AD MP（+0.088，95% CI 下界 +0.004）。但重疊排除對 k3 沒有效果，增益來自 median → kNN；k1 比 k3 更好（−0.033）。
  - **WSD：`INCONCLUSIVE`**（+0.020）。重疊排除有效（+0.044），k3 > k1，但 median 類 arm 最好；固定 α 的 F1 為 0.602 vs M0 0.395（次要指標）。
- **可主張的範圍：** ViT4TS 的 median 參考 → kNN patch order statistic，在 UCR sequence-disjoint 序列上確認。不能主張重疊排除或 k=3 是普遍的主要機制；新穎性仍受 Matrix Profile 先行研究限制。

## 現況（2026-11-02；owner 決定以封存紀錄合併進 `main`）—— 歷史紀錄
- **合併的意義：** 依 owner 2026-11-02 的決定，PR #50 以 merge commit 合併進 `main`，作為**可重現的探索性紀錄**。它不是 PASS、不是 confirm、不是新穎性認證，也不授權重跑或任何新的 GPU／API／資料下載／標籤存取。所有封存 commit（`e6649e7`、`4632a75`、`43eec4c`、`33b031e`、`3f64a5f`、`10de962`）原樣保留在歷史中。Reviewer review 5726270156／5726309977 原本寫「維持 Draft、不 merge」；這次合併是 owner 的決定，不改變任何 Reviewer 判定。
- **Reviewer 最終判定：**
  - MM-D：`TECHNICAL_ACCEPT / INFERENCE_RESTRICT / MM3_NO_GO_YET`（D1 `PREREG_PASS_BUT_FRAGILE`）。
  - RX_far：`RXF_ACCEPTED_AS_EXPLORATORY_MECHANISM_STUDY / MM3_CONFIRM_BLOCKED_PENDING_DATA_CONTRACT`。
- **可主張的範圍：** 在這批已讀 NAB 上，ViT4TS patch 最近鄰參考若允許時間重疊窗口，常會誤導；排除重疊鄰居是觀察到的主要機制（RXF F1 +0.0263 [+0.0104, +0.0438]）。拿掉最大受益序列、前 3 大或全部 Art 後下界仍 > 0，但效果依 family 而異（Tweets ≈ 0），NABU（k=3）仍含 0。
- **不可主張：**
  - 「增益的 95% 來自時間排除」這類不變比例（它只是在這三個 arm 上的代數拆解）。
  - cardinality 效果普遍為 0。
  - k=3 優於 k=1。
  - 方法新穎性（已有 Matrix Profile exclusion zone、MuSc、ViT4TS 原論文的 all-pairs）。
- **補述：** [`rxf/RXF_RESULT.md`](rxf/RXF_RESULT.md) S1–S5、[`mmd/MMD_RESULT.md`](mmd/MMD_RESULT.md) E2–E4，以及 [`rxf/posthoc/`](rxf/posthoc/)（只讀已提交的逐序列 CSV；0 encode、0 模型呼叫）。
- **下一步（未授權、未執行）：** (1) 只看 metadata 的 UCR 158／WSD 91 資格稽核，並在讀標籤前封存單一估計量與對照（k=1 加強 numeric baseline）；(2) 獨立的合成 masking 否證測試；(3) 邊界 G0/G1 診斷（低優先）。

## 現況（RX_far 後，2026-11-01；一次性 GPU patch 比對，0 encode，owner 授權）—— 歷史紀錄（「約 95%」的解讀見 RXF_RESULT S1）
- 結果：[rxf/RXF_RESULT.md](rxf/RXF_RESULT.md)；預封存：[rxf/rxf_predictions.md](rxf/rxf_predictions.md)（`3f64a5f`，未修改）。
- 閘門：契約 180 項、分數對 MM-D 145/145 max|d| = 0.0、指標 3,045 列一致。
- **F1 = `TEMPORAL_EXCLUSION_CLEAN_SUPPORTED`：** 合併 NAB 上 VUS(OEWK) − VUS(RXF_k3) = +0.0263 [+0.0104, +0.0438]。
- **F2 = `CARDINALITY_NULL_CLEAN`：** +0.0013 [−0.0012, +0.0046]。
- **F3 = `RX_CONTAMINATION_SUPPORTED`：** +0.0120。MM-D 的 D5 失敗是原 RX 對照的污染所致。
- OEWK 相對 AP_k3_self 的增益約 95% 來自時間排除。NABU 單獨看 k=3 仍含 0（+0.0126）；k=1 則清楚為正（+0.0593）。
- 不是 confirm、不構成新穎性證據。

## 現況（MM-D 後，2026-11-01；一次性 GPU 診斷，owner 授權）—— 歷史紀錄
- 結果：[mmd/MMD_RESULT.md](mmd/MMD_RESULT.md)；預封存：[mmd/mmd_predictions.md](mmd/mmd_predictions.md)（`43eec4c`，未修改）。
- 範圍：A3+NABDEV+NABU 145 條，encode 6,917/6,917，閘門 145/145 PASS（max 1.51e−07）。
- **D1 = `TEMPORAL_EXCLUSION_SUPPORTED`：** 合併 NAB 上 VUS(OEWK) − VUS(RX_k3) = +0.0142 [+0.0013, +0.0291]，主要來自 NABDEV（+0.0441）；**NABU 單獨看無法區分**（+0.0043 [−0.0073, +0.0164]）。
- **D5 不成立：** 隨機減少同樣數量的參考本身就有 +0.0133。事後分析（未預註冊）顯示這大多集中在 RX 會順帶排除重疊窗口的短序列。
- k=1 的時間排除效果大很多（+0.0738）；OEWK 對 AP_k1_ovl 沒有優勢，對 POLY 的 CI 仍含 0。
- 不是 confirm、不構成新穎性證據；下一步（RX_far、UCR/WSD 凍結稽核、合成壓力測試）都等待決定。

## 現況（MM-R 後，2026-10-31；回應 PR #50 review 5723183999）—— 歷史紀錄
- Reviewer 判定：`MM1_MM2_EXPLORATORY_ACCEPTED / MM3_PROTOCOL_REVISION_REQUIRED`。
- CPU-only 核對（[mmr/MMR_RECONCILIATION.md](mmr/MMR_RECONCILIATION.md)）：
  - **相位條件化沒有獨立增益。** PCWK − AP_k3_ovl 在 NABU 為 M2 −0.0067 [−0.0149, −0.0012]；在 NABDEV 的 CI 含 0。
  - **NAB 上的增益來自「排除時間重疊窗口」的 window-kNN。**
  - **「勝過 POLY」在 NABU 不成立**（CI 含 0）。
  - **相位契約有缺陷：** 浮點／整數不一致、比 patch 還短的週期、估計器在長週期平滑訊號上給出假的短週期、參考集合大小的混淆。
- 提案 v2（[mmr/MM_NEXT_PROPOSAL_v2.md](mmr/MM_NEXT_PROPOSAL_v2.md)）：
  - 單一主機制改為 **OEWK**（= AP_k3_ovl）。對照組包含 AP_k1_ovl、AP_k3_self、PH_med、Matrix Profile、POLY、Chronos 與季節模板。
  - confirm 預設 **`CONFIRM_BLOCKED`**：沒有未碰過的資料集。可能的序列層級候選是 TSB-AD-U 非 eval 的 UCR 158 條與 WSD 91 條，需要 owner 與 Reviewer 決定。
- 未完成：size-matched 隨機參考與打亂相位的對照需要重新 encode，標為 NOT_ASSESSED。

---

Owner 決定（2026-10-31）：VLM 固定為 Delete-only 的誤報移除器，主線改為優化 ViT4TS Stage 1 演算法本身。本 study 只改 **memory／patch matching**：encoder、renderer、w240/s60、FIXED 融合與 threshold 全部固定。

| 階段 | 內容 | 預測封存 | 結果 |
|---|---|---|---|
| MM-1 | 350 條合成序列（相位數 × 異常重複率），16 個 arm，共用一份 token cache | [mm1/mm1_predictions.md](mm1/mm1_predictions.md) | [mm1/MM1_RESULT.md](mm1/MM1_RESULT.md) |
| MM-2 | 真實資料 A3/A4/NABDEV/NABU 共 245 條（全部已讀），15 個 arm + 原始數值基線 | [mm2/mm2_predictions.md](mm2/mm2_predictions.md) | [mm2/MM2_RESULT.md](mm2/MM2_RESULT.md) |
| 提案 v1（已被取代） | 後續修改與優化方向 | — | [MM_NEXT_PROPOSAL.md](MM_NEXT_PROPOSAL.md) |
| MM-R | PR #50 審查後的 CPU-only 核對 | — | [mmr/MMR_RECONCILIATION.md](mmr/MMR_RECONCILIATION.md)、[提案 v2](mmr/MM_NEXT_PROPOSAL_v2.md) |
| MM-D | cardinality-matched 隨機排除診斷（A3+NABDEV+NABU 145 條，重新 encode 6,917 次） | [mmd/mmd_predictions.md](mmd/mmd_predictions.md) | [mmd/MMD_RESULT.md](mmd/MMD_RESULT.md) |
| RX_far | 乾淨的隨機排除對照：保留重疊窗口，只排除遠窗口（145 條，0 encode） | [rxf/rxf_predictions.md](rxf/rxf_predictions.md) | [rxf/RXF_RESULT.md](rxf/RXF_RESULT.md) |
| P0 | UCR／WSD 非 eval 序列的資格與來源稽核（不讀標籤，CPU） | [p0_holdout_audit/P0_PROTOCOL.md](p0_holdout_audit/P0_PROTOCOL.md) | [p0_holdout_audit/P0_RESULT.md](p0_holdout_audit/P0_RESULT.md) |
| P1 | 重複異常 masking 與長事件自我遮蔽的合成否證（435 條，42,195 次 encode） | [p1_masking_design/P1_DESIGN.md](p1_masking_design/P1_DESIGN.md) | [p1_masking_design/P1_RESULT.md](p1_masking_design/P1_RESULT.md) |
| P2 → P3 | UCR 82／WSD 79 sequence-disjoint 驗證（82,297 次 encode） | [p3_holdout_run/P2_PROTOCOL.md](p3_holdout_run/P2_PROTOCOL.md) | [p3_holdout_run/P3_RESULT.md](p3_holdout_run/P3_RESULT.md) |

## MM-2 當時的結論（歷史紀錄；「唯一」與「勝過 POLY」已由 MM-R 更正）
- **點異常（A3/A4）：memory 改動沒有任何效果。** 所有 arm 的 |dM2| ≤ 0.004；原始數值基線的 M1 仍高約 0.42–0.44。
- **情境／長事件（NAB）：「排除時間重疊的 window-kNN」是穩定的改善。** NABU 的 dM2 +0.083 [+0.036, +0.134]，Orion F1-max 0.500 → 0.614，FP 103 → 38，也勝過 POLY 與 Chronos。
- **相位條件化：** 只在每窗口週期數少的日週期序列有效（NABDEV +0.214，n=11）；預註冊主判定是 `PH_NO_REAL_INCREMENT`。
- **組合版 PH_k3_ovl（PCWK）在兩組 NAB 都顯著、在 Yahoo 不傷。** 但這是事後選出的，必須在未讀資料上預註冊 confirm。

![MM-2 forest](mm2/results/mm2_forest.png)

## 重現
- 在 ssh:kuo 上執行：`bash run_mm1.sh`（需要 `mm1_bundle.tgz` = mm_common/mm_gen/mm_score/mm1_predictions/run_mm1）。`run_mm2.sh` 使用 MM-1 的 `mm_score.py` 與 `mm_common.py`（sha256 相同、未修改），加上 `mm2_real.py` 與 `mm2_metrics.py`。
- 上游程式（VLM4TS 0be0fc5，Phase R checkout）沒有複製進本 repo；FIXED harmonic 是在執行時由上游原始碼做字串替換產生，與 SYN-1 相同。
- 閘門：MM-1 TS2/TS4 的 M0 對 E-ALIGN FIXED 最大差 8.6e−08；MM-2 全部 245 條序列最大差 1.67e−07。

## 資料使用紀錄
- MM-1：只用合成資料；真實資料只做不讀標籤的週期掃描。
- MM-2：讀了 A3、NABDEV、A4、NABU 的標籤。A4/NABU 是 E-CONFIRM 的 confirm 集，這裡是第二次使用，只作描述。**這 11 個資料集都不再能當 holdout。**
