# S2B Follow-up 2｜元件拆解與 24-base stitched-only 重現

**結論：**預註冊 primary `STITCHED_PRESERVE_DET_TRIM_NUM` 在 24 個未曝光 DEV bases 上符合全部 **22/22** 項二元重現條件，判定 **Reproduced**。此為零 encode 的 score-level synthetic DEV 結果，不是影像修補或部署證據。  
**執行契約：**0 encode、0 ViT forward、0 training；未存取 CONFIRM。Stage A archive/meta 唯讀；遠端只在 `~/core2612/S2_S2B_routing/` 產生 raw/NUM 中間資料與結果。  
**預註冊 SHA-256：**`aa22d3ae4a1e3333562ee7444b1dfe242af66a72dd845ce0ea654f9f37176eec`；**Part B runner SHA-256：**`5932d3c0a4e149e9b452cee838deabd17308ebffc1e563ecbf990db9bc060c25`。遠端完整輸入、環境、程式及輸出雜湊見 `part_b/manifest.json`。

## 1. 契約、資料與完整性

- Part A 已用六個先前曝光的 DEV bases 完成 2×2×2 元件拆解，並凍結最多三個 stitched-only 候選；候選 1 是唯一 primary，候選 2/3 不得事後代替。
- Part B 使用 `AR2/SEAS/RWS × seeds 003–010` 共 24 bases；另以 `seeds 001–002` 的六個既有 DEV bases 作獨立 reference。每 base 完整使用 53 個 Stage A conditions：24 個 DEV144 同型 primary conditions，以及 scope-check 的 BUMP16、VAR64、BUMP64_a3 conditions。
- 24-base 每個 held fold 的 DET_TRIM gate 和最終 method-specific 1% tau 僅由其他 23 bases 的 N0/N1 校準；同一凍結 gate 亦用於校準側輸出。六-base reference 使用相同契約、other-five 校準。統計單位為 base；每 base 先平均該 strata 的條件，再以 10,000 次 paired base bootstrap、seed `202612021003` 計 95% percentile CI。
- 遠端環境為 NumPy `1.26.4`、pandas `3.0.3`、SciPy `1.17.1`。30 bases × 53 conditions 共 1,590 cases；24-base replication 為 1,272 cases，六-base reference 為 318 cases。
- `run_summary.json` 所列 Stage A score archive hashes 與 Stage A source hashes 均驗證通過；重生 labels 與 Stage A metadata 完全相同。可用的既有 raw reference 有 **144/144 exact SHA-256 matches**。Stage A metadata/run summary 未提供其餘 24 bases 的獨立 raw hash；該 24-base raw hash 依已驗證 source、固定 DEV fixture 及 NumPy 1.26.4 重生並完整列出，不能宣稱有外部 byte-level hash 對照。
- Part A 在本機 NumPy 2.5.3、Part B 按契約在遠端 NumPy 1.26.4。六-base reference 的 700 個可比 aggregate metric means 最大絕對差為 `5.45e-7`；但 primary 逐條件 score hash 跨執行環境為 **0/144 exact**。因此 score hashes 是各次執行的 fingerprint，不宣稱跨環境 byte parity；raw hashes 144/144 exact，metric parity 及 Part B prereg 判定分別列於 `part_b/part_a_parity.json`、`part_b/part_a_metric_parity.csv`。這不是預註冊成功條件。

## 2. Primary replication：24-base DEV144 同型條件

Primary 只比較 `STITCHED_PRESERVE_DET_TRIM_NUM` 與 `ZFUSE_NUM`。下表為 WS 絕對值（base mean [95% CI]）及 paired 差（候選 − ZFUSE_NUM [95% CI]）；FAR、episodes 越低越好。

| WS endpoint | Primary | ZFUSE_NUM | Paired Δ [95% CI] | 正／負 bases |
|---|---:|---:|---:|---:|
| Weak local AP | .875 [.841,.906] | .868 [.833,.901] | +.00686 [−.00005,+.01580] | 8 / 5 |
| Strong coverage | .899 [.852,.940] | .797 [.758,.834] | +.1022 [+.0746,+.1321] | 24 / 0 |
| SHIFT128 inner64 coverage | .729 [.621,.828] | .491 [.402,.578] | +.2390 [+.1631,+.3234] | 21 / 0 |
| Point FAR | .0177 [.0136,.0223] | .0156 [.0118,.0199] | +.0022 [+.0013,+.0031] | 18 / 0 |
| False episodes / 1k | .815 [.550,1.095] | .820 [.555,1.100] | −.0048 [−.0121,.0000] | 0 / 2 |
| VUS-PR | .819 [.799,.838] | .797 [.776,.818] | +.0216 [+.0138,+.0305] | 24 / 0 |

S-only safety endpoints also improve: strong coverage Δ `+.1049` `[+.0790,+.1316]` (24/0 bases), inner64 Δ `+.2619` `[+.1877,+.3435]` (23/0).

### 預註冊二元判準逐項判定

| 判準 | 結果 | 觀察值 |
|---|---|---|
| WS inner64：Δ ≥ .10 且 CI lower > 0 | Pass | `+.2390` `[+.1631,+.3234]` |
| WS strong coverage：Δ ≥ .03 且 CI lower > 0 | Pass | `+.1022` `[+.0746,+.1321]` |
| WS weak AP、VUS CI lower ≥ −.02 | Pass | AP `−.0000`; VUS `+.0138` |
| WS FAR、episodes CI upper ≤ +.01、+.25 | Pass | FAR `+.0031`; episodes `.0000` |
| S-only coverage、inner64 CI lower ≥ −.05 | Pass | `+.0790`, `+.1877` |
| N0/N1 FAR、episodes paired CI 在各自容許區間；candidate FAR ≤ .02 | Pass | paired CI 全為 `[0,0]`; FAR `.0119` / `.0089` |
| BEN_LVL、BEN_AMP FAR/episodes paired CI upper 與 absolute guardrails | Pass | BEN_LVL FAR `.0172`, episodes `1.823`; BEN_AMP `.0114`, `1.071` |

共 **22 項全部通過**，因此依凍結規則判為 **Reproduced**。完整判準值見 `part_b/replication_decision.csv`；不以候選 2/3、子群或 scope strata 補救或改寫此判定。

## 3. 次要候選與 scope checks

候選 2/3 確實提高 WS coverage，但 operational guardrails 不佳；依 prereg 僅列次要結果：

| Candidate − ZFUSE_NUM，WS | Weak AP Δ | Strong coverage Δ | Inner64 Δ | FAR Δ | Episodes Δ / 1k | VUS Δ |
|---|---:|---:|---:|---:|---:|---:|
| `SCALE_SAFE_ONLY` | +.0042 [−.0053,+.0150] | +.1633 [+.1355,+.1912] | +.3990 [+.3263,+.4728] | **+.0423 [+.0322,+.0537]** | **+.3762 [+.2532,+.4967]** | +.0122 [+.0016,+.0225] |
| `SCALE_SAFE_PRESERVE_DET_TRIM_NUM` | +.0058 [−.0043,+.0173] | +.1668 [+.1389,+.1947] | +.4036 [+.3304,+.4779] | **+.0425 [+.0323,+.0537]** | **+.3737 [+.2531,+.4919]** | +.0145 [+.0032,+.0256] |

兩者 WS FAR 增幅均遠高於 primary guardrail `+.01`，episodes upper CI 亦高於 `+.25`；不能取代 primary。

Scope strata 不併入 DEV144 主分析；不同新增事件類型可在 WS 條件重疊。24-base 的新增條件數為 BUMP16：W 24、WS 216；VAR64：W 24、WS 216；BUMP64_a3：S 72、WS 288。以下列 primary WS scope paired Δ，完整條件、S/W 組及 CI 均見 CSV：

| Scope stratum | Conditions | Weak AP Δ | Strong coverage Δ | Inner64 Δ | FAR Δ | Episodes Δ / 1k | VUS Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Added weak BUMP16 × WS | 216 | −.0004 [−.0012,+.0002] | +.0664 [+.0486,+.0860] | +.2309 [+.1558,+.3140] | +.0010 [+.0004,+.0016] | −.0032 [−.0096,.0000] | +.0154 [+.0111,+.0199] |
| Added weak VAR64 × WS | 216 | +.0000 [.0000,.0000] | +.0754 [+.0564,+.0957] | +.2576 [+.1753,+.3464] | +.0003 [+.0001,+.0006] | −.0032 [−.0096,.0000] | +.0104 [+.0080,+.0127] |
| Added strong BUMP64_a3 × WS | 288 | +.0016 [−.0009,+.0049] | +.0004 [+.0001,+.0010] | n/a¹ | +.0010 [+.0004,+.0017] | −.0024 [−.0072,.0000] | +.0008 [−.0001,+.0018] |

¹ BUMP64_a3 is not SHIFT128; SHIFT128 inner64 is not defined for this stratum.

## 4. 六個既有 DEV bases：reference only

這六個 bases 不是 replication sample，也不是 confirmation evidence。Primary 在此 reference set 重現 Part A 的方向與量級：

| WS endpoint | Primary mean | ZFUSE_NUM mean | Paired Δ [95% CI] |
|---|---:|---:|---:|
| Weak local AP | .8908 | .8878 | +.0030 [−.0028,+.0087] |
| Strong coverage | .9071 | .8300 | +.0771 [+.0365,+.1173] |
| SHIFT128 inner64 | .7405 | .5595 | +.1810 [+.0729,+.3016] |
| Point FAR | .0252 | .0231 | +.0021 [+.0005,+.0041] |
| False episodes / 1k | 1.080 | 1.100 | −.0193 [−.0579,.0000] |
| VUS-PR | .7924 | .7810 | +.0114 [−.0017,+.0232] |

S-only coverage Δ 為 `+.0744` `[+.0273,+.1252]`，inner64 Δ `+.2101` `[+.0755,+.3524]`。六-base reference 的完整 method/group/metric 結果以及獨立 LOBO taus 同樣保留於 Part B CSV。

## 5. 產物與可重現性

`part_b/` 保存 Part B 遠端 manifest/stdout 及非-array 派生表。主要完整輸出：

- `S2B_FOLLOWUP2.sha256`：本報告 SHA-256 sidecar。
- `condition_metrics.csv`：全部 30×53 conditions、九個方法、逐條件 metrics 與 tau（231,120 rows）。
- `metric_summary.csv`、`paired_deltas.csv`：完整 group/stratum 絕對均值、base bootstrap CI、配對差及正／負 base 數（4,698／9,396 rows）。
- `thresholds.csv`：270 個 fold×method rows，含 gate cutoffs 與最終 tau；`score_hashes.csv` 14,310 rows。
- `mask_diagnostics.csv`、`raw_hashes.csv`、`num_hashes.csv`：1,590 cases 的 mask diagnostics、raw hashes、NUM hashes。
- `per_base_metrics.csv`、`per_base_paired_deltas.csv`：逐 base/group/method/metric 的值與配對差；`replication_decision.csv` 保存 22 項判準。
- `part_a_metric_parity.csv`、`part_a_parity.json`、`local_analysis_manifest.json`：Part A parity、驗證資訊及本地 derived-output hashes。

遠端 `raw_num_cache.npz` 僅留在 `~/core2612/S2_S2B_routing/`，未複製進工作樹。Manifest 列示的九項 Part B derived outputs 均通過 SHA-256 核對；manifest 本身另記於 `part_b/local_analysis_manifest.json`。無 commit。

## Erratum 2 — 重跑稽核、曝光範圍與次要候選判準（追加，不改原文）

本節補充 Sol R2 審查所要求的稽核與判準；原報告、既有輸出及 primary `22/22` 結論均保留。

1. **重跑歷史與限制。** 第一次 runner 的 SHA 曾記為 `6951a454…d66a3`，但 runner 原檔、diff 與完整第一輪輸出已被最終版本／輸出覆寫，目前無法還原或逐項稽核。第一次只檢查過完整性與列數；當時沒有計算 primary 22 項決策，因此不存在可報告的第一輪判決或前後判決差異。現有可重現證據只支持本報告列出的最終 runner（SHA `5932d3c0a4e149e9b452cee838deabd17308ebffc1e563ecbf990db9bc060c25`）及其輸出；無法由留存檔案排除第一次程式中間版本曾否影響其他讀取／計算。此限制不改寫為「兩次結果一致」。

2. **曝光與選擇用語。** Part B 的 24 bases 未用於本輪 routing 規則開發，且與 Part A 六-base 選臂樣本不重疊；但同一 30-base DEV 的 aggregate 結果先前已在 #97 曝光。因此「24 個未曝光／獨立確認」不成立，正確稱為**合成 DEV 預先指定重現**。Part A 是已曝光六-base 上的 8 格拆解及候選選擇，可能使候選／終點發現偏樂觀；24-base 的 22 個 primary 項目是單一主臂的聯合 guardrail，不是 22 個獨立發現。原結論限於按現行凍結規格的 synthetic DEV replication，不是新生成資料確認。

3. **候選 2／3 完整套用相同 22 項。** 依預註冊對兩個次要候選逐一套用與 primary 相同的 WS、S、N0/N1、BEN_LVL/BEN_AMP endpoints 與 guardrails。兩者均為 **18/22**；各自失敗的四項完全相同：WS point FAR（上界須 `≤+.01`）、WS episodes/1k（`≤+.25`）、BEN_LVL FAR（`≤+.01`）、BEN_LVL episodes/1k（`≤+.50`）。細項如下：

   | 候選 | WS FAR Δ [95% CI] | WS episodes Δ/1k [95% CI] | BEN_LVL FAR Δ [95% CI] | BEN_LVL episodes Δ/1k [95% CI] | 決策 |
   |---|---:|---:|---:|---:|---|
   | `SCALE_SAFE_ONLY` | `+.04234 [+.03219,+.05371]` | `+.37616 [+.25318,+.49672]` | `+.00981 [+.00385,+.01736]` | `+.28935 [+.08681,+.54977]` | 18/22；未通過 guardrails |
   | `SCALE_SAFE_PRESERVE_DET_TRIM_NUM` | `+.04245 [+.03234,+.05375]` | `+.37375 [+.25312,+.49190]` | `+.00981 [+.00385,+.01736]` | `+.28935 [+.08681,+.54977]` | 18/22；未通過 guardrails |

   每臂完整 22 列（含其餘通過項、絕對 FAR／episodes、CI 及正／負 base 數）另存 `part_b/secondary_decisions_erratum2.csv`；產生器為 `erratum2_secondary_decisions.py`。這份補充表是新增輸出，不覆寫既有 primary decision 或 manifest 輸出。
