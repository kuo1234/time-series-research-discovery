# Stage 3 確認預先登記（CONF3）— FROZEN

狀態：**FROZEN**（2026-12-05）。sha256 記於 `FREEZE_S3.json`；凍結前未 encode、未評估 CONF3；CONF3 資料由 S3_DATA 依 label-free 規則生成，未經任何偵測器（`agents/S3_DATA/S3_DATA_REPORT.md`）。
候選選擇依據：已曝光 DEV6／CONF2 上的探索（`agents/S3_MAIN/`），屬 selection；CONF3 是唯一獨立確認。

## 1. 資料（封存）
- CONF3_SEMI：6 個 base（Seagate Soft Sensing 2 通道、UCR Anomaly Archive train 區正常段 4 條）× 29 條件（fixture v2 的 27 條件 + `W|CTXPHASE96`、`W|CTXFLAT64`），T=1440，21 global views；NPZ sha256 `f65a7117…4f08`。
- CONF3_UCR：29 條 UCR 真實異常序列（與 SEMI 互斥），每條 N0（train 正常段）與 UCR（含標註異常的 test 片段）；NPZ sha256 `6780a98d…c97`。UCR 的外層校準只有其他序列的 N0。
- encode：4,872（SEMI 3,654 + UCR 1,218）；Stage 3 累計 9,975 ≤ 12,000。

## 2. 凍結的方法（程式：`harness/s3_method.py` OAEF-1.0、`harness/s3_eval.py`；sha 見 FREEZE）
| 代號 | 定義 | 角色 |
|---|---|---|
| `OAEF` | attribution=stitch、sharp=(num,lvl)、explain=True、fusion=omni、q=.25、pad=8、gate_q=.999 | **主候選** |
| `OAEF_GT` | 同上但 attribution=gt（min-cover） | 次要 |
| `OAEF_GT_DENSE` | attribution=gt、fusion=dense | 次要（consensus） |
| `GT_READOUT` | attribution=gt、sharp=()、explain=False、fusion=ctx（純 ViT4TS 讀出替換，無數值通道） | 次要（plug-in readout） |
| 對照 | BASE_LMP（原始 ViT4TS）、BASE_P、NUM_knn1_m4、ZFUSE_NUM、PRESERVE_VIEWEX_DET_TRIM_NUM（Stage 2 最佳）、SHARP_ONLY_NL（同通道同校準、無 ViT）、ZFUSE3（含 level 通道的每序列 robust-z 等權平均） | — |

## 3. 門檻與統計
- outer leave-one-base-out：held base 的所有 fit 與 1% 門檻只用其他 base 的 N0/N1（UCR 只用其他序列的 N0）。
- 統計單位 base（UCR 為序列）；base 內條件等權；paired bootstrap 10,000 次（seed 202712050000）；報 95% CI 與正／負 base 數。
- Matched-FP（label-aware）只作診斷，分開報告。

## 4. 預先判準（CONF3_SEMI，WS 群組，除非註明）
**H1（主：保留＋增量，OAEF vs BASE_LMP）**——全部成立才判「支持」：
1. weak local AP：Δ>0 且 CI 下界 >0；
2. VUS-PR：Δ>0 且 CI 下界 >0；
3. point FAR：Δ<0 且 CI 上界 <0；
4. strong coverage：Δ ≥ −0.03 且 CI 下界 ≥ −0.08（WS 與 S-only 各自）；
5. SHIFT128 inner64：Δ ≥ −0.05 且 CI 下界 ≥ −0.12（WS 與 S-only 各自）；
6. false episodes/1k：Δ ≤ +0.80（點估計）；
7. N0/N1/BEN_LVL/BEN_AMP point FAR：OAEF 平均 ≤ BASE_LMP 平均 + 0.01。

**H2（次：vs Stage 2，OAEF vs PRESERVE_VIEWEX）**：strong coverage 與 inner64 Δ>0 且 CI 下界 >0；weak local AP Δ ≥ −0.05；episodes Δ<0。

**H3（次：ViT4TS 的貢獻，OAEF vs SHARP_ONLY_NL）**：WS episodes Δ<0 且 CI 上界 <0；VUS Δ ≥ −0.03；contextual scope（CTXPHASE96＋CTXFLAT64 合併）weak local AP Δ>0（描述性 CI）。

**H4（次：純讀出，GT_READOUT vs BASE_LMP）**：point FAR Δ<0（CI 上界 <0）；weak local AP Δ>0；strong coverage Δ ≥ −0.08；episodes Δ ≤ +0.2。

**H5（真實異常，CONF3_UCR）**：主要端點 VUS-PR（vus_pr_any），OAEF vs BASE_LMP Δ>0 且 CI 下界 >0；次要：event recall、local AP；OAEF vs SHARP_ONLY_NL 描述性。

失敗處理：任一假說未達判準即照實報「未支持」，不得以其他結果補救；不在 CONF3 上調參。

## 5. 描述性（不作判定）
- 全部方法的 WS/S/W/scope（BUMP16、VAR64、FREQ96、CTXPHASE96、CTXFLAT64）、N0/N1/BEN 指標；依來源（Seagate vs UCR-train base）分層。
- Matched-FP（WS＋S，point FAR .005／.01／.02），label-aware 診斷。
- 判定程式：`harness/run_conf3_eval.py`（`semi_criteria`、`ucr_criteria`）；已在已曝光 CONF2 上 smoke test（`results/smoke_conf2/`，非證據）。
- 措辭（依 S3_LIT Round 2）：「事件條件化 view 排除」而非因果 explaining-away；「covering-view min-baseline 聚合」而非 group-testing 保證；「分支各自校準後取最大值」而非 calibrated omnibus test。
