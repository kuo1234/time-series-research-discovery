# E-HYB Stage A — result: `NO_NONINFERIOR_CANDIDATE` (read data; CPU only; owner-authorised; joint review pending)

Seal `8c07e0b` (`run/SHA256SUMS_A` checked); kuo job `866a53d5`. 0 encodes.
Groups (series with labelled anomalies): A3 100, A4 100, NABDEV 11, NABU 33, ELB_SMD 40, ELB_OTHER 4.

## Group-mean ΔVUS-PR vs unchanged ViT4TS (A0)
| Candidate | A3 | A4 | NABDEV | NABU | ELB_SMD | ELB_OTHER | Mean of groups |
|---|---|---|---|---|---|---|---|
| H_mean | +0.223 | +0.131 | −0.098 | −0.130 | −0.150 | +0.011 | −0.002 |
| H_max | **+0.376** | **+0.349** | −0.072 | −0.106 | −0.076 | −0.002 | +0.078 |
| G_2 | +0.152 | +0.255 | −0.052 | −0.090 | −0.076 | −0.032 | +0.026 |
| G_3 | +0.082 | +0.108 | −0.052 | −0.058 | −0.067 | −0.032 | −0.003 |
| G_5 | 0.000 | 0.000 | −0.031 | −0.056 | −0.059 | −0.032 | −0.030 |
| G_10 | 0.000 | 0.000 | 0.000 | −0.031 | −0.054 | −0.000 | −0.014 |
| NV_max (non-visual) | +0.301 | +0.315 | −0.003 | −0.076 | −0.098 | +0.043 | — |
| DIFF alone | +0.462 | +0.421 | −0.185 | −0.243 | −0.261 | +0.013 | — |
| POLY alone | −0.150 | −0.100 | +0.094 | +0.024 | −0.069 | +0.036 | — |

A0 mean VUS by group: A3 0.440, A4 0.268, NABDEV 0.336, NABU 0.393, ELB_SMD 0.426, ELB_OTHER 0.527.

## Pre-registered selection
- Admissible set (ΔVUS ≥ −0.02 in every group): **empty**, so the label is `NO_NONINFERIOR_CANDIDATE`.
- H* = **G_10** (best worst-group mean) and NV* = NVG_10.
- G_10 vs A0: ELB_SMD −0.054 [−0.080, −0.027]; NABU −0.031 [−0.059, −0.010]. Exact 0 on A3, A4 and NABDEV, where
  the gate never opens.
- Dataset-type router (oracle on dataset identity; Reviewer comparator): DIFF for A3/A4, POLY for
  NABDEV/NABU/ELB_OTHER, A0 for ELB_SMD.

## Findings
1. **The pre-registered spike gate points the wrong way.** κ = max/p99 of DIFF has median 1.71 on A3 and 7.79 on
   SMD. With 1–15 outliers in 1,680 points, A3's top 1 % contains the anomalies themselves, which lifts p99. SMD's
   step changes lift max/p99. The gate is therefore closed where fusion helps (A3/A4) and open where it hurts
   (SMD/NABU). This is a design error in the statistic, fixed in advance and not tuned afterwards.
2. **The trade-off is robust.** Every fusion that captures the large Yahoo point-anomaly gain (+0.35 to +0.38 for
   H_max) costs 0.07–0.15 on NAB and SMD. Across 6 groups and several fusion operators, this repeats the earlier
   G2/S1 structural pattern.
3. **Vision adds value inside max-fusion on Yahoo** (descriptive): H_max − NV_max is +0.075 on A3 and +0.034 on A4.
   On SMD, H_max (−0.076) loses less than NV_max (−0.098). On NABDEV the order reverses.
4. Only the dataset-type router, which uses dataset identity, wins everywhere. Label-free regime identification is
   therefore the open problem. It is the model-selection question studied in MSAD-style prior work.


---

## 稽核附註（2026-11-04，agent 技術稽核；附加於原文之後，原文未改動）

由 `resultsA/ehyb_A_per_series.csv` 獨立重算：6 個 group 的 n（100／100／11／33／40／4）、所有候選的 group-mean ΔVUS、admissible set 為空、H\* = G_10、κ 中位數與 router 選擇都與上文一致。

1. **NABU n = 33 vs 預註冊 34：** 封存腳本略過無標註異常的序列（`ehyb_stageA.py` 第 55 行）。
2. **CI 的估計量：** ELB_SMD 的 CI 以 machine cluster 重採樣 cluster 平均（cluster-equal），點估計為 channel 平均；預註冊寫 series-bootstrap。channel-weighted cluster 重採樣：G_10 −0.0541 [−0.083, −0.028]。結論不變。
3. **H_max − NV_max：** 上文 +0.075／+0.034 是兩個四捨五入後組平均的差；逐序列配對平均為 +0.074／+0.035。
4. **B1 的 label-read 敘述**限於 E-HYB 的動作；720 條在 E-LAYER B0 v3 已有 label-presence 預篩。
5. 本附註不是 Reviewer 判定。合併紀錄見 `../README.md`。
