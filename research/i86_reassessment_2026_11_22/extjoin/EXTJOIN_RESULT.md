# EXT-JOIN-0：ViT4TS（FIXED）在 TSB-AD-U 同序列上對公開強基線的位置（零運算）

- 性質：**只 join 已發表／已提交的逐序列 VUS-PR**；不讀任何標籤、不算任何新指標、不跑任何模型。程式 `extjoin.py`；輸入快照在 `inputs/`；輸出 `extjoin_per_series.csv`、`extjoin_summary.json`。
- 來源：repo `main` 上 E-EXPAND（PR #37）`e_expand/results/ex_per_series.csv` 的 X 組 188 條、E-ENC `e_enc/results/ee_per_series.csv` 的 Z 組 84 條（兩者都是 TSB-AD-U eval 序列，已曝光）；TheDatumOrg/TSB-AD @`303dffb` 的 `uni_mergedTable_VUS-PR.csv` 與排行榜 `Uni_MMPAD`、`Uni_Syntropic`、`Uni_Time_RCD`、`Uni_TSPulse`、`CHARM_uni_mergedTable_VUS-PR`。
- **評估器口徑**：兩邊都有的 SubPCA、POLY、MatrixProfile 在 188 條（X）與 84 條（Z）上逐序列一致（相關 1.000；X：POLY／MP 最大差 0.0007／0.0006，SubPCA 中位差 0、平均差 0.0005、最大差 0.026（175/188 條差 < 1e-3）；Z：最大差 0.0006–0.003）。Chronos／TimesFM 是 repo 自行實作，與 TSB-AD 不一致，不納入。
- **FIXED 是 ViT4TS 的 M0（median）記憶，不是 OEWK**；X／Z 上沒有 OEWK 向量。

## 結果（ViT4TS FIXED − 對手；族群分層 bootstrap 95% CI，B=10,000，seed 9871；含單序列族群，CI 偏樂觀）

| 對手（資訊資格） | X：188 條、12 族 | Z：84 條、7 族 |
|---|---|---|
| MMPAD（無監督自連接 kNN＋排除區，k 在 tuning 集選） | **+0.079** [+0.051, +0.107]，118/188 | **+0.069** [+0.005, +0.134]，53/84 |
| Sub-PCA（無監督） | **+0.071** [+0.046, +0.097] | −0.014 [−0.049, +0.018] |
| Time-RCD（零樣本 TSFM） | +0.010 [−0.018, +0.037] | **+0.063** [+0.017, +0.116] |
| TSPulse（零樣本 TSFM） | **+0.063** [+0.040, +0.082] | **+0.082** [+0.047, +0.119] |
| CHARM_ZS（零樣本，**專有嵌入 API、不可重現**） | **−0.065** [−0.084, −0.045] | **−0.058** [−0.099, −0.019] |
| Syntropic（使用**乾淨 train prefix**） | **−0.132** [−0.158, −0.106] | **−0.054** [−0.093, −0.016] |
| CHARM_kNN（使用乾淨 train prefix，專有嵌入） | **−0.153** [−0.174, −0.130] | **−0.081** [−0.123, −0.042] |

序列合併平均 VUS-PR：X：FIXED 0.459、MMPAD 0.333、Sub-PCA 0.334、Time-RCD 0.436、TSPulse 0.350、CHARM_ZS 0.509、Syntropic 0.590、CHARM_kNN 0.609；Z：FIXED 0.664、MMPAD 0.606、Sub-PCA 0.692、Time-RCD 0.634、TSPulse 0.586、CHARM_ZS 0.748、Syntropic 0.724、CHARM_kNN 0.763。

## 解讀

1. 在**可重現的零樣本／無監督**方法中，未修復記憶的 ViT4TS 在 X 上最強（只與 Time-RCD 不分高下），在 Z 上與 Sub-PCA 不分高下、勝過 MMPAD、Time-RCD、TSPulse。反方要求的「草稿第 5 點的證據是否只對弱基線成立」：**對 MMPAD 與零樣本 TSFM 也成立**，但對專有嵌入（CHARM_ZS）與使用乾淨前綴的半監督方法不成立。
2. 族群異質很大：X 上 FIXED 在 SMD（33）、WSD（20）、IOPS（15）大勝，在 UCR（70）、SED、MGAB 大輸（UCR：FIXED 0.225 vs MMPAD 0.473、CHARM_ZS 0.501）。UCR 正是 OEWK 對 M0 改進最大的族群（非 eval UCR 封存 +0.2901），但 X 的 UCR eval 序列上沒有 OEWK 向量。
3. 限制：X／Z 已曝光；E-EXPAND 的 `Q1_NONE`（沒有任何分層讓 FIXED 勝過全部 10 個基線）與 Z 上 Sub-PCA 合併平均高於 FIXED 都仍成立；TSB-AD 排行榜條目是作者提交的結果，其調參過程未檢查；資訊資格不同（自連接轉導 vs 乾淨前綴）不可混為一談。
