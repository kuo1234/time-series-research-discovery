# #98 R2｜P3 結果：讀出分解、readout-aligned CLIP-only adapter 與 H3 確認

依據：[`P3_PROTOCOL.md`](P3_PROTOCOL.md)（commit `a88bb51`，在 R4 訓練、α 選擇與 H3 encode 之前）；R4 checkpoint 與只用 VAL 的 α 選擇在 `9d7f543` 凍結，之後才建立 H3 並打分。數字來源：`results/paired.csv`、`levels.csv`、`seed_spread.csv`、`decision.json`、`matched_fp_paired.csv`（`code/p3_analyze.py`）；讀出分解見 `diagA/`。PR #99 維持 Draft，不 merge。

## 0. 結論

1. **讀出不匹配確實是 P2 殘留負遷移的主要可修正部分。** 分解顯示 P-scale 訓練的 A4 傷害的是 L／M 池化尺度（§1）。改成用推論時的 LMP 讀出訓練（R4）後，在全新 H3D-WS 上，C1（R4@α0.75）相對 C2（A4@α0.75）的 weak local AP **+0.084 [+0.052, +0.119]**，三個 seed 分別 +0.080／+0.079／+0.093。規則 5「讀出對齊有效」**成立**。
2. **WS 弱定位幾乎回到原 ViT4TS 水準，但預登記的安全規則仍差一點未過。** C1 − BASE_LMP 在 H3D-WS：VUS **−0.002 [−0.008, +0.003]**，weak local AP **−0.022 [−0.066, +0.019]**。下界 −0.066 低於門檻 −0.05，所以**規則 1 不成立**。這是 R2 至今最接近原 LMP 的結果（P2 在 H1 為 −0.095）。
3. **頻率型事件有超過所有簡單控制的增量，包括外推。** H3F-FREQ 上 C1 − BASE_LMP 的 VUS **+0.157 [+0.087, +0.226]**；細微載波比的 FREQX **+0.155 [+0.087, +0.214]**。兩者都勝過 `RK(LMP+NUM)`、`RK(LMP+GO_STFT)` 與自建頻率控制 `RK(LMP+SPEC_CENT)`（FREQ +0.133、FREQX +0.122，CI 皆排除 0），三個 seed 皆正。**規則 3、4 成立。** PHASE +0.090 [+0.028, +0.151]，但與 SPEC_CENT 融合持平（−0.004）；BURST −0.045（CI 含 0），STFT 融合仍最好。
4. **代價守衛通過，含 benign。** H3D 正常序列 point FAR 1.12% vs 1.03%；BEN 6.1% vs 5.1%；false episodes 都低於 BASE_LMP；strong coverage 1.000（相同）。但 WS 事件序列的事件外 FAR 7.1% vs 4.1%。在 #101 契約的同 FP 預算 oracle 下，WS weak recall 0.509 vs 0.528（−0.019 [−0.056, 0.000]）。
5. **定位**：這是 **synthetic-supervised、frozen CLIP、0.26M 參數的 CLIP-only adapter**，在頻率／相位型事件上有新 seed 的增量，WS 上接近但未達預登記的不劣標準。它不是 zero-shot，不是時頻 guide，也不主張新穎性：CAP（訓練目標＝kNN 讀出）、MuSc／WinCLIP（多尺度讀出）、殘差縮放、合成異常監督都有先例。WS 與 BURST 仍是數值融合最強（`RK(LMP+NUM)` H3D-WS VUS 0.769）。

## 1. 讀出分解（0 訓練；`diagA/`；H1／H2 為開發集）

- **底座讀出**：BASE 在 H1-WS 的 weak local AP，P3 − LMP **+0.151**，L − LMP **−0.267**；頻率族則 P3 較差（H2-FREQ −0.033、PHASE −0.076）。原 LMP 的 WS 弱點來自 L／M，L／M 卻對頻率有幫助。
- **adapter × 讀出**：A4 − BASE 的 H1-WS weak local AP，@P3 −0.030、@LMP −0.095、@M −0.176、@L −0.119；交互 (A4−BASE)@P3 − (A4−BASE)@LMP **+0.066 [+0.034, +0.097]**。H2-FREQ 的 A4 增益只經 P3／LMP，@L +0.004、@M +0.049。
- **殘差縮放**：A4 α=0.25 在 H1-WS 幾乎無損（VUS −0.004），FREQ +0.052；α 越大，頻率越好、WS 越差。
- 可微 LMP（`code/lmp_torch.py`）與封存 scorer 對等：測試 CPU <1e-6、GPU <1e-4、梯度有限；在 372 條序列上與 P2 封存分數差 ≤ 2.6e-7；H3 建置與打分的 BASE_LMP 逐值相同。

## 2. 訓練與選擇（只用 train／VAL）

| 候選 | 設定 | VAL_BAL（LMP，3 seed 平均） | 選到的 α |
|---|---|---|---|
| BASE | 凍結 token | 0.6727 | — |
| A4（P2 凍結） | P-scale 訓練 | α 0.25／0.5／0.75／1.0：0.691／0.707／0.714／0.709 | **0.75** |
| R4（P3 新訓練） | LMP 訓練，其餘同 A4 | 0.698／0.719／0.735／0.733 | **0.75** |

R4 三個 run 分別跑 600／600／400 steps，best step 550／600／250，GPU busy 合計 1,047 s，每個 run 255,233 參數。

## 3. H3 結果（新 seed；H3D 12 base、H3F 12 base；LMP 讀出）

### 3.1 水準

| 臂 | H3D-WS VUS | H3D-WS weak local | H3D-W VUS | FREQ VUS | FREQX VUS | PHASE VUS | BURST VUS |
|---|---|---|---|---|---|---|---|
| BASE_LMP（原 ViT4TS） | 0.532 | 0.581 | **0.835** | 0.426 | 0.392 | 0.271 | 0.414 |
| RK(LMP+NUM) | **0.769** | **0.888** | 0.790 | 0.377 | 0.326 | 0.224 | 0.367 |
| RK(LMP+GO_STFT) | 0.510 | 0.914 | 0.871 | 0.384 | 0.382 | 0.280 | **0.493** |
| RK(LMP+SPEC_CENT) | 0.389 | 0.519 | 0.390 | 0.449 | 0.424 | 0.366 | 0.159 |
| SPEC_CENT | 0.232 | 0.355 | 0.207 | 0.355 | 0.352 | **0.400** | 0.071 |
| A4@1（P2） | 0.505 | 0.445 | 0.739 | 0.582 | 0.504 | 0.312 | 0.406 |
| C2＝A4@0.75 | 0.512 | 0.475 | 0.774 | 0.551 | 0.473 | 0.312 | 0.438 |
| R4@1 | 0.525 | 0.545 | 0.777 | **0.609** | **0.569** | 0.375 | 0.331 |
| **C1＝R4@0.75** | 0.530 | 0.559 | 0.806 | 0.582 | 0.546 | 0.362 | 0.369 |

### 3.2 預先登記的對比（配對 bootstrap 10,000 次）

| 對比 | H3D-WS VUS | H3D-WS weak local | FREQ VUS | FREQX VUS | PHASE VUS | BURST VUS |
|---|---|---|---|---|---|---|
| Q1 C1 − BASE_LMP | −0.002 [−0.008, +0.003] | −0.022 [−0.066, +0.019] | **+0.157 [+0.087, +0.226]** | **+0.155 [+0.087, +0.214]** | +0.090 [+0.028, +0.151] | −0.045 [−0.144, +0.028] |
| Q2 C1 − C2（讀出對齊） | +0.018 [+0.010, +0.026] | **+0.084 [+0.052, +0.119]** | +0.031 [−0.008, +0.066] | +0.073 [+0.033, +0.113] | +0.049 [+0.023, +0.084] | −0.069 [−0.162, −0.001] |
| Q3 R4@1 − A4@1 | +0.021 [+0.011, +0.031] | +0.100 [+0.065, +0.138] | +0.027 [−0.019, +0.073] | +0.065 [+0.008, +0.120] | +0.063 [+0.033, +0.098] | −0.075 [−0.165, −0.014] |
| Q4a C1 − RK(LMP+NUM) | −0.239 | −0.329 | +0.206 [+0.138, +0.271] | +0.220 [+0.157, +0.280] | +0.138 | +0.002 |
| Q4b C1 − RK(LMP+GO_STFT) | +0.020 | −0.355 | +0.199 [+0.141, +0.251] | +0.164 [+0.121, +0.206] | +0.082 | −0.125 |
| Q4c C1 − RK(LMP+SPEC_CENT) | +0.141 | +0.041 | +0.133 [+0.071, +0.191] | +0.122 [+0.075, +0.169] | −0.004 [−0.066, +0.059] | +0.209 |

**機械判定**（`results/decision.json`）：

| 規則 | 結果 |
|---|---|
| 1 WS 安全（weak local 下界 > −0.05 且 VUS 下界 > −0.02） | **不成立**（weak local 下界 −0.066；VUS 下界 −0.008 通過） |
| 2 正常／benign 代價、strong coverage | **成立** |
| 3 FREQ 增量且勝過三個簡單控制 | **成立** |
| 4 FREQX 外推增量且勝過三個簡單控制 | **成立** |
| 5 讀出對齊有效 | **成立**（WS weak local +0.084，FREQ +0.031 未變差） |

依規則 6：1 不成立，所以 C1 **不是**原 ViT4TS 的「安全替代」；3、4 成立，頻率型事件有 synthetic-supervised 增量；5 成立，讀出對齊是有效槓桿。

### 3.3 seed、代價與 oracle

- 每個 seed：H3D-WS 的 Q1 weak local −0.005／−0.017／−0.043；FREQ 的 Q1 VUS +0.151／+0.184／+0.135；FREQX +0.135／+0.189／+0.141；Q2 WS weak local +0.080／+0.079／+0.093。
- 名目 LOBO 1% 門檻（C1 vs BASE_LMP）：

  | 序列 | point FAR | false episodes/1k |
  |---|---|---|
  | H3D N0/N1 | 1.12% vs 1.03% | 0.22 vs 0.26 |
  | H3D BEN_LVL/BEN_AMP | 6.06% vs 5.11% | 0.76 vs 0.84 |
  | H3F N0/N1 | 1.05% vs 1.03% | 0.48 vs 0.72 |
  | H3D-WS 事件外 | 7.1% vs 4.1% | — |
  | H3D-W 事件外 | 3.2% vs 2.5% | — |

- **同 FP 預算 oracle（#101 契約，僅診斷）**：weak recall C1 vs BASE_LMP

  | 集合 | C1 | BASE_LMP | 差 |
  |---|---|---|---|
  | H3D-WS | 0.509 | 0.528 | −0.019 [−0.056, 0.000] |
  | H3D-W | 0.903 | 0.917 | −0.014 |
  | FREQ | 0.833 | 0.667 | +0.167 [−0.056, +0.417] |
  | FREQX | 0.861 | 0.583 | +0.278 [−0.028, +0.583] |
  | PHASE | 0.389 | 0.167 | +0.222 |
  | BURST | 0.333 | 0.417 | −0.083 |

  同預算下 `RK(LMP+SPEC_CENT)` 的 FREQ／FREQX recall 也是 0.833，與 C1 相同；`RK(LMP+NUM)`、`RK(LMP+GO_STFT)` 在 WS 與 BURST 明顯更高。所以 C1 的頻率優勢主要在排序品質（VUS、local AP），單一門檻下的召回不一定勝過自建頻率融合。

## 4. 事後觀察（未登記）

- C1 的 P3 讀出在 H3D-WS 的 weak local AP 為 0.776（BASE_P3 0.801；BASE_LMP 0.581），FREQ 0.534（BASE_P3 0.342）。但 P-only 會失去 LMP 在頻率上的優勢，不能取代 LMP anchor；只能作為下一步「多讀出」的線索。
- anchor 融合 `RK(LMP+C1)` 在 WS 持平、FREQ +0.088，但 strong coverage 0.709（BASE 1.000），仍不安全。

## 5. 限制

- H3D、H3F 各 12 base；沒有做多重比較校正。H3D 與 E1／H1 生成器相同（新 seed），H3F 與 E2／H2 相同（新 namespace）。FREQX 只是同生成器下較細微的比值，不是真實頻率異常。FREQ 增量依賴 FQT 合成監督，不是 zero-shot。
- R4 與 A4 的差別包含「排序、尾端與 VAL 都用 LMP」以及「幾何保持從 P-token kth 距離改成三尺度 patch map」；兩者屬同一讀出對齊因子，沒有再拆。α 是兩者共用、只在 VAL 選的推論期縮放。
- SPEC_CENT 是自建控制（規格在協議前固定），不是標準 TSAD baseline；沒有跑 VETime／Time-RCD 權重作外部對照。
- 規則 1 以小幅差距未過，不在事後放寬。

## 6. 預算與重放

| 項目 | 上限 | 實測 |
|---|---|---|
| 新 encode | 4,000 | **3,780**（GPU encode 19.3 s） |
| R4 訓練 | — | 3 run，GPU busy 1,047 s；smoke 7 s |
| **GPU device-hours（保守：診斷 A wall 2,716 s、smoke、訓練、α 選擇、H3 建置 111 s、H3 打分 657 s 全部算 GPU）** | 4 | **1.27 h** |
| 可訓練參數 | 1M | 255,233 |

重放（kuo）：`p3_readout_diag.py ../diagA` → `p3_metrics.py ../diagA …` → `bash run_p3.sh` → `p3_select.py ../selection.json` → `p3_heldout.py ../h3` → `p3_score.py ../selection.json ../h3 ../h3score` → `p3_metrics.py ../h3score ../h3score/eval_rows_h3.csv.gz --fuse C1`；本地：`p3_diag_analyze.py`、`p3_analyze.py`。雜湊：`hashes_p3_checkpoints.sha256`、`results/scores_hashes_h3.sha256`（含 labels.json）、`diagA/scores_hashes_diagA.sha256`；H3 規格 `h3/plan.json`；ledger `ledger_p3.json`。P2 勘誤：[`erratum_p2/P2_ERRATUM_P3.md`](erratum_p2/P2_ERRATUM_P3.md)；文獻：[`LITERATURE_P3.md`](LITERATURE_P3.md)。
