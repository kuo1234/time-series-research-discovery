# #98 R2｜P3 協議：讀出分解、readout-aligned CLIP-only adapter 與新 held-out（H3）確認

狀態：**本檔在 P3 的新訓練（R4）、α 選擇與 H3 encode／評估之前提交**。append-only；修正只在檔尾「修正紀錄」新增。PR #99 維持 Draft，不 merge。依據：Reviewer「P2 驗收與 P3 自主研究授權」。

本檔之前已完成（0 新訓練、0 新 encode）：
- 可微 LMP 讀出 `code/lmp_torch.py`，與封存 CPU scorer 對等（`tests/test_lmp_torch.py`：3 條 E1 序列 CPU 差 <1e-6、GPU <1e-4，梯度有限；並在 372 條 E1/E2/H1/H2 序列上與 P2 封存 BASE_LMP、A4 LMP 分數比對，最大差 2.6e-7）。
- 讀出分解診斷 A（`code/p3_readout_diag.py`、`diagA/`）：在 VAL、E1、E2、H1、H2 上，對 BASE、P1 AD-NONE、P2 A2/A3/A4、A4 殘差縮放 α∈{0.25, 0.5, 0.75}，分別用 LMP、L、M、P3（單尺度，同一 fuse/upsample/top-k/stitch 路徑）讀出。**H1／H2 自此只作開發集。**
- P2 勘誤（`erratum_p2/`）與文獻重查（`LITERATURE_P3.md`）。

## 1. 讀出分解的結論（決定 P3 路線）

| 問題 | 證據（`diagA/diagA_summary.txt`；H1-WS 為 9 base，配對 bootstrap） | 判讀 |
|---|---|---|
| 底座讀出本身 | BASE 的 weak local AP：P3 − LMP **+0.151 [+0.090, +0.209]**；L − LMP **−0.267**；M − LMP −0.091。頻率族反向：H2-FREQ P3 − LMP −0.033，PHASE −0.076 | 原 LMP 在 WS 弱定位上的弱點來自 L／M 尺度（池化 token），P 尺度較好；但 L／M 對頻率族有幫助。單看 P-only 不能取代 LMP。 |
| adapter × 讀出交互 | A4 − BASE 的 weak local AP：@P3 −0.030 [−0.117, +0.073]，@LMP −0.095，@M −0.176，@L −0.119；交互 (A4−BASE)@P3 − (A4−BASE)@LMP **+0.066 [+0.034, +0.097]**（VUS +0.021 [+0.010, +0.034]）。H2-FREQ 的 A4 增益只經 P3／LMP（@P3 +0.193、@LMP +0.142），@L +0.004、@M +0.049 | P-scale 訓練的 adapter 對池化後的 L／M token 有害或無益：**讀出不匹配是殘留負遷移的一部分（統計交互，非因果證明）**。 |
| 殘差縮放（無訓練） | A4 α=0.25 − BASE@LMP：H1-WS VUS −0.004、weak local −0.012（CI 含 0）；H2-FREQ +0.052、PHASE +0.019、H1-W +0.053；α 越大，FREQ 越好、WS 越差（α=0.5：FREQ +0.094、WS weak local −0.042） | α 是平滑的取捨，是必要的簡單對照，也可能是部分解法。 |
| 頻率簡單對照 | SPEC_CENT（自建譜心偏移）H2-FREQ VUS 0.420、`RK(LMP+SPEC_CENT)` 0.477；`RK(LMP+GO_STFT)` 0.362；A4 0.528 | FREQ 上 A4 仍高於自建頻率控制，但 SPEC_CENT 融合是比 m4 kNN 更強的 FREQ 對照，必須納入。 |

## 2. 假說與單一主變因

**H-R**：讓所有依賴讀出的訓練項（排序損失、尾端抑制、幾何保持、VAL 選模）都使用推論時的 LMP 讀出，可減少 L／M 尺度的負遷移，並讓 FREQ 增益經由 L／M 尺度也成立。這是**唯一**的主變因；其餘設定與 P2 A4 完全相同（EB 目標、族別平衡抽樣、view 共模移除、資料、seed、超參數、最多 600 steps、patience 3）。唯一的必要差異：幾何保持從「P-scale token kth 距離」改成「L、M、P 三個尺度的 patch map」，因為這是 LMP 讀出實際使用的量。每 run 的 wall 上限改為 25 分鐘（LMP 前後向較慢；steps 上限不變，保持相同更新步數預算）。

不擴張容量、不重掃 guide、不改事件生成。

## 3. 臂與候選選擇

- **R4**（新訓練）：`p3_train.py R4 <seed>`，seeds 0,1,2；約 0.26M 參數。
- **A4**（P2 凍結 checkpoint，不重訓）：相同訓練預算的 P-objective 對照。
- **殘差縮放 α**（兩者共同、無訓練）：推論時 `x + α·Δ`，α ∈ {0.25, 0.5, 0.75, 1.0}。**選擇規則（只用 VAL）**：對每個候選，在 VAL（P1 val 40 條事件＋22 條正常，訓練生成器）上以 LMP 讀出算 VAL_BAL（P2 定義），取 3 個 seed 平均最高的 α；同分取較小 α。記錄 BASE（α=0）的 VAL_BAL。
- 凍結到 H3 的候選：**C1 = R4@α_R4（主候選）**、C2 = A4@α_A4、以及 R4@1.0、A4@1.0（描述用）。選擇結果與 checkpoint hash 在 H3 encode 前 commit。

## 4. 對照（H3 上一律報告）

`BASE_LMP`（原 ViT4TS anchor）、`BASE_P3`（同 token 的單尺度 P 讀出，僅描述）、`RK(LMP+NUM_knn1_m4)`、`RK(LMP+GO_STFT)`、`SPEC_CENT`、`RK(LMP+SPEC_CENT)`（自建頻率控制，規格見 `code/freq_controls.py`，本檔提交前已固定）、`RK(LMP+C1)` anchor 融合（描述）。

## 5. 新確認集 H3（全新 R2 seed；候選凍結後才 encode）

`code/p3_heldout.py`；共 180 條 × 21 = **3,780 張**（≤ 4,000）。
- **H3D**：`i94_fixture` AR2／SEAS／RWS，seeds `202612996001–004`（12 base），每 base 9 條：`N0, N1, BEN_LVL, BEN_AMP, W|SPIKE4_a0.4, W|SHIFT32_a0.4, WS|SPIKE4_a0.4|SHIFT128_a3|NEAR, WS|SHIFT32_a0.4|SPIKE4_a5|NEAR, WS|SPIKE4_a0.4|SPIKE4_a5|FAR`。**含 benign**。
- **H3F**：頻率夾具，新 namespace `i98:r2:frequency-pairs:heldout-p3:v1`，seeds `202612997001–012`（12 base）× {N0, N1, BURST, FREQ, PHASE}。
- **FREQX（頻率外推，存為 H3F 的 cond `FREQX`）**：同一 H3F base 的 N0 FREQ packet，載波比改為較細微的 U(1.15, 1.25)（夾具原 1.38–1.53；訓練 FQT 1.8–3.0）；正常 packet、支撐、事件分量 RMS 不變；共用 H3F 的 N0/N1 作 LOBO 門檻。
- seed 程式檢查：不與任何既有 namespace（DEV／CONFIRM／SMOKE／R3、#99 頻率夾具、pilot 事件、teacher、H1／H2）重疊；CONFIRM 不開。

## 6. 評估與預先登記判定（只看 H3）

指標與門檻同 P2（`i94_eval.evaluate`、LOBO 名目 1%：H3D 由其餘 11 base、H3F 由其餘 11 base 的 N0/N1 校準；實測 point FAR 與 false episodes 一併報）。主指標 VUS-PR（LMP），次指標 weak local AP、weak recall、strong coverage、benign（BEN_LVL/BEN_AMP）point FAR／episodes、事件序列的事件外 FAR。統計：base 為單位、seed 先平均、配對 bootstrap 10,000 次（種子由 (set, contrast, metric) 雜湊）；另報每個 seed。**同 FP 預算 oracle**：依 #101 契約（以 BASE_LMP 在同一序列的實測事件外 FP 數為預算，取事件 ±8 外第 B+1 大分數為門檻）只作診斷，不與 own-normal 校準混稱。

| 代號 | 對比 | 集合 |
|---|---|---|
| Q1 | C1 − BASE_LMP | H3D-WS、H3D-W、H3F-FREQ／PHASE／BURST、FREQX |
| Q2 | C1 − C2（讀出對齊 vs P 對齊，各自 α） | 同上 |
| Q3 | R4@1 − A4@1（不縮放時的讀出對齊效果） | 同上 |
| Q4 | C1 − RK(LMP+NUM)、C1 − RK(LMP+GO_STFT)、C1 − RK(LMP+SPEC_CENT) | H3F-FREQ、FREQX、PHASE |

判定（結果出來後不改）：
1. **WS 安全**：H3D-WS 上 Q1 的 weak local AP CI 下界 > −0.05 **且** VUS CI 下界 > −0.02。
2. **benign／正常代價**：H3D 的 N0/N1 與 BEN（各自）實測 point FAR 與 false episodes/1k ≤ 2× BASE_LMP；H3D-WS strong coverage 下降 ≤ 0.05。
3. **頻率增量**：H3F-FREQ 上 Q1 VUS CI 下界 > 0，且 Q4 三個對照的 VUS CI 下界皆 > 0。
4. **頻率外推**：FREQX 上 Q1 VUS CI 下界 > 0；再加 Q4 三者下界 > 0 才稱超過簡單頻率控制。
5. **讀出對齊有效**：Q2 在 H3D-WS weak local AP 的 CI 下界 > 0，或在 H3F-FREQ VUS 的 CI 下界 > 0（另一者不顯著變差：點估計 > −0.02）。
6. 1、2 皆成立 → C1 可作為「不傷原 ViT4TS 的 scoped 增強」候選；再加 3（和／或 4）成立 → 頻率型事件有 synthetic-supervised 增量。1 不成立 → 不是安全替代。若 5 不成立 → 「讀出不匹配」不是可用的改良槓桿（即使分解上有交互）。全部不成立 → 依授權收尾。
7. 不做多重比較校正（探索性）；不宣稱新穎性（CAP、MuSc、WinCLIP、殘差縮放、合成監督皆有先例；見 `LITERATURE_P3.md`）。

## 7. 預算

| 項目 | 上限 | 計畫 |
|---|---|---|
| GPU device-hours（保守：診斷 wall、smoke、訓練、α 選擇、H3 建置與打分 wall 全部算） | 4 | 診斷 A 已用 0.75 h（wall 2,716 s，含 CPU 數值控制）＋smoke；R4 3 run 約 0.35–1.25 h；其餘 < 1 h |
| 新 encode | 4,000 | 3,780（H3） |
| 可訓練參數 | 1M | 255,233 |
| seed | 3 | 3 |

## 修正紀錄（append-only）

（無）
