# S5-P5 實作忠實度審查（結果揭曉前）

審查範圍：`stage5/PREREG_S5_P5.md`（v1.2＋E1-A…E1-H、P-REF-A）對照 `stage5/agents/S5_P5/` 全部 `.py`／`.sh`（含未 commit 的修改），以及它引用的 `lab.py`、`e20_equal_count.py`、`e21a_router.py`、`e8_pw_design.py`、`e3_whiten_mech.py`、`S5_P4/s5_p4.py`、`s5_p4_a1_dev.py`、`S5_P2/s5_p2.py`。

## 0. 審查條件與限制
- **沒有讀任何結果**：未開啟 `stage5/agents/S5_P5/results/`、`S5_P5_REPORT.md`、任何含 VUS／AP／bootstrap 數字的檔案；未 ssh；未讀遠端輸出。
- **沒有跑任何測試或計算**：本機沒有 `torch`，故只對全部 `.py` 做 `ast.parse` 語法檢查（20 個全部通過）。以下結論來自閱讀程式碼，不是執行結果。
- 凍結名單 `p5_training_lineage_exclusion_v1.csv`：本機 SHA-256 為 `50bbd140…973142`，與程式內 `EXPECTED_LINEAGE_SHA256` 相同；12 列資料。
- 行號為目前工作樹的行號。路徑省略 `stage5/agents/S5_P5/` 前綴者即該目錄。

## 1. 摘要
| 等級 | 數量 | 項目 |
|---|---|---|
| **嚴重**（會改變閘門或判定） | **1** | S1：RR 三臂用 P4 faithful 專家轉換，EGR-old 用 P2 舊 rank 轉換 |
| 中度 | 7 | M1 P-REF 摘要階段維度不符（會崩潰）；M2 D-B 以中位數填補未覆蓋點；M3 P-REAL 對 DEV-B 取不到 token／標籤；M4 P-REF 時序揭露為寫死常數；M5 非學習臂未接線；M6 純度不足時 fail-closed 而非「排除並報實際 n」；M7 P-REF 無續跑機制＋3500 秒逾時 |
| 輕度／規格模糊 | 8 | L1–L8（見 §4） |

**最重要的一條**：S1 會讓「RR−EGR-old」同時混入專家轉換的差異。A1-1(a) 已知舊轉換比保真轉換好 +.031，所以 EGR-RR 在 RR 選擇條件與 G1 上可能被系統性拖累。D-A 的 RR−RR-shuffle 不受影響，因為兩臂用同一轉換。建議在任何 D-A 數字被看到之前先修。

## 2. 逐項核對表（對應任務 1–9）

### 2.1 資料池
| 檢查點 | 判定 | 依據 |
|---|---|---|
| 讀凍結 lineage 名單、SHA 固定 | 符合 | `p5_development.py:37,172-173,184-185`；`rr_features.py:574-702`（缺檔、無可辨識鍵、鍵不在池內、無列被移除都會 raise）；`p5_data.py:80-85` |
| 511 條／381 組 | 符合 | `p5_development.py:182-183`（硬性檢查）；比對鍵為 `group_id`，整組移除 |
| DEV-A 283／217、DEV-B 228／164 分項 | 無法判定（只驗總數） | 程式只檢查 511／381，沒有分項斷言 → L6 |
| fold 沿用 P4 | 符合 | `p5_development.py:186-222` 直接取 P4 `sequence_index.csv` 的 `fold`，並檢查「同組不跨折」「fold 覆蓋 1–5」。P4 本身：DEV-A 用 `dev_a_kfold_groups_v1.csv`、DEV-B 用 `sha256(group\|S5P4\|20261208)` 公式（`s5_p4.py:105-124`）。P5 不重算，所以不會漂移 |

### 2.2 RR 特徵（§3）
| 檢查點 | 判定 | 依據 |
|---|---|---|
| 參考池 R=400、`unique(round(linspace(0,n−1,400)))`、n≤400 取全部 | 符合 | `rr_features.py:26-36`，與 `e21a_router.py:131` 相同 |
| 合法參考 \|Δstart\|≥240、c=合法數 | 符合 | `rr_features.py:39-48,361-363` |
| float32；E21 float16 grid 不用於 RR 特徵 | 符合 | `rr_features.py:113-178`（torch 路徑全程 float32，沒有 autocast／half／TF32 設定）；`p5_development.py:306-326` 由 token cache 轉 float32 重算 |
| 距離 clip [0,1]、`log(max(d,1e−6))`、ε=1e−6 | 符合 | `rr_features.py:20-21,51-57`；比值分母皆加 ε（`:297-298,267,279,288`）；`clip=True` 路徑於 `:351-357`、torch 內 `:175-176` |
| 距離＝0.5·(1−max_j cos)、先 L2 normalize | 符合 | `rr_features.py:164-174`，與 `lab.knn_grid(mode="cross")`／`e20 dist_stats` 相同 |
| PCW：位置置中＋shrinkage ZCA（λ=.1）、統計量取整條序列 | 符合 | `rr_features.py:60-110` 與 `e8_pw_design.pw`／`e3_whiten_mech.zca` 逐式相同 |
| c=0：無效、不產生特徵、不參與 stitch、不填 0 | 符合 | `rr_features.py:363-364,367`（特徵為 NaN）；`p5_development.py:700,712,887`（訓練與推論只用 `valid`）；注意 D-B 的 stitch 另有填補，見 M2 |
| c<3：k=min(k,c)、`c_lt3` | 符合 | `rr_features.py:254,258,401` |
| stable ties（距離升序、同值起點小者在前） | 符合 | `rr_features.py:231-237`（`lexsort`） |
| L1／L3／L30（m10＝最小 ⌈.3c⌉ 個平均） | 符合 | `rr_features.py:255-256`，`(3c+9)//10` 即整數 ceil |
| G3／G30 | 符合 | `rr_features.py:297-298` |
| NR（K=min(10,c)、區塊 ⌊start/240⌋、(1/Σp²)/K） | 符合 | `rr_features.py:258-264` |
| TD3 貪婪去重、排除 \|Δstart\|<240、不足 3 個取最後者並設 `td_lt3` | 符合 | `rr_features.py:215-228`；TDR 於 `:266-267` |
| LBO：移除 b*−1、b*、b*+1；c'≥3 才算 R3；c'<3 → R3=ΔR3=0、`rm_lt3` | 符合 | `rr_features.py:269-290` |
| sham：`default_rng(20261209+視窗索引)`、每視窗一次、移除同樣數量 | 符合（抽樣母體見 L1） | `rr_features.py:372`、`:281-289`；母體是**全部 c 個合法參考**，規格寫「其他合法參考」→ L1 |
| 時間投影：9 統計×2 幾何×(mean,max)＝36＋log c＋3 旗標＝40 | 符合 | `rr_features.py:309-317,386-406`；patch 以 `reshape(15,15,·)` 後對軸 0 彙總，與 `grid.max(axis=1)`（列方向）一致，時間軸是欄 |
| 旗標粒度 | 無法判定 | `td_lt3`／`rm_lt3` 是「該視窗任一 patch、任一幾何」的 OR（`:374-385,401-404`）；規格只寫「設旗標」→ L2 |
| 4 維序列脈絡 | 符合（解讀見 L4） | `rr_features.py:410-425`：TDR_max 與 ΔR3_max 對「有效視窗×15 欄」取中位數；c<10 比例以有效視窗為母體；log T 用序列長度 |
| 只用訓練折、組等權；std<1e−8 → 0 | 符合 | `rr_features.py:436-557`（每組總質量 1/G；`constant_` 置 0）；`p5_development.py:1069-1071`（fold 的 `train_index` 擬合）；`:1100` EGR-old／APP 不用 scaler |
| 無序列內標準化 | 符合 | 無相關程式 |
| 前置檢查：合成單元測試、C1 parity | 符合（未執行） | `test_s5_p5_synthetic.py:45-110` 涵蓋 c=0/1/2、同值、零距離、cos>1；`p5_parity.py:30-31,217-335`（容差 2e−3、Spearman≥.999、40 組比較、10 條 C1）。本次未執行 |

### 2.3 模型臂（§4）
| 檢查點 | 判定 | 依據 |
|---|---|---|
| EGR-old＝`OldTransformStore` 的舊 rank 轉換 EGR | 符合 | 實際批次走 `TrainingStore.batch_for_arm` 的 `old_expert_path` 並 ×16 重複（`p5_development.py:577-591`），與 `OldTransformStore.batch`（`s5_p4_a1_dev.py:520-553`）等價；`old_expert_path` 由 P4 的 `prepare_old_transform` 產生（`:556-580`）。模型是 `EGRv2`（無 RR） |
| **RR 三臂的專家轉換** | **偏離（S1）** | 見 §3 S1 |
| RR-gate-only：RR 進閘門、無第六專家 | 符合 | `p5_models.py:67-86`（5 個閘門輸出、無 `rr_profile_expert`）；輸入維度 128+8+44+40+4（`:32`） |
| RR-shuffle：同序列內視窗塊置換、15×40 一起搬、含 log c 與旗標 | 符合 | `p5_models.py:201-231`；置換只在有效視窗內進行；在標準化之後才置換（`p5_development.py:522-527`） |
| 置換 seed＝20261211＋序列索引；訓練與推論一致；序列脈絡不動 | 符合（索引定義見 L3） | `p5_models.py:33,225`；訓練 `:524-527`、D-A 推論 `:882`、D-B `p5_external.py:235-239`、P-REF `p5_probe.py:669-675` 皆走同一函式；`rr_context` 不經置換 |
| EGR-RR 剖面專家 40→64→1 | 符合 | `p5_models.py:73-81,122-125` |
| APP：只用外觀（P1 M3 架構） | 符合 | `p5_models.py:166-198`：LayerNorm→Linear(896,128)→ReLU→+position→2 層 Transformer(128, 4 頭, ff 512)→Linear；與 P2 的 `encode_features`＋trunk 同構 |
| 「M3 hidden」＝P2 `encode_features` 128 維 | 符合 | `p5_models.py:102,106`；`s5_p2.py:190-191` |
| 必報：閘門權重、entropy、加權 logit 貢獻、參數量 | 符合 | `p5_models.py:146-159`；`p5_development.py:782-810`；`p5_evaluation.py:456-501` |

### 2.4 訓練配方
| 檢查點 | 判定 | 依據 |
|---|---|---|
| AdamW lr 1e−3、wd 1e−2 | 符合 | `p5_development.py:686` |
| 10 epochs、batch 256、取最後 epoch、無早停 | 符合 | `:708,717` |
| 組等權取樣（每組 256 窗、權重 1/(G·256)） | 符合 | `p5_development.py:701-714` 呼叫 `p2.sample_group_epoch`（`s5_p2.py:291-304`）；損失乘 `steps_per_epoch`，與 P4 `train_model`（`s5_p4.py:706-733`）一致 |
| pos_weight 上限 50 | 符合 | `p5_development.py:691` → `p4_pos_weight`（`s5_p4.py:679-689`，`min(50,…)`），只用訓練折 |
| 欄目標＝16 點標籤平均；欄 logit；soft-BCE | 符合 | `:748-754`，目標來自 P4 `target_path` |
| c=0 視窗不進訓練 loss | 符合 | `:700`、`build_group_refs(use_valid=True)`（`:636-652`），五個臂一致 |
| 3 種子 20261208／09／10 | 符合 | `p5_development.py:38`；`run_oof_training_queue.sh:10`；`p5_evaluation.py:25` |
| 集成先平均點機率再算指標 | 符合 | `p5_evaluation.py:139-147`；D-B `p5_db_evaluation.py:142-146`；`seed_ensemble` 欄位寫明 |
| 3 個種子都完成後才評估 | 符合 | `p5_evaluation.py:57-95` 要求 5 折×3 種子的 task 收據、checkpoint 與分數檔全部存在；`run_oof_followup.sh:20-88` 等 OOF 佇列結束後才跑評估 |
| 訓練期不計指標 | 符合 | `train_task`（`:1059-1171`）只存機率與細節，不算指標 |

### 2.5 非學習臂
| 檢查點 | 判定 | 依據 |
|---|---|---|
| FUSE2（RAW_x30＋PCW_x30 序列內百分位秩平均） | 符合（函式）／未接線 | `p5_nonlearning.py:91-118`（平均秩，(rank−.5)/n）。**沒有被任何 D-A／D-B／P-REF 評估呼叫** → M5 |
| TD-k3（PCW 幾何、TD3 經 lab readout） | 符合（函式）／未接線 | `p5_nonlearning.py:18-45,121-132` → M5 |
| LBO-k3（c'<3 退回 d₍₃₎） | 符合（函式）／未接線 | `p5_nonlearning.py:48-88`；退回邏輯在 `:78-79` → M5 |
| RAW_x30、PCW_x30、PCW_k3、RAW_k3 | 符合 | 取自 P4 凍結基準（`p5_evaluation.py:185-195`、`p5_db_evaluation.py:174-176`） |
| FIXED | 未接線 | 全部 `.py` 中沒有 FIXED → M5 |

### 2.6 D-A／D-B 評估（§6）
| 檢查點 | 判定 | 依據 |
|---|---|---|
| 共同有效集合 | 符合 | `p5_evaluation.py:171-182`：任一學習臂有未覆蓋點，該序列從**所有臂**移除，並記入 `excluded_common_valid_series`（`:578`）；無正例／全正例者另於 `:216-217` 略過（兩類合併計數，見 L7） |
| D-A 組級 bootstrap 10,000、seed 202712100501 | 符合 | `p5_evaluation.py:28-29,242-273`（組內先平均，再重抽組） |
| D-B bootstrap 10,000、seed 202712100504 | 符合 | `p5_db_evaluation.py:33-34,277-304` |
| D-B 三個集合 56／27、34／15、49／8 | 符合 | `p5_db_evaluation.py:467-473` 硬性檢查，不符即 raise；`run_oof_followup.sh:228-235` 再驗一次 |
| 指標：lab VUS-PR sw=100、INCART 前 40,000 點、單位內平均、單位等權 | 符合 | `p5_db_evaluation.py:234,399`（`vus_pr(..., sw=100)`）、`:277-304`（先 `groupby(unit).mean()` 再等權）；D-A 同用 `vus_pr(sw=100)`（`p5_evaluation.py:224`） |
| DEV-only 模型用 511 條全部訓練 | 符合 | `train_task(fold=None)`（`p5_development.py:1069`；scaler 也用全部 511）；`p5_external.py:86-116` 載入 `full/all511` |
| 外部推論 RR 特徵：float32、整條 record 內 PCW、訓練 scaler | 符合 | `p5_external.py:384-394,230-234` |
| 未覆蓋點的處理 | 偏離（輕度） | `p5_external.py:186` 以中位數填補；D-A 則整條序列剔除 → M2 |

### 2.7 開發閘門與決策（§6）
| 檢查點 | 判定 | 依據 |
|---|---|---|
| G1：X−PCW_x30 ≥ +.03 且 CI 下界 > 0；各層點估計 ≥ −.03 且 CI 下界 > −.10；另報最差組、下尾、損失>.10 比例 | 符合 | `p5_evaluation.py:295-321,276-292` |
| G2：INCART ≥ 0、INCART-S ≥ 0、MCM ≥ −.03（點估計） | 符合 | `p5_db_evaluation.py:513-520` |
| X−RAW_x30 三集合都報告 | 符合 | `p5_db_evaluation.py:486-495` |
| RR 選擇：D-A RR−shuffle ≥ +.01、D-A RR−old ≥ +.01、D-B INCART RR−old ≥ 0 | 符合 | `p5_evaluation.py:452-453,587-596`；`p5_db_evaluation.py:497-505,555-558` |
| 決策表順序 RR→old→STOP；控制臂永不入選；無其他 tie-break | 符合 | `p5_decision.py:60-81`（候選只有 EGR-RR／EGR-old） |
| 決策檔不依賴 §5 探針（E1-H） | 符合 | `p5_decision.py:37-125` 只讀 `d_a_evaluation.json`／`d_b_evaluation.json`；`run_oof_followup.sh:238-262` 在決策之後才跑 P-REF 與 P-REAL |
| 決策的**內容**是否忠實 | **受 S1 影響** | RR−old 與 EGR-RR 的 G1 都混入專家轉換 |

### 2.8 P-REF（§5.1＋P-REF-A＋E1-E 第 9 點＋E1-F）
| 檢查點 | 判定 | 依據 |
|---|---|---|
| 16 組主要集合、排除 E1-A 名單內那組並另報 | 符合 | `p5_probe.py:173-213,1359-1376`（以 `p5_d_a_pool_manifest.csv` 是否含該序列判定） |
| 每組取 train 部分最長一條、同長取名稱最前、使用 [0,1740) | 符合 | `p5_pref.py:283-339`（排序鍵 group、−長度、name） |
| 22 槽、起點 0…1260；query 起點 1500 | 符合 | `p5_pref.py:24-26` |
| 共用渲染（detrend／min-max 取自乾淨 [0,1740)）、PCW 取自乾淨 26 個視窗且不重估 | 符合 | `p5_pref.py:48-84,262-280`；`p5_probe.py:894-924` |
| 注入：第 90–150 點；σ＝該視窗標準差；尖峰 +6σ、水準 +3σ（60 點）、頻率 2σ／週期 10 | 符合 | `p5_pref.py:87-115`（尖峰位置取視窗中心 120，規格未指定位置） |
| 擾動副本：×U(.8,1.2)、位置 ±10、`default_rng(20261212+100·組索引+槽號)` | 符合 | `p5_pref.py:118-148`；組索引取原 17 組字典序（`p5_probe.py:192-196`） |
| 各臂槽位：B1 槽 9；C5 槽 1,5,9,13,17；D5 同槽另兩形狀交替；F5 槽 8–12；DF5 槽 8–12 不相似；F8 槽 7–14；E5 正常重複；A0 | 符合 | `p5_pref.py:29-41,204-238`（`tuple(range(7,15))` 即槽 7–14） |
| 共同錨點 {0,2,3,4,6,15,16,18,19,20,21}、只在 A 臂計分一次 | 符合 | `p5_pref.py:42`；`p5_probe.py:1125-1150`（A 臂擾動模式的錨點結果快取並重用）；其餘臂的 `a_common_anchor_scores` 為空（`:1237-1239`） |
| 學習臂計分：novelty 用「query＋該臂全部錨點」為母體的欄 rank；序列脈絡取自乾淨區段；用「排除該組」的 OOF fold 模型 | 部分偏離 | 母體、脈絡、fold 正確（`p5_probe.py:558-598,1072-1085,1105`）；**RR 三臂用 faithful 專家（min-max→logit）而非欄 rank**（`:564-584,696-718`）→ 與 S1 同源 |
| query 分數＝注入區 60 點平均 | 符合 | `p5_probe.py:56,724` |
| z＝(s−s_A)/max(IQR_A, ε_M)；ε_M＝16 組 A 臂 IQR 的第 10 百分位（逐方法） | 符合 | `p5_pref_analysis.py:40-99,102-161`（`np.quantile(·,.10)`；`max(IQR, ε_M)` 於 `:150`） |
| 另報：MAD 版本、IQR<ε_M 組數、leave-one-group-out、原始分數差與距離差 | 符合 | `p5_pref_analysis.py:133-158,164-198,706-778` |
| bootstrap 10,000、seed 202712100503、組為單位、形狀先組內平均 | 符合 | `p5_pref_analysis.py:9-10,164-198` |
| H5a：z(D5)−z(C5)；z(DF5)−z(F5) 且 z(F5)−z(A) CI 上界 < 0；x30 在 F8 vs F5；PCW_k3／RAW_k3 各自判定 | 符合 | `p5_pref_analysis.py:417-502` |
| H5b：代理特徵單位（訓練折標準化）；\|Δ(F5−A)\|−\|Δ(DF5−A)\|、\|Δ(F5−A)\|−\|Δ(E5−A₀)\|；TDR_PCW 主要、ΔR3_PCW 第二；注入區欄最大 | 符合 | `p5_pref_analysis.py:504-562`（欄 5–9 涵蓋第 90–149 點；以訓練折 scaler 標準化，`p5_probe.py:1153-1158`）。**但摘要階段會因維度不符而崩潰** → M1 |
| H5c 遮蔽修復：[z(A)−z(F5)]_RR − [z(A)−z(F5)]_shuffle，CI 上界 < 0 | 符合 | `p5_pref_analysis.py:613-625` |
| H5c 正常重複守衛：[z(E5)−z(A₀)]_RR − …_shuffle ≤ 0.25（點估計） | 符合 | `p5_pref_analysis.py:640-650` |
| 舊版百分位與新版都保存 | 符合 | `p5_probe.py:1418-1446`（各自獨立 csv）；`p5_pref_analysis.py:445-466,651-704` |
| 閘門反事實（固定專家 logit 與序列脈絡，只換 RR） | 符合 | `p5_probe.py:1264-1331`；只對 EGR-RR、F5／C5 |
| C5 照實報告（H5c） | 部分 | H5c 的 z／百分位對比只含 F5 與 E5（`p5_pref_analysis.py:567-625`）；C5 的原始分數留在 csv，可事後補算 → L8 |
| 純度檢查不足時「排除並報實際 n」 | 偏離（fail-closed） | `p5_probe.py:1375-1376`、`p5_pref_analysis.py:176` 要求恰好 16 組，否則 raise → M6 |
| 四種結論 | 偏離（文字） | 結論 3 在程式中是「找不到任何遮蔽＋修復型態」（`p5_pref_analysis.py:800-802`），規格的結論 3 是「RR 對各種污染一樣提升」→ L5 |
| 事前揭露（E1-E／E1-F 時序） | 偏離（寫死） | `p5_probe.py:1424-1435` → M4 |

### 2.9 其他風險
| 風險 | 判定 | 說明 |
|---|---|---|
| 外折標籤進入訓練或標準化 | 未發現 | scaler 只用訓練折（`p5_development.py:1069-1071`）；`pos_weight` 只用訓練折標籤；RR 特徵、PCW、`refresh_sequence_means`、`context_path` 都是 label-free；P-REF 純度檢查用標籤屬 oracle，規格允許 |
| 用 float16 grid 算 RR 特徵 | 未發現 | 只有基準臂（`baseline_path`）與 parity 使用 float16 grid |
| 靜默丟棄失敗序列 | 大致無 | D-A 共同集合有記錄（`p5_evaluation.py:578`）；缺分數、checkpoint 不符都 raise。唯一例外是 D-B 的中位數填補 → M2 |
| seed／fold 不一致 | 未發現 | 種子、fold 皆由單一常數／P4 索引提供；shuffle 的「序列索引」在三個階段定義不同（L3） |
| 與預登記不一致的硬編碼常數 | 有 | `p5_probe.py:1424-1435` 的 `p_ref_scores_already_computed_at_receipt: False`；`run_oof_followup.sh` 與 `p5_decision.py` 內的各項斷言常數與規格一致 |

## 3. 嚴重偏離

### S1　RR 三臂的專家轉換與 EGR-old 不同（會改變 G1、RR 選擇條件與決策）
- **預登記條文**
  - §2 第 2 點：「專家轉換改回 P2 的欄 rank 轉換（依據 A1-1(a)）」。
  - §4：三個關鍵差值 `gate-only − old`＝「RR 調度訊號」、`RR − gate-only`＝「第六專家」、`RR − shuffle`＝「正確配對的局部資訊」；gate-only 的用途是「RR 只用來調度**既有專家**的效用」；唯一允許的額外差異是 gate-only 多 40＋4 維輸入。
  - R6 第 134 行：「P5 使用欄 logit 可一致重現」。
  - §5.1：學習臂計分時「novelty 專家的欄 rank 轉換」。
- **實作行為**
  - `p5_development.py:676-689`：只有 `arm == "EGR-old"` 才呼叫 `prepare_old_transform`、使用 `old_expert_path`。
  - `p5_development.py:568-576,598-606`：其餘三個 RR 臂的專家張量來自 `expert_path[start:start+240]`，即 P4 的**逐點 faithful 轉換**（`s5_p4.py:441-454`：float16 grid→`lab.readout`→序列內 min-max→clip→logit），不是欄 rank logit。
  - D-B 外部推論（`p5_external.py:273-281`）與 P-REF（`p5_probe.py:687-718`）以相同方式分流，所以訓練、D-B、探針彼此一致，但都與規格不一致。
- **影響**
  - D-A：`RR-gate-only − EGR-old`、`EGR-RR − EGR-old`（RR 選擇條件 2）、`EGR-RR` 的 G1 都混入「faithful vs 舊轉換」。A1-1(a) 的描述性結果是舊轉換好 +.031，所以 EGR-RR 在這幾項上有系統性逆風。`EGR-RR − RR-shuffle` 不受影響（兩臂同轉換）。
  - D-B：INCART 的 `RR − old ≥ 0`（RR 選擇條件 3）同樣被混淆。
  - 決策可能被推向「EGR-old」或「STOP」，而不是反映 RR 本身的效果。H5c 的「未確認」結論也會被汙染。
  - P-REF：RR 三臂的 novelty 專家母體轉換與規格不同（faithful 用母體 min-max，不是欄 rank）。
- **建議修正**：**屬「不改凍結規格的實作修正」**，因為規格明文要求舊轉換；做法是讓三個 RR 臂在 `batch_for_arm`、`score_partition`、`p5_external._score_one_model`、`p5_probe._score_candidate_batch` 都使用 `old_expert_path`（`np.repeat(·,16,axis=1)`），模型本身不用改（`RRArmModel.forward` 已吃 `[B,240,4]`）。三個 RR 臂的 OOF 與 full 模型、D-B 外部分數與 P-REF 都要重跑。
  - **時序條件**：只有在任何 D-A／D-B 閘門數字被看到**之前**修正，才屬純實作修正。若已有人看過閘門相關輸出，§6 最後一列要求寫成具名修正案並揭露已看過的內容。
  - 若 Owner 認為 faithful 轉換才是本意，則必須以具名修正案改寫 §2.2 與 §4，並說明 RR−old 不再是純 RR 效果；本審查不建議這個方向，因為 gate-only−old 的定義會失效。

## 4. 中度與輕度偏離

### 中度
| 編號 | 預登記條文 | 實作行為 | 影響 | 建議修正 |
|---|---|---|---|---|
| **M1** | §5.1／E1-F：H5b 用代理特徵（標準化單位）計算 | `p5_probe.py:1211` 存的是 `standardized_rr[22].tolist()`，形狀為 15×40 的巢狀 list；`p5_pref_analysis.py:513-518` 先呼叫 `_finite_vector`（`:15-19`，要求 `ndim==1`），巢狀 list 會 raise `ValueError`。合成測試（`test_s5_p5_synthetic.py:393-395`）傳的是長度 600 的扁平 list，所以測試過、真實路徑過不了 | P-REF 在最後的摘要階段崩潰。csv 已先寫出，但 `p_ref_a_evaluation.json` 不會產生；`run_oof_followup.sh` 的後續 P-REAL 與最終收據不會執行。不影響 D-A／D-B 與決策 | 實作修正：寫出時 `.reshape(-1).tolist()`，或在 `:513` 前先 `np.asarray(...).reshape(-1)`；測試改用真實形狀。未改任何規格 |
| **M2** | §3：c=0 視窗不參與 stitch、不填 0；D-A 以共同有效集合處理 | `p5_external.py:169-190`：未被任何有效視窗覆蓋的點以「已覆蓋點的中位數」填補，只記錄 `uncovered_points`；`p5_db_evaluation.py:101-109` 不檢查該數是否為 0。D-A 則整條序列剔除（`p5_evaluation.py:171-182`） | 兩處處理不一致。INCART 40,000 點、R=400 時 c=0 幾乎不可能，實際影響可能為 0，但沒有任何防護 | 實作修正：在 D-B 評估中斷言所有 `uncovered_points==0`，否則該記錄依 D-A 規則從所有臂剔除並計數 |
| **M3** | §5.2：P-REAL 在 DEV OOF 上計算 | `p5_real.py:113,215` 固定從 `S5_P1/store` 取 `*.tokens.npy` 與 `*.labels.npy`。P4 準備流程顯示 DEV-A 用 P1 store、DEV-B 用 P3 store（`s5_p4.py:421-426`），而 D-A 共同集合含 DEV-B 228 條 | 很可能對 DEV-B 序列 `FileNotFoundError`，P-REAL 無法完成。不影響決策 | 實作修正：token 改用與 RR 特徵相同的 `sequence_tokens`（lab cache），標籤改用 P4 的 `label_path`（`p5_evaluation._label` 的做法） |
| **M4** | E1-F：「實作代理是否已算出 P-REF 分數，由它在報告中如實記錄」 | `p5_probe.py:1424-1435` 把兩個時點的 `p_ref_scores_already_computed_at_receipt` 寫死為 `False`，理由字串也是寫死的 | 揭露欄位不是由證據產生；若 P-REF 曾被跑過，報告會與事實不符 | 實作修正：改為在執行時掃描 `probes/p_ref_runs/` 是否已有舊輸出，並寫入實際結果；或由人工填寫 |
| **M5** | §4：FUSE2、TD-k3、LBO-k3、FIXED 為非學習臂；§8 次要比較要用到 | 三個函式只在 `p5_nonlearning.py` 內自測，沒有被 D-A、D-B、P-REF 或外部評估呼叫；FIXED 完全不存在 | 不影響 G1／G2／決策（它們不是候選）。但 §4 的「必報」與 §8 的次要比較將缺資料 | 實作補充：在 D-A（由 token cache 重算 TD／LBO 格點）與 D-B 加入這些臂的分數與指標，不得進入決策；若不打算做，需在報告中明記「未執行」 |
| **M6** | §5.1：「不純的組排除，並報告實際 n」 | `p5_probe.py:1375-1376`、`p5_pref_analysis.py:12,176` 要求恰好 16 組，否則 raise | 若任一主要組不純，整個探針中止，而不是以較小 n 完成 | 實作修正：允許 n<16，把 n 寫入報告；bootstrap 的組數改為動態 |
| **M7** | §5 探針「即使 STOP 也要完成」 | `run_gpu_probe.sh:63-65` 用 `timeout 3500s`；`run_pref_real` 沒有逐組續跑或逐組落盤，所有結果在最後才寫出（`p5_probe.py:1414-1446`） | 若執行時間超過 3500 秒，整個 P-REF 不會有任何輸出，且 `run_gpu_logged` 對非 4 的退出碼直接中止。是否會超時無法從程式碼判定 | 實作修正：逐組寫出中繼檔並支援續跑；或調高逾時 |

### 輕度與規格模糊
| 編號 | 項目 | 說明與建議 |
|---|---|---|
| L1 | sham 的抽樣母體 | 規格：「從**其他**合法參考中隨機移除同樣數量」。`rr_features.py:281-284` 從全部 c 個合法參考中抽，可能抽到本來就在被移除區塊內的參考。若「其他」指區塊外的參考，則為偏離；特徵已用此定義計算，改動等於重算全部 RR 特徵。建議：在報告中把此解讀寫明；除非主模型明確指出規格本意是區塊外，否則不改 |
| L2 | 旗標粒度 | `td_lt3`／`rm_lt3` 為視窗內任一 patch、任一幾何的 OR（`rr_features.py:374-385,401-404`）。規格只寫「設旗標」。建議在報告中寫明 |
| L3 | shuffle 的「序列索引」 | D-A 為排序後的池索引（`p5_development.py:238`）；D-B 為資料集內排序後的 record 序（`p5_external.py:353`）；P-REF 為 17 組字典序索引（`p5_probe.py:1391`）。同一階段內一致，階段之間不同，不影響「訓練與推論一致」。建議寫入報告 |
| L4 | 序列脈絡的聚合方式 | 「有效視窗上『欄最大 TDR_PCW』的中位數」實作為對「有效視窗×15 欄」的全部值取中位數（`rr_features.py:411-418`），另一種讀法是先對每個視窗取欄間最大再取中位數。建議寫明 |
| L5 | P-REF 四種結論的標籤 | `p5_pref_analysis.py:789-802` 的結論 3 文字與規格不同（規格：RR 對各種污染一樣提升；實作：沒有任何遮蔽＋修復型態）。純描述性，不影響閘門。建議把結論 3 與其他情形分開標示，或照規格定義實作 |
| L6 | 池的分項計數 | 只檢查 511／381（`p5_development.py:182`），沒檢查 DEV-A 283／217 與 DEV-B 228／164。建議補斷言 |
| L7 | 排除計數 | `excluded_common_valid_series`（`p5_evaluation.py:578`）把「無正例／全正例」與「c=0 造成的未覆蓋」混在一起。建議分開計數 |
| L8 | 其他 | (a) H5c 的 C5 對比未出現在摘要（`p5_pref_analysis.py:567-625`）；(b) `p5_probe.py:842-1053` 的 `_pct_rows`、`_calibration_and_z`、`_bootstrap_group`、`_contrast_z` 為未使用的舊程式碼，其中 `_calibration_and_z` 引用不存在的欄位，建議移除；(c) 若某方法在 ≥2 組的 A 臂 IQR 為 0，ε_M＝0，`fixed_a_scales` 會 raise（`p5_pref_analysis.py:91-94`），規格未涵蓋此情形 |

## 5. 已核對且未發現問題的重點（供主模型快速確認）
- 決策邏輯與 E1-H：`p5_decision.py` 只吃 D-A／D-B 兩份 json，順序為 EGR-RR→EGR-old→STOP，不依賴任何探針。
- 閘門數值：G1（+.03、CI>0、各層 −.03／−.10）、G2（0／0／−.03）、RR 選擇（+.01／+.01／0）都是規格的字面值，沒有多餘或遺漏的界值。
- 種子、bootstrap seed：20261208／09／10；202712100501、…04、…03 皆與規格一致；202712100502 屬外部確認，不在本階段。
- 標籤洩漏：未發現外折標籤進入訓練、scaler、pos_weight、PCW 或序列脈絡。
- float16：RR 特徵一律由 float32 token 重算；float16 只出現在基準臂與 parity 的對照端。
- 凍結名單 SHA 與 12 列內容在本機核對無誤；`training_lineage_filter` 對缺檔、無鍵、未對應的鍵、零命中都 fail-closed。

## 6. 建議的處置順序
1. **先修 S1**（任何 D-A 數字出現之前）：三個 RR 臂改用 `old_expert_path`，重訓三個 RR 臂的 OOF 與 full 模型，重算 D-B 外部分數與 P-REF。若已有閘門數字被看到，改走具名修正案。
2. 修 M1（P-REF 摘要維度）、M2（D-B 未覆蓋斷言）、M3（P-REAL 的 DEV-B 資料來源）、M4（時序揭露改為由證據產生）、M6、M7；這些都是不改規格的實作修正。
3. 決定 M5：要接線就在決策前完成並確保不進決策；不接線就在報告中註明「未執行」。
4. 輕度項（L1–L8）在報告的「實作解讀」一節寫明即可；L1 若主模型認為規格本意是區塊外，需另做具名修正案並重算 RR 特徵。
