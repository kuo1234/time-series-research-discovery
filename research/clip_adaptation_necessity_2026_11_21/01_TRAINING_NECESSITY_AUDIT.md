# 01 — TRAINING_NECESSITY_AUDIT：ViT4TS 的瓶頸在哪裡？訓練 CLIP 能解除什麼？

日期：2026-11-21。基準：`main` @ `ce7dcf7`；PR #68、#76、#77、#78、#80、#81 的提交結果與 Reviewer 留言。
本文件先整理既有證據（Gate 0），再報告本次的 Gate 1 診斷 **TN-1**（資訊階梯），最後回答「改動模型權重能解除哪一個凍結計分器無法解除的限制」。

## 1. Gate 0 — 證據表

分級：**確認**＝事前封存或可重算、已通過 Reviewer；**支持未唯一辨識**＝與資料一致但混淆未排除；**未驗證**；**否決**；**無資料無法判斷**。

| # | 主張 | 分級 | 證據（出處） | 限定 |
|---|---|---|---|---|
| E1 | OEWK 相對 FIXED 是穩定增量 | 確認 | Paper11-C／MA-P0：+0.0681；來源是逐窗比對（+0.0323）與排除重疊（+0.0295）（PR #68） | 標準成分，無方法新穎性 |
| E2 | B6 patch-only 在 Yahoo A3/A4 有效、其他族群受損 | 確認（探索性） | E-READ HOLD：TARGET +0.160、GUARD −0.066、ALL11 −0.025（PR #77）；A1/A2 +0.001（PR #78 更正） | TARGET 是已讀標籤定義；產生器特定 |
| E3 | 深度 × 記憶規則 × 尺度池化有交互作用 | 確認 | E-READ：B6→Final +0.091、P→LMP +0.091 都必要；E-LAYER 的 B6 NO-GO 只在 M0＋LMP 契約下成立 | — |
| E4 | 局部性 ≠ 異常可分性 | 確認 | waveform 局部質量 B3 0.989 vs Final 0.437 是 oracle 配對；G2（B3 遮蔽情境）AP 0.057；B3 GUARD −0.161；#79 F0 分歧 router AUROC 0.455 | — |
| E5 | 短事件點 AP 的主因是 patch 有效時間跨度 | 支持未唯一辨識 | E-CAUSE：跨度 +0.450；密度 −0.012（PR #78） | Reviewer：U−C 混入畫布占用、active token 數、位置編碼；降級為「非純因果」 |
| E6 | 高密度視角／tiling 已探索，非新方法 | 確認 | PXD-1／DX-2；E-CAUSE 候選臂 `NOVELTY_INSUFFICIENT` | 不可重做 |
| E7 | 多數短事件上數值方法較強 | 確認（合成）／支持（真實） | E-CAUSE：14 類中 13 類數值 kNN 勝過或不輸；E-READ TARGET：DIFF 0.803 vs 最佳 CLIP 0.533 | 長事件與 NAB/NASA/SMD 上 ViT4TS 反而較強（SMD 0.426 vs \|diff\| 0.165） |
| E8 | 跨層線性可解碼性高 | 確認 | CLP-1：held-out benchmark R²(Final→B6) 0.75–0.84、R²(B6→Final) 0.56–0.74（PR #81） | DEV 半部 |
| E9 | 跨層 Ridge 殘差不優於零訓練置中 Final | 確認 | CLP-1：非 Yahoo +0.0053 [−0.035, +0.049]；Yahoo −0.025；`CROSSLAYER_RESIDUAL_CLOSED` | **只關閉已測的殘差方法**，不代表所有表徵訓練被否決 |
| E10 | 距離幾何（置中）有族群反向的效果 | 確認（探索性） | M-G1：NAB +0.081、A3 −0.031；Paper11-C INCONCLUSIVE；CLP-1：FC − F 非 Yahoo +0.053、Yahoo −0.031 | — |
| E11 | 渲染邊框、讀出算子、末段注意力不是瓶頸 | 確認 | E-FRAME `FRAME_NO_GO`；E-READ H-READOUT 不成立、H-LASTMIX 被反駁 | — |
| E12 | CLIP 相對原始像素有增量 | 確認（單來源） | E-ENC：FIXED − PIX +0.140 [0.042, 0.282]；random ViT ≈ raw pixels（PR #37） | 只有 Z 資料；SubPCA 對照 INCONCLUSIVE |
| E13 | Patch embedding 不會丟像素資訊 | 確認（理論） | 本次：灰階輸入下 conv1 有效映射 896×256，秩 256、條件數 235（`ln_pre` 只去掉每 token 平均與尺度） | — |
| E14 | 訓練 CLIP（adapter／LoRA）對本專案有幫助 | **無資料無法判斷** | 本 repo 從未訓練過 CLIP 權重 | 本次也不訓練（見 §3） |
| E15 | 渲染後哪些事件不可見 | **未驗證 → 本次 TN-1** | — | — |
| E16 | 凍結 token 是否保有短事件的線性可解碼資訊 | **未驗證 → 本次 TN-1** | CLP-0／CLP-1 量的是層間可解碼性，不是「異常」可解碼性 | — |

**已否決、不可重包裝的方法：** E-LAYER 直接換層；G1A NCE；G2 遮蔽情境 B3；PPM／PXE；CPD；末段注意力手術；讀出算子；去邊框；無路由數值混合；
#79 分歧 router；tiling＋B6 候選臂；**跨層 Ridge 殘差（CLP-1）**。任何「Final→B6 非線性映射」「B6 殘差 adapter」都必須先證明自己不是 CLP-1 的非線性版本。

## 2. Gate 1 — TN-1 資訊階梯（完整報告：`tn1/TN1_RESULT.md`）

**設計。** E-CAUSE fixture（3 族群 × 新種子 9001–9005），14 個事件類別＋4 個振幅掃描類（1 點尖峰 0.5／1／2／4 px）。
每個類別、每個表示層級（NUM 原始值、PIX 像素、B0 patch embedding、B3、B6、B9、Final）量兩件事：
(a) **有標籤的線性探針 AUROC**（線性可取得性的上限，oracle）；(b) **normal-only reference kNN AUROC**（可部署的可分性）。

**事前判定：`INSUFFICIENT_EVIDENCE`**（R1–R4 在 10 個目標類別都不成立）。主分析的負例含邊框 token，AUROC 下限約 0.75（我的設計缺陷，已揭露）；
以下引用 **Addendum A1（配對負例，POST-HOC，計算前宣告）**，其下限正確（0.5 px 尖峰在所有層級 0.494–0.503）。

| 假說 | TN-1 證據（A1，1–4 點目標類別） | 判讀 |
|---|---|---|
| **H1 渲染瓶頸** | 所有類別的渲染可見比例 ≥ 0.99；但 0.5–4 px 尖峰在**所有**表示（含原始數值 kNN 0.500–0.516）都接近 0.50 | 不是「渲染後不可見」，而是**低於雜訊**；任何表示（含數值）都救不回。對 14.4 px 以上的事件，渲染不是瓶頸 |
| **H2 Patch embedding 瓶頸** | 灰階 conv1 有效映射秩 256、條件數 235（理論）；B0 探針低（0.52–0.75）是線性不可取得 | **不成立**：conv1 是單射；可訓練 patch projection 無法增加資訊，也無法改變 16 點的 token 時間支持 |
| **H3 Transformer 表徵瓶頸** | 探針 PIX→B0→B3→B6 單調上升，B6 最高；B6 → Final 掉 0.037–0.082 | 晚層有小的線性可取得性損失，**但凍結 B6 讀出就能取回**（E-READ `B6\|OEWK\|P` 已是此做法）；不需要改權重 |
| **H4 計分／幾何瓶頸** | 同層有標籤探針比 normal-only kNN 高 0.071–0.157（B6）、0.037–0.090（Final）；逐位置置中反而有害（−0.011 至 −0.088） | 是階梯中**最大的缺口**；但量測用了同一注入器的合成標籤（含學注入器的成分）。補這個缺口只需要凍結特徵之上的讀出，不需要改 ViT 權重 |
| 數值基線 | 16 點數值 kNN 對所有 CLIP 層級的 kNN：−0.000 至 +0.115（目標類別）；16／64 點尖峰與時間反轉 +0.110 至 +0.162 | 對短事件，原生數值方法不輸任何凍結 CLIP 層級 |

## 3. Gate 1 的答案：改動模型權重能解除哪一個凍結計分器無法解除的限制？

**沒有找到。**

1. 渲染／雜訊極限：任何權重都無法恢復低於雜訊的振幅（TN-1 A1：數值與 CLIP 同樣 ≈ 0.50）。
2. Token 時間支持（E-CAUSE 主因）：由 16 px patch 決定，層內 adapter 或 patch projection 都無法改變；只能改渲染（已探索、NOVELTY_INSUFFICIENT）。
3. 晚層損失（B6 → Final）：凍結的較淺層讀出即可取得（E-READ、TN-1）。
4. 計分／幾何缺口：凍結特徵之上的讀出即可處理；若要用標籤，就變成合成異常監督，不再是 normal-only。
5. 跨層殘差（非線性版本）：CLP-1 已關閉線性版；非線性版需要先通過「勝過零訓練置中 Final」的同一關，而沒有任何證據顯示非線性能跨過去（CLP-0／CLP-1 的 R² 0.75–0.84 已是線性可解碼）。

**Training Necessity Decision：事前 `INSUFFICIENT_EVIDENCE`；依任務書規則判 `TRAINING_NOT_JUSTIFIED`。**
事後描述最接近 `SCORING_OR_GEOMETRY_BOTTLENECK`（加上短事件上數值方法不輸），但這是 POST-HOC，不作為事前判定。
