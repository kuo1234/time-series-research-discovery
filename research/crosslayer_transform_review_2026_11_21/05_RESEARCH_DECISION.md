# 05 — RESEARCH_DECISION：最終決策與排序

日期：2026-11-21。依據：01（既有證據）、02（文獻，兩位子代理獨立核實）、03（候選分析）、04（對抗審查）、`clp0/CLP0_RESULT.md`（本次一次性診斷）。

## 0. 一句話結論

**`RECOMMEND_PIVOT`：停止「以跨層轉換建立新異常偵測模型」這條方向。** A/B 的機制已被 L2BT（IEEE Access 2025）與 FATE（arXiv 2611.08140）涵蓋，而且 CLP-0 在對 A 有利的合成 fixture 上也沒有短事件增量。C/D 則沒有可辨識的機制。
可以保留的是一個**分析型**問題：凍結 CLIP 中，局部資訊在跨層後仍大致可解碼（CLP-0：R²(F→B6)=0.84），為何沒有轉成異常可分性？這個問題可以併入 E-READ／E-CAUSE 帳目，寫成論文的分析章。

## 1. 各候選判定

| 候選 | 判定 | 決定性證據 | 若要推翻需要什麼 |
|---|---|---|---|
| A 跨層條件殘差 | **`PRIOR_ART_SUBSUMED`**（方法）；**`MECHANISM_NOT_IDENTIFIABLE`**（CLP-0，1–4 點事件） | L2BT 後向 student 12→8、FATE backward-only 只比全集低 0.28pp；CLP-0 D3：w=1/4 AUROC 增量 +0.018／+0.014、AP −0.055／−0.078；置中單層 Fc 更強 | CLP-1 在**非 Yahoo** 族群上勝過所有零訓練對照 +0.02 以上 |
| B Shared／Private | **`PRIOR_ART_SUBSUMED`** | 線性時與 A 代數同型（U − WV ＝ Ridge 殘差）；同層幾何變換已在 M-G1／Paper11-C 測過 | 一個非線性、且能證明不等於 A 的分解，外加容量配對勝出 |
| C KAN | **`NO_GO`** | 前置閘門（殘差有效、需要非線性）都未通過；Ridge 已有 R² 0.84；KAN vs MLP 的公平比較對 KAN 不利 | 先有 A 的正結果，且 MLP 殘差顯著優於 Ridge |
| D CfC／LNN | **`NO_GO`** | 15 步等距無連續時間理由；token 層遮蔽必然洩漏；欄內點資訊已被 patch 跨度稀釋（E-CAUSE） | 一個「欄邊際正常、欄順序異常」的事件類型，先在數值 GRU 上證明視覺特徵有額外價值 |
| 整條跨層優化方向 | **`RECOMMEND_PIVOT`** | 見 §2 第 6 題 | — |

## 2. 任務書七個問題

**1. 四個候選中，哪個最有研究價值？**
A，但只作為**分析工具**，不作為方法。它是唯一有可量測機制假說（條件殘差 = 去除可解釋的正常變異）的候選，而它的量測方法（可解碼性 R²、oracle SNR 富集、可部署可分性）正好能把 RQ1 的 (d) 幾何與 (e) 資訊遺失分開。

**2. 哪個最可能被簡單 Baseline 取代？**
B。線性 B 就是 A 的 Ridge 殘差；在 CLP-0 中，它（＝R）在短事件上未超過同層容量配對的 PCA 殘差 +0.02，而且被「單層＋逐位置置中」（Fc）超過。其次是 C（被 MLP 取代）與 D（被數值 GRU／數值 kNN 取代；E-CAUSE 中數值 kNN 在 14 類中 13 類勝過或不輸）。

**3. 哪個最有可能產生可辯護的論文貢獻？**
沒有一個能產生**方法**貢獻。可辯護的是 A 衍生的**分析**貢獻：「在渲染時序上，凍結 CLIP 的局部資訊在跨層後大致仍可線性解碼，但沒有轉成可部署的異常可分性；瓶頸在 patch 時間跨度（E-CAUSE）與距離幾何（M-G1、CLP-0 Fc），不在層間資訊遺失。」這需要把 CLP-0 擴到真實資料（CLP-1）才能寫成完整一章。

**4. 是否真的有理由使用 KAN？** **沒有。** 線性映射已解釋 84% 的層間變異；G1A 中 MLP 已接近 relation-only 上限；文獻中 KAN 在高維、等參數比較下不優於 MLP，且更慢、更多參數。KAN 的可解釋性在 896×896 的映射上沒有可驗證的價值。

**5. 是否真的有理由使用 CfC／LNN？** **沒有。** 15 個等距欄不是連續時間或不規則取樣問題；CfC 論文自己的等距實驗與 GRU 無差異；而且真正的障礙（token 層遮蔽洩漏、欄內點資訊稀釋）與選哪種 RNN 無關。

**6. 如果都不值得，是否應停止這條跨層優化方向？**
**是——停止「跨層方法」，保留「跨層分析」。** 理由：
* 已測的 ViT4TS 內部新方法全部 NO-GO：G1A、G2、PPM／PXE、CPD、#79 router、E-LAYER 替換、末段注意力手術、讀出算子、邊框。
* 唯一穩定的增量仍是 OEWK（+0.068）與 P 尺度／B6 視角的範圍限定結果（E-READ），兩者都不需要跨層模型。
* 短事件被數值方法支配（E-READ TARGET DIFF 0.803 vs 最佳 CLIP 0.533），而 ViT4TS 有價值的長／情境事件族群（SMD、NAB、NASA）正是跨層／局部視角受損的地方（GUARD −0.066）。

**7. 若只允許做一個最小實驗，你會選哪一個？為什麼？**
**CLP-1：真實已暴露資料上的跨層可解碼性與殘差可分性帳目（終止測試）。** 理由：
* 它是唯一能同時回答 RQ1（來源是幾何還是資訊遺失）、RQ2（可解碼性 vs 可分性）與 A/B 存廢的實驗。
* 只需要一次凍結 forward 加閉式 Ridge，**不訓練神經網路**。
* 預期最可能的結果是「關閉 A/B」，這個結果本身就是分析章需要的真實資料證據。
* 它**不是**方法確認，所有結果標 EXPLORATORY。
**若 Owner 不授權新的 forward，本建議改為零實驗**：直接以 CLP-0、E-READ、E-CAUSE 撰寫分析章，並在章內明寫「真實資料可解碼性未量測」。

## 3. CLP-1 設計草案（未封存、未執行；需 Owner 決定）

| 項目 | 內容 |
|---|---|
| 資料 | E-READ **DEV 半部**（249 條，245 條有標籤；已暴露）；**HOLD 不開**；不取新來源；保留種子不動 |
| 編碼 | 每個 DEV 窗口一次掛 hook 的 frozen forward，取 B6（shared-LN）與 Final；約 12k 張影像（E-READ 全量 24,057 張含評分 1,752.6 s，推估 forward ≤ 15 分鐘 GB10）；token 不落地或以 float16 暫存於 kuo |
| g | 閉式 Ridge，方向**事前固定為 Final→B6**（FATE 最強方向）；**leave-one-benchmark-out** 擬合（避免同序列異常被吸收）；α 以正常重建分組 CV 選，不看標籤 |
| 臂（全部 `\|OEWK\|P\|TOP25\|MEAN`，同記憶、同讀出） | `B6`、`F`、`Fc`（逐序列置中，等同 M-G 的 C 變換）、`B6c`、`R(B6\|F)`（A＝線性 B 的 private）、`Shared = W·F`（B 的 shared）、`PCA_res(B6)`（k 依 R² 配對）、`RP(B6)`（同維隨機正交投影）、`Concat[B6,F]`、`R_layer_shuffle`（F 取同序列另一窗口）、`R_pos_shuffle`（F 的位置打亂） |
| 既有對照（不重算） | 現行 `FINAL\|OEWK\|LMP`、`DUAL_MAX`、DIFF、Chronos（E-READ 已存向量）；數值 kNN 若無現成向量則以 CPU 補算（m=16、60） |
| 可解碼性帳目 | 逐 benchmark 的 R²(F→B6)、R²(B6→F)、殘差能量；與可分性（下列主指標）並列 |
| 主要 estimand（事前） | **非 Yahoo 族群**（NAB×5、MSL、SMAP；Yahoo 不作目標，理由見 04 Q6）的等權 ΔVUS-PR：`R(B6|F)` − max(`B6`, `Fc`, `PCA_res`, `DUAL_MAX`)；序列 bootstrap 與 benchmark-level 兩種 CI 並列 |
| 次要 | Yahoo A1–A4 不劣（> −0.02）；point AP；±8 容忍 AP；R vs `R_layer_shuffle`／`R_pos_shuffle` |
| 判定 | **GO（僅限分析章寫成「殘差有範圍限定的可分性增量」）**：主要 estimand 兩種 CI 下界皆 > +0.02，且 shuffle 對照崩潰、Yahoo 不劣。否則 **`CROSSLAYER_RESIDUAL_CLOSED`**，A/B/C 不再提案 |
| 永不允許 | 以結果改方向、α 格、k、尺度；開 HOLD；稱任何結果為 confirm |
| 成本 | 一次 forward（GPU ≤ 15 分鐘，推估）＋ CPU Ridge 與 kNN（11 臂 × 249 條，推估 < 1 小時） |
| 需要的授權 | 在已暴露資料上重新 frozen forward（任務書未預先授權「重跑 CLIP Benchmark」；本設計只用 DEV 半部、不訓練） |

## 4. 若要寫論文：建議的章節位置

| 章節 | 內容 | 證據 |
|---|---|---|
| 方法 | OEWK（標準成分組合；R0＋R2 拆解） | PR #68 |
| 分析一：局部資訊在哪裡流失 | 深度 × 尺度 × 讀出 × 記憶的因子帳目；末段注意力、讀出、邊框的負結果 | E-READ、E-FRAME |
| 分析二：點異常的主瓶頸是 patch 時間跨度 | 受控因子歸因；數值方法的支配範圍 | E-CAUSE |
| 分析三：跨層可解碼性 ≠ 異常可分性 | R² 高、oracle SNR 富集，但可部署分數無增量；置中幾何的角色；與 L2BT/FATE 的關係 | CLP-0（＋CLP-1 若授權） |
| 負結果附錄 | G1A、G2、#79 F0、PPM、CPD、E-LAYER | 各 PR |

## 5. 需要 Owner 決定的事

1. **是否接受 `RECOMMEND_PIVOT`**：不再開跨層新模型（含 KAN、CfC）的 Issue。
2. **是否授權 CLP-1**：在 E-READ DEV 半部做一次 frozen forward（不訓練、不開 HOLD、不取新來源）。不授權時，以 CLP-0 寫分析章並註明限制。
3. **論文標準**：是否接受以「OEWK＋三個分析章」為主軸，而非方法層級新穎性（PR #77 已提出同一問題，仍待決定）。

## 6. 本次做了什麼、沒做什麼

* 做了：讀完 Issue #71–#75、#79、PR #68、#76–#78、#80 的本文、Reviewer 留言與主要結果檔；兩位子代理獨立核實 2024–2026 文獻；在本機 CPU 執行事前封存的 CLP-0（0 標籤、0 GPU、0 保留種子）。
* 沒做：沒有 GPU 訓練、沒有重跑任何 CLIP benchmark、沒有開新確認集、沒有修改任何封存檔、沒有合併 PR、沒有把任何候選稱為新方法。
* 偏離：kuo SSH 逾時，CLP-0 改在本機 CPU 執行（技術閘門 T1/T2 確認與 GB10 結果一致）；CLP-0 協定只在本機記錄 sha256，未在計算前推送 seal commit；AWAD／TunCLIP 只讀到摘要。

---
## 附錄（2026-11-21，CLP-1 執行後；附加，上文未改）

Owner 授權 CLP-1 後，協定先封存推送（`d58ad76`），在 kuo 執行一次（job `797a026c`）。詳見 `clp1/CLP1_RESULT.md`。

* **判定 `CROSSLAYER_RESIDUAL_CLOSED`**（C1 ✗、C2 ✓、C3 ✗）。非 Yahoo 7 組上，殘差 − 最佳零訓練對照（置中 Final）ΔVUS-PR **+0.0053**
  [−0.035, +0.049]；Yahoo 上殘差 − 原始 B6 **−0.025** [−0.041, −0.009]。
* 真實資料可解碼性：held-out benchmark R²(Final→B6) 0.75–0.84、R²(B6→Final) 0.56–0.74，與 CLP-0 一致。
* 殘差相對原始 B6 的非 Yahoo 增益（+0.108）大半來自逐序列置中（B6C − B6 +0.065；FC − F +0.053），置中在 Yahoo 則有害（−0.027／−0.031）。
* 因此 §1 的判定升級為：A ＝ `PRIOR_ART_SUBSUMED` ＋ **`CROSSLAYER_RESIDUAL_CLOSED`（真實資料）**；B 同；C、D 維持 `NO_GO`；整體維持 `RECOMMEND_PIVOT`。
* §4 的「分析三」現在有真實資料證據：跨層可解碼性高且可遷移，但可分性增量可由距離幾何（逐序列置中）解釋，且依族群反向。
