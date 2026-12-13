# Stage 4 獨立反方審查 R2：原主要假說未獲支持，OEWK 的排序增益值得保留

## 摘要

- 【嚴重】【事實】從逐序列 CSV 重算，唯一達標的是次要 **H3**（INCART PCW-k3 − MatrixProfile **+.177 [.063,.318]**）。主要 **H1** **−.043 [−.128,+.039]** 未達；H2、H4、H6、H7、H8 都未達。H5 是描述項。
- 【嚴重】【事實】INCART 75→25→12 筆，32→17→10 病患；50 筆只因前 60 秒含正標註被排除。剩餘記錄測試段正點比例中位 **1.18%**，12 筆中只有 6 筆達 E15 的 ≥3 事件門檻。「未在此子集確認增益」成立；「對所有重複 ECG 異常無效」不成立。
- 【中】【事實】INCART 原始 OEWK 對 FIXED 的 VUS-PR 較高；同 readout 為 P-only **+.186 [.054,.364]**、LMP **+.181 [.037,.377]**，各 10/10 病患。幅度受兩名病患影響，FAR 卻上升；應稱外部子集的描述性排序重現。
- 【中】【事實】MCM 的 PCW-k3、PCW-x30 都低於 raw-k3 的登記門檻；同 x30 比 raw-x30 也低 **−.082 [−.141,−.024]**。兩條局部相似警示已被無正例規則排除，MCM 沒有正常前綴操作點。
- 【中】【事實】核對 131 條輸入雜湊與已解封標籤映射、1,810 個已評估分數向量；兩條原始輸入抽查重算 202 個指標皆與 CSV 一致。`CONF4_DEVIATIONS.md` 的 AB-join 缺項有誤：INCART 有此基線，但其前綴自我匹配使操作點失真。
- 【嚴重】【推論】投稿定位應是**帶預登記外部檢驗的離線 ViT4TS 診斷**。已建立的是開發 cohort 的 UCR-linked 增益與跨 cohort 的限制，尚未辨識「單一形態／重複事件」為因果分界，也未證明臨床或雲端的操作效益。

## 1. 主次判決與主要描述對照

【輕】【事實】以下路徑以 `stage4/` 為根。以 `results/confirm_v1/confirm_per_series_metrics.csv.gz` 的 `whole_series / VUS-PR` 配對，同紀錄作差、同病患或 domain 內等權、再等權抽組 10,000 次（`default_rng(202712070001)`，雙側 95% percentile）；無混用整段、裁切或不同 readout。重算 **638** 個匯出 contrast，630 個有資料，最大絕對差 **1.39e−16**；其餘 8 個是 MCM 在四個排序 scope/metric 下、兩個候選對不適用的 `train_AB_join`，皆 `n_units=0`。來源：`results/confirm_v1/confirm_contrasts.csv`、`confirm_hypotheses.json`、`agents/S4_MAIN/s4_confirm_eval.py:47–57,115–146`。

| 分級 | 假說 | 資料（紀錄／組） | 組均值：候選 vs 對照 | Δ [95% CI]；正／負組 | 登記判決 |
|---|---|---|---|---|---|
| 【嚴重】【事實】 | **H1（唯一主要）** PCW-k3 − raw-k3 | INCART 12／10 | .2375 vs .2801 | **−.0426 [−.1276,+.0393]**；4／6 | **未達** |
| 【中】【事實】 | H2 PCW-k3 − FIXED-LMP | INCART 12／10 | .2375 vs .1177 | +.1198 [−.0259,+.2903]；7／3 | 未達 |
| 【中】【事實】 | H3 PCW-k3 − MatrixProfile | INCART 12／10 | .2375 vs .0605 | **+.1770 [+.0630,+.3181]**；9／1 | **達標，次要、未校正** |
| 【中】【事實】 | H4 PCW-k3 − raw-k3 | MCM 50／8 | .4551 vs .5326 | −.0775 [−.1243,−.0284]；2／6 | 未達點估計 ≥−.02 |
| 【中】【事實】 | H5 強基線、幾何消融、操作點 | INCART 12／10 | 見下表與 §3 | — | 不判定 |
| 【中】【事實】 | H6 PCW-x30 − raw-k3 | INCART 12／10 | .3469 vs .2801 | +.0668 [**−.00117**,+.1460]；6／4 | 未達 |
| 【中】【事實】 | H7 PCW-x30 − PCW-k3 | INCART 12／10 | .3469 vs .2375 | +.1094 [−.0377,+.2727]；6／4 | 未達 |
| 【中】【事實】 | H8 PCW-x30 − raw-k3 | MCM 50／8 | .4798 vs .5326 | −.0528 [−.1016,−.0018]；2／6 | 未達點估計 ≥−.02 |

【中】【事實】表格對比皆為 P-only，`FIXED-LMP` 是明示例外。判準源自 `PREREG_S4.md:34–50`、`PREREG_S4_A1.md:17–29`；未使用 x05/x10 或 test-only 替換。H6 下界接近零但仍為負；保留正向點估計與不確定性，不能改判。H4/H8 本來不是以 CI 作非劣檢定，尤其 H8 的 CI 仍含 −.02 以上的值，不能把兩項一概寫成「統計證實低於非劣界」。

| 分級 | 主要描述對比（整段 VUS-PR；組級配對） | INCART（12／10） | MCM（50／8） |
|---|---|---|---|
| 【中】【事實】 | raw-k3 P-only − FIXED LMP（日誌） | +.162 [.029,.339]，10／0 | −.004 [−.108,.098]，4／4 |
| 【中】【事實】 | **同 readout**：raw-k3 − FIXED，P-only／LMP | +.186 [.054,.364]／+.181 [.037,.377]，皆 10／0 | −.066 [−.252,.091]／−.012 [−.118,.100] |
| 【中】【事實】 | raw-k3 − MatrixProfile | +.220 [.082,.384] | +.371 [.203,.534] |
| 【中】【事實】 | raw-x30 − raw-k3（H9） | +.037 [−.033,.124] | +.029 [−.012,.088] |
| 【中】【事實】 | **PCW-x30 − raw-x30**（同稀有度的幾何對照） | +.030 [−.001,.069] | **−.082 [−.141,−.024]** |
| 【中】【事實】 | `(PCW-x30 − PCW-k3) − (raw-x30 − raw-k3)` | +.073 [−.021,.169] | −.004 [−.063,.036] |
| 【中】【事實】 | PCW-k3 − PC-only；PCW-k3 − W-only | −.106 [−.199,−.019]；+.003 [−.017,.022] | +.258 [.117,.406]；−.040 [−.066,−.011] |
| 【中】【事實】 | PCW-k3 P-only − PCW-k3 LMP（H5） | +.006 [−.019,.031] | +.015 [−.017,.042] |
| 【中】【事實】 | PCW-k3 − Sub-PCA／POLY／IForest／多尺度 discord（H5） | +.088 [−.128,.309]／−.030 [−.245,.177]／+.107 [−.094,.317]／+.141 [.023,.277] | — |
| 【中】【事實】 | PCW-x30 − Sub-PCA／MatrixProfile（H9） | +.197 [.017,.417]／+.286 [.101,.495] | +.009 [−.116,.137]／+.318 [.155,.463] |
| 【中】【事實】 | PCW-x30 − `NUM_knn1_m4`（H9） | +.267 [.091,.471] | −.179 [−.349,.050]，1／7；NUM 點估計第一 .659 |

- 【中】【事實】來源為同一逐序列 CSV；`MAIN_LOG.md:174–179` 所列 VUS/操作點數字重現。INCART test-only 下 H1 對比仍 −.048 [−.138,.039]、H6 +.059 [−.005,.132]；AUC-PR 則 −.051 [−.121,.017]、+.057 [−.038,.163]。MCM whole/test 的 VUS-PR 與 AUC-PR 各自逐列相同（`train_end=0`），不能作第二份複驗。MCM x30 在 PCW 內比 k3 +.025 [.011,.037]，但相對 raw-x30 仍為負；AUC-PR 也顯示 PCW-k3 和 PCW-x30 相對 raw-k3 分別 −.114 [−.178,−.058] 與 −.072 [−.104,−.040]。VUS 的交互未重現 E15；AUC-PR 上 MCM 的描述性交互 +.056 [.016,.114]，反映相對斜率而非絕對收益，不當新主判準。
- 【中】【推論】H3 說明該 **PCW 管線**勝過指定 MP，無法歸因於 PCW；不用 PCW 的 raw-k3 對 MP 的點差更大，PC-only 的 INCART 點估計還高於 PCW-k3（.343 vs .238）。最佳點估計會隨 readout/指標變動（INCART 整段 VUS 為 PCW-x30 LMP .355，test-only VUS 則為 raw-x10 LMP .382），不得改選主臂或概括 SOTA。

## 2. 評估器、資料流及時序

- 【中】【事實】**鍵、對齊與單位已正向驗證。** `s4_confirm_eval.py:23–44,69–104` 使用 `AP_k3_ovl_PCW_PONLY`、`AP_k3_ovl_PONLY`、`FIXED`、`MatrixProfile`、`AP_x30_ovl_PCW_PONLY`，與 manifest/readout 及登記一致。唯讀遠端核對 131 筆 manifest ↔ status 一對一、全數輸入檔 SHA-256 與 canonical raw hash 相符；INCART 75 筆 record/patient/cut 一致、25 份「可解封」二元遮罩長度正確且前綴全零；MCM 解封 60 份 label、56 份進 runner，這 56 筆逐一比對 source/value 檔 crosswalk、series ID、domain、長度與二元標註。62 筆正例上的 GPU 與 CPU 產物 metadata 皆對應正確輸入 hash/ID；22 個 ViT 鍵與 manifest 相符、和基線鍵不重疊，1,810 個分數向量皆長度正確、有限。以已存 `I03` 和 `app1-01` 分數涵蓋主臂、FIXED、MP、可用時 AB-join，使用原遠端 `evaluate_one` CPU 抽查 **202/202 指標一致**（絕對容差 1e−12，NaN 對 NaN）。不曾重跑 encoder 或探視未釋出的 50 筆標註。來源：`agents/S4_DATA/unseal_incart_labels.py:87–149,186–239`、`unseal_mcm_labels.py:159–167,193–263`、`harness/s4_confirm_run.py:140–263`；遠端 `confirm_run_manifest_merged.json`（SHA-256 `1f72f1f55b0487e0c1180d2309d0f393addfbe5d1cbcfa2f24bb26b42e94e130`）與 `unsealed/eligible_records.csv`、`unsealed_mcm/mcm_domain_map.csv`。
- 【中】【事實】**版本有小落差，主結果不受影響。** 本機、`9d51c05`、遠端執行版 `s4_confirm_eval.py` 同 SHA-256 `06356baf617c8ff5460e5df2dced2948096bdbe5bd6fef23e9b6fbdb9cd08d4a`。遠端 `s4_metrics.py` `506ea696…525ede5` 與本機 `f2665ca1…bc40f` 不同，實際 diff 只有未走的 CLI `load_scores` 路徑與 UCR top-1 條件，兩 cohort 的評估核心相同。MCM evaluator 的 pandas 浮點讀取與 runner 的 `float()` 有 10/56 筆 bitwise 差，但逐筆重算沒有 `find_length_rank` 改變。四個本機確認產物都對應遠端 `S4_MAIN/confirm_eval_v1/` 同檔 SHA-256。可補記實際執行的 evaluator **及** import 的 harness hash、TSB-AD 1.5 及執行參數，而非把 runner bundle hash 混為 evaluator hash。來源：遠端 `S4_BENCH/code/harness/s4_metrics.py`、`S4_MAIN/unseal/s4_confirm_eval.py`、`harness/s4_metrics.py:45–55,85–133`。
- 【中】【事實】**缺值沒有改變任何 H 判定。** 27,510 列、方法/記錄/指標/scope 鍵無重複；全段與 test-only VUS-PR/AUC-PR 沒有缺值，沒有 `not_scored`、`mcm_label_missing`、`length_mismatch` 或 `official_error` 列。Whole-series `Affiliation-F` 部分無定義（INCART 24/360、MCM 562/1450 缺），不在登記判準。MCM 無前綴，操作點全 NA（四種欄各 1,450 列），不能把 `get_metrics` 的全段 `mean + 3σ` 衍生 F1 當正常前綴校準。評估器本身只做長度、有限值和 paired dropna，未硬性 fail closed 核對所有 arm、hash 和對照共同樣本，亦以 pivot 平均重複鍵；本輪已另作上述檢查，沒有實際少配對。來源：`harness/s4_metrics.py:93–128,135–163`、`s4_confirm_eval.py:33–57,75–108,116–128`、逐序列與 status CSV。
- 【中】【事實】**時序／freeze 欄需如實分開。** `9d51c05` 為 12/07 00:02:43 UTC，遠端兩份解封輸出 `input_sha256.json` mtime 為 00:02:48/49 UTC，四結果在 00:47–00:48 UTC；解封腳本 hash 與 repo 相符。確認 shards 的 machine manifest `freeze.commit=null, push_confirmed=false, execution_authorization=owner_directed_pre_freeze`，未在執行器中綁 commit；`485bf77` 仍早於這次 scoring，A1 在含 x 臂啟動後、標註解封前。merged manifest 的 consistency 欄留 `pending`，但旁檔 `prereg_consistency_check.json` 實為 **3 筆 × 3 個預登記 score keys**（PCW-k3 P-only、raw-k3 P-only、FIXED），均逐點差 0；支持所查臂，不代表 131 筆所有臂一律已驗 parity。`CONF4_DEVIATIONS.md:6–8` 宜加 manifest 凍結欄和測試覆蓋範圍，不須變更 H 判定。來源：兩份遠端 runner manifest、遠端 consistency JSON、Git `485bf77`、`a7b7908`、`9d51c05`、`PREREG_S4.md:3,52–57`。
- 【中】【事實】**D7 的 AB-join「缺項」與產物矛盾。** INCART `train_AB_join` 12/12 的 VUS .258，test-only .248；MCM 因無 train prefix 本來不適用。KShapeAD 確實未執行，而且它未列入最終 `PREREG_S4.md:21`，是離強基線完整度的差距，並非 H3 少了既定方法。`harness/s4_confirm_run.py:38–41,506–528` 與 `harness/s4_baselines.py:175–192,259–263` 解釋該鍵；遠端 AB 產物對應既有 CPU baseline，逐序列 CSV 有完整 12 筆。來源：`CONF4_DEVIATIONS.md:11`、逐序列 CSV／遠端 baseline `.npz`。
- 【中】【事實】MCM 四條 label-free 排除為 3 非有限、1 不足 240 點；56→50 因 6 條零正例，9→8 domain 是 `service-unavailable` 完全無正例。`purchase-01`、`unavail-01` 確為 `no_positive_label`，D5 對本比較成立；這不證明所有 KPI 來源獨立。`app1-01`（358 點、7 標註區間）只有 2 個重疊視窗；OEWK 全臂都沒有合法參照，常數分數卻得到 VUS .325。排除它的**事後敏感度**（49 條、8 domain）H4 −.079 [−.126,−.030]、H8 −.053 [−.102,−.002]，不改判。依序各拿掉一個 domain 後，H4 點差仍在 [−.092,−.064]、H8 [−.071,−.038]，均低於 −.02；不靠最大 22 條 domain 單獨決定。來源：`confirm_series_status.csv:77,92,132`、逐序列 CSV、遠端 manifest `excluded_series`、`CONF4_DEVIATIONS.md:9–10`。

## 3. INCART 選樣、樣本量與操作點

- 【嚴重】【事實】**排除改變評估對象，不只是降低檢定力。** 全 75 筆／32 病患：50 筆 `positive_train_prefix`（沒有 `conversion_fail_closed`），這 50 筆來自 24 位病患，其中 **15 位病患所有記錄**均因此排除；25 筆／17 位通過前綴篩選，其後 13 筆前 300 秒全無正標籤，最後 12 筆／10 位（僅 16% 紀錄、31% 病患）。12 筆中有兩位病患各 2 筆，不能算 12 個獨立單位。正類定義為 AAMI S/V/F/Q 的拍間中點區間，非原生點異常、亦非所有異常心律；因以區間相交判定，界線附近也可能觸及前綴。來源：已解封 `eligible_records.csv` 與 manifest、`confirm_series_status.csv`、`agents/S4_DATA/confirm_incart_protocol_v1.md:44–78`、`seal_incart_labels_v1.py:71–105,124–142`。
- 【嚴重】【推論】篩掉首分鐘有異常者，必然移除一大批早發記錄，可能偏向晚發、較低負荷、事件型態或疾病組成不同的病患；將無正例剔除也改變 ranking estimand，無法測無事件記錄的假警報。留下的 12 筆整段正點占比中位 **0.943%**（測試段 **1.179%**，範圍 **0.371%–23.645%**）；9/12 整段低於 2%，事件數中位 3、範圍 1–61，3 筆只有一段、3 筆兩段、6 筆 ≥3 段。這些是**正點時間比例與相鄰標註合併的區間數**，無法直接換算成異常拍比例、同形態重複數或被排除者後 240 秒的負荷。後者未在已釋出檔案中，不能證明樣本間負荷差的幅度或 PCW 偏差方向。事後診斷：整段 H1 差在 ≥3 段的 6 病患 −.117 [−.202,−.040]、只有一段的 3 病患 +.024 [−.042,.098]，但人少、未登記、病患可跨事件數層，不是效果調節驗證，也不能用來重設 H1。來源：同 status／逐序列 CSV、`PREREG_S4.md:25–38`。
- 【中】【事實】10 病患 bootstrap 的 10,000 次抽樣不增加獨立資訊；H1 的區間容許小正值及明顯損害，且這個條件樣本未呈現 UCR 那樣的正幅度。逐一去病患，H1 點差 −.069 至 −.014，全仍未達；H6 下界則有 3/10 種移除會變正，正式全樣本仍不得改判。raw-k3 P-only − FIXED LMP 的病患差中位 **+.041**，兩個較大病患（+.778、+.535）合計約佔正差總和 81%；去兩者後仍 **+.039 [.016,.064]、8/8**。H3 去兩者後 **+.089 [.032,.163]、7/8**，並未只靠兩人過關，但增益幅度縮小。來源：逐序列 CSV、同 seed bootstrap 敏感度。

| 分級 | INCART 99.5% 前綴門檻；組平均 | 事件召回 ±8 點 | 正常點 FAR | 假警報 episodes／千點 |
|---|---|---:|---:|---:|
| 【中】【事實】 | FIXED（LMP） | .543 | .012 | .698 |
| 【中】【事實】 | raw-k3（P-only） | .699 | .046 | .803 |
| 【中】【事實】 | PCW-k3（P-only） | .541 | .037 | .753 |
| 【中】【事實】 | raw-x30（P-only） | .644 | .050 | .823 |
| 【中】【事實】 | PCW-x30（P-only） | .764 | .067 | .671 |

- 【中】【事實】該操作點的 raw-k3 − FIXED LMP：召回 +.156 [−.118,.446]、FAR **+.034 [.011,.061]**；同 LMP 照樣 +.044 [.017,.077] FAR。PCW-k3 vs raw-k3：召回 **−.158 [−.313,−.023]**（0 正／4 負／6 平），同時 FAR −.009 [−.019,−.001]。PCW-x30 vs raw-k3：召回 +.065 [0,.148]（3 正／0 負／7 平）、FAR **+.020 [.004,.041]**、假 episodes −.131 [−.276,+.016]。一次長報警容許同時增加 FAR、減少 episodes；含真事件的整段 episode 不計為假，故不能只引後一數字證明較低負擔。完整 Offline `Own`／記憶／PCW 擬合仍含整段；這是**全序列分數的前綴校準診斷**，不是因果或公允匹配 FAR 的比較。來源：`harness/s4_metrics.py:135–159`、逐序列 CSV、R1 §4。
- 【中】【推論】AB-join 的**排序**可另列，**操作點**不能當公平對照。它以 `T_A=整段, T_B=正常前綴, ignore_trivial=False`，使校準區內的 subsequence 查到自身，而真正測試區無此捷徑；視窗尺度又取全段。12 筆該臂事件召回 .998、FAR **.890**、假 episodes .274；`I03` 門檻 \(3.90\times10^{-6}\)、FAR .999 但假 episodes 0，清楚展示近乎常報警跨真事件如何失真。建議排序保留，操作點標明此前綴自我匹配缺陷；未來以獨立正常校準窗或排除重疊式 cross-fit 修正，原結果不覆蓋。來源：`harness/s4_baselines.py:175–192,212–215`、`harness/s4_metrics.py:135–159`、逐序列 CSV。

## 4. 判讀與論文定位

- 【嚴重】【推論】`MAIN_LOG.md:180` 的方向誠實，但語意仍需收緊。建議寫：「在短於或等於 40,000 點的 **UCR-linked 開發 cohort**，PCW-k3 相對同 readout 的 OEWK 改善排序；在**限定正常前綴、有後段正例的 INCART lead II 子集**，未確認同一增益；在 **MCM 有標註異常的 KPI 子集**，兩個 PCW 臂低於登記容許點差。」不能把第一句替換成「已驗證單一自然形態異常增益」、第二句寫成「證實所有重複 ECG 異常受害」、第三句寫成「證明是 KPI 尖峰造成」。MCM 50 條中 43 條多區間、33 條 ≥3，CSV 不辨識尖峰形態；INCART 擇樣也不等 E15 多事件子集。適用性假說與樣本來源、長度/取樣率、事件長度、正常前綴選樣、lab/正式契約都未分離。來源：R1 §1–5、`data_manifests/provenance_v1.csv:44–46`、`confirm_series_status.csv`、上表。
- 【中】【推論】「OEWK 相對 FIXED 在 INCART 重現（描述性）」是可保留的**排序對照**，同 readout 及 test-only 均同方向，也不由單一病患決定；將「獨立重現」改成「在新外部 INCART 子集觀察到同方向」，說清楚病患與所有 DEV 互斥未證實、這不是 H2（H2 的候選是 PCW），並列 FAR 代價。MCM 沒有可比的 OEWK 優勢。發布稿仍應以 R1 修正清單實際移除草稿 :5、:16–21、:94、:171、:177 等舊敘述，不應只在日誌末尾加更正。來源：`STAGE4_REPORT.md` 上列行、`MAIN_LOG.md:160–180`、`CONF4_DEVIATIONS.md:8`、R2 §1、§3。
- 【中】【事實】R2 期間 E14b 已有完整 76 條／18 組 CSV。兩個 seed 的 random token-path raw/PCW 組均值 **.131/.122**、**.128/.125**，相對 CLIP+PCW .658，差（CLIP−random）為 **+.536 [.419,.645]**、**+.533 [.422,.635]**（DEV bootstrap 種子 0、各 18/18 正）。重設腳本同時呼叫 attention 私有重設法、按版本與 seed 隔離 cache；兩份檢核中僅 token 路徑以外的 `proj` 保持原非恆定值。因此可報「同架構這兩個隨機 token 對照明顯較弱」，仍不能報「預訓練或 CLIP 對所有表示必要」或由此證實光譜機制。來源：`agents/S4_MAIN/e14b_randvit.csv`、`e14b_randvit.py:29–72`、`e14b_reset_check_20271207060{1,2}.json`。S4_BLINDV 在 R2 期間亦已有官方表，三臂對 OEWK-LMP 的組級 CI 均含 0，並非都點估計落敗（RP +.007 [−.061,.073]；`agents/S4_BLINDV/out/results/paired_group_bootstrap.csv:2–4`）。
- 【中】【推論】**可主張：** 在指定離線 transductive 契約，現成 token 幾何與近鄰統計能大幅改變同一架構的排序；UCR-linked 的來源組配對改善在官方同 ID 與去 PROTO 組敏感度仍見；E15 的傷害與正交互是開發證據，MCM 顯示同稀有度下仍有 PCW 代價；INCART 顯示 raw OEWK 的限定排序優勢以及 PCW 主假說未獲支持。可把預登記負結果、點 FAR 與 episodes 分歧當成實證貢獻。來源：R1 §1–4、R2 §1–3。
- 【嚴重】【推論】**不可主張：** 創新白化/位置去偏或 30% 稀有度算子（MuSc/RareCLIP、ACR 與幾何先例見 R1 §6）；普遍改良、跨域 SOTA、PCW-x30 已確認／無害、病患獨立性已驗證、線上或臨床效益、幾何機制或事件類型的因果分界、配對依賴與 provenance 未解的 DEV 或 Yahoo-curated 結果可代表所有真實/合成資料。最可能拒稿理由是**已知算子的改編，主要外部假說失敗，卻用小而選擇性的正結果替代**。可投稿的主線是 *When token geometry and neighbor aggregation matter in offline visual TSAD*，以 R1/R2 雙輪、來源組別、強對照和明確失效邊界撐住。來源：`PREREG_S4.md`、A1、`reviews/S4_REVIEW_R1.md`、本輪判決。

## 5. 最值得做的下一個實驗

【嚴重】【推論】做**一個真正來源保留、事前分層的外部真實形態重驗**，優先驗證論文剩下的核心正主張。由資料方先凍結一個病患／來源可證互斥、含單次形態偏差與重複形態偏差的自然時序 cohort；由盲於分數的標註人員依預寫的波形／事件定義分層，單次形態為唯一主要層。盡量在同一來源與固定長度／取樣率內比較兩層，降低 UCR 對 INCART 的 cohort 混淆。**排序納入所有有正例的預選記錄，不以首分鐘正常為入選條件**；正常校準段另找、不用來篩除排序評估，沒有獨立正常段者保留排序、操作點另列。凍結同 encode/readout 的 raw-k3／PCW-k3／raw-x30／PCW-x30 及 W、PC、FIXED、MP、多尺度 discord 和至少一個強非視覺基線；主要對比固定為單次形態層 PCW-k3−raw-k3 的官方 VUS-PR，次要才是按事件負荷的差異、等稀有度對比與工作點。先由資料方提供各層可用獨立組數及隱藏難例流程，按最小有意義 Δ 設計；例如本次 H1 的病患差 SD .139，若以 Δ=.05、80% power 作簡單常態近似，約需 **61 個有效獨立組**，只能作規模參考而非將 10 病患的 SD 當採樣真值。這個設計能直接判別 UCR 增益能否跨來源重現，且不挪動本輪 H1/H6 判定。依據：R1 的 holdout 污染與適用性缺口、本輪 75→12 流程及 H1 區間。
