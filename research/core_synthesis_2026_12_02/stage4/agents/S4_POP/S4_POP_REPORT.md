# S4_POP：同家族外部前綴參照庫 pilot

## 摘要

- 【事實】目標是測試同 `group_family`、不同 `group_id` 的 DEV-A 前綴視窗，能否改善 ViT4TS/OEWK 自參照；預登記規則要求 `_tr_` 邊界，方法固定 layer-12 P tokens、240/60 視窗、R≤400。
- 【事實】289 個目標中 283 個有外部同家族 group；6 個按預登記規則退回 self-reference 並標記。
- 【事實】Pilot 已凍結 40 個不同 group（MULTI 外部 25、MULTI fallback 2、UCR 10、NONUCR 3），manifest SHA-256 為 `8bd84c06712ee0c9887523de2d9c332a6b530e36bb91390f0648c364b0604ccf`。
- 【事實】Label-free preflight 命中 40/40 target token cache；pilot bank 候選共 717,876 窗，依固定等距規則抽取 14,411 窗；pilot 預估最多新增 7,975 個 layer-12 forwards。
- 【事實】40/40 pilot 都完成評分；新增 token forward 共 5,853 次（CPU；含初次 SSH 中斷前已完成的 146 次），低於 25,000 配額。
- 【事實】主 gate（MULTI 且有外部 bank）VUS 差為 −0.0271，95% group-bootstrap CI [−0.0607, −0.0029]，未達 +0.020 且 CI 下界 >0 的條件；不升級全量。
- 【事實】UCR 的 `POP_PCW_k3 − PCW_k3` VUS 差為 −0.6607 [−0.8041, −0.4923]；pilot 全體 `POP_RAW_k3 − RAW_k3` 為 −0.0783 [−0.1640, +0.0046]。
- 【事實】針對 boundary parser 偏差的事後、非確認性 `_tr_`-only 修正重播後，MULTI external 主對比仍為負：−0.0264 [−0.0585, −0.0029]；升級結論不變。
- 【事實】40 條 target 中，前綴標註可稽核者 25 條乾淨、15 條含異常，共 185 個異常點；乾淨 target 且所有 sampled reference 均可證明乾淨者只有 6 組。
- 【事實】實作另接受 UCR 原始 `.txt` 檔名尾端的 train-length 欄位；這不符合預登記「`train_end` 只讀 `_tr_<n>_`」文字。共 2,952/14,411 selected bank entries（20.5%）來自此類 `.txt`，其中 UCR cohort 為 2,695/4,000。
- 【推論】本實驗只評估離線排序增量，不是 prefix-only 因果部署證據；Own 使用完整 target 序列 detrend/min-max，且主要指標沿用完整 target 的 E20 時間座標。
- 【推論】此 as-run 同家族跨組 prefix memory 沒有改善主要 MULTI 比較；UCR PCW 對照亦顯著較差。由於 `.txt` train-boundary parser 偏離預登記，這些數字不應冒充完全符合原契約的確認性 gate；現有結果不支持投入全量或主模型。
- 【假說】此負結果可能反映跨來源正常差異、弱標註 prefix 污染或 `UCR-linked-source` 家族過寬；本 pilot 不能分辨原因，也不得事後清理 bank 改寫主分析。

## 研究問題與方法

參照庫意圖僅由同家族、不同 group 的 DEV-A 序列 train-contained windows 組成；train-contained 的固定視窗必須滿足 `start + 240 ≤ train_end`。選樣、建庫及打分不讀 Label、不按異常標籤排除視窗。pool 排序後依等距索引最多取 400 個 `(series_id, window_start)`。沒有其他同家族 group 時依預登記規格退回 self-reference。

**預登記偏差（重要）：**凍結文件規定 `train_end` 只從 `_tr_<n>_` 讀取。因 DEV-A split 亦含 UCR Archive 原始 `.txt` 序列，執行程式額外把檔名尾端欄位中的 train length 用作 boundary。這是 label-free、符合該 UCR 檔案命名慣例的資料 adapter，但不是凍結文件明載的 parser；因此實際 pool 比嚴格 `_tr_`-only pool 更廣。偏差在讀標籤前加入程式、但未先增補預登記文件，故原 pilot 結果標為 **as-run exploratory**。另已完成 label-free 嚴格 pool preflight，並依事後固定的修正敏感度方案重播 11 個受影響 targets；這不是確認性分析，不改寫原始輸出，也沒有授權全量。

預先固定的主要分數是 `POP_RAW_k3`；另計 `POP_PCW_k3`（位置均值及 shrinkage ZCA λ=0.1 只由外部 bank 擬合）、`SELF_RAW_k3` 與逐點百分位排名平均 `POP_SELF_RANK_MEAN`。分歧量 `route_gap`／`route_signed` 僅作描述性診斷，不作選模。主要評估使用完整序列 VUS-PR（sw=100）及 AUC-PR，group 為 bootstrap 單位、10,000 次、seed `202712070402`。

預登記的三項配對對比為：

1. MULTI pilot：`POP_RAW_k3 − RAW_x30`（另列有外部 bank 子集）。
2. UCR pilot：`POP_PCW_k3 − PCW_k3`。
3. 全 pilot：`POP_RAW_k3 − RAW_k3`。

全量升級門檻凍結為：MULTI 且有外部參照的 pilot `POP_RAW_k3 − RAW_x30` VUS-PR 點估計至少 +0.020 且 group-bootstrap 95% CI 下界大於 0；此外，全量額外 encode 預估不得超過 25,000。未達任一條件即停止於 pilot。

## 前例與差異

- **直接 TSAD 近鄰：**ViT4TS 已使用同一序列其他視窗作 patch 參照；本實驗改問同家族、不同來源 group 的 `_tr_` prefix bank 是否提供額外增益。兩者不同在參照來源與可用資料契約，而非「首次使用 patch memory」。見 [S4_LIT_REPORT](../S4_LIT/S4_LIT_REPORT.md) 與 [ViT4TS/VLM4TS](https://arxiv.org/abs/2506.06836)。
- **視覺 AD 類比：**PatchCore 等方法用正常影像 patch memory，WinCLIP+ 使用少量正常 support，MuSc 在無標籤影像間互評；都是影像 AD 類比，不能當作 TSAD 的直接實證，也不等同本實驗的跨來源時序 prefix pool。見 [PatchCore](https://arxiv.org/abs/2106.08265)、[WinCLIP](https://arxiv.org/abs/2303.14814)、[MuSc](https://arxiv.org/abs/2401.16753)。
- **跨資料 TSAD 類比：**既有 cross-dataset TSAD 會以來源資料訓練 detector，再套用到未標註目標；這不同於凍結視覺編碼器後，將其他組 prefix token 直接作非參數 kNN bank。[Cross-dataset TSAD for Cloud Systems](https://www.usenix.org/conference/atc19/presentation/zhang-xu)。
- **前綴品質限制：**`_tr_` 是 split 邊界，不保證正常。S4_ONLINE 曾在其 59 條 MULTI 樣本中事後發現 22 條 prefix 有異常標籤；該數字只提示污染風險，不代表本 pilot 的污染率。見 [S4_ONLINE_REPORT](../S4_ONLINE/S4_ONLINE_REPORT.md)。

## Pilot 結果

下表是逐 group 等權平均；差異為左減右。CI 為 10,000 次 group bootstrap、seed `202712070402`。`RAW_x30`、`RAW_k3`、`PCW_k3` 取自同序列已保存的 E20 對照。

| Cohort／對比 | Groups | 左均值 | 右均值 | VUS-PR 差 [95% CI] | AUC-PR 差 [95% CI] |
|---|---:|---:|---:|---:|---:|
| MULTI 全部：POP_RAW_k3 − RAW_x30 | 27 | 0.797 | 0.825 | −0.0286 [−0.0600, −0.0056] | −0.0311 [−0.0627, −0.0062] |
| MULTI 有外部 bank：POP_RAW_k3 − RAW_x30（主 gate） | 25 | 0.823 | 0.850 | **−0.0271 [−0.0607, −0.0029]** | −0.0279 [−0.0606, −0.0026] |
| UCR：POP_PCW_k3 − PCW_k3 | 10 | 0.047 | 0.708 | −0.6607 [−0.8041, −0.4923] | −0.6633 [−0.8214, −0.4880] |
| Pilot 全部：POP_RAW_k3 − RAW_k3 | 40 | 0.587 | 0.665 | −0.0783 [−0.1640, +0.0046] | −0.0721 [−0.1732, +0.0222] |

### 嚴格 `_tr_`-only 修正敏感度（事後、非確認性）

將 11 個受影響 targets 換成嚴格 pool 分數，其他 29 組沿用原 pilot 分數，使用同一個 group bootstrap seed。這是 protocol-correction sensitivity，不能取代原結果或成為確認性 gate。

| 對比 | Groups | VUS-PR 差 [95% CI] | AUC-PR 差 [95% CI] |
|---|---:|---:|---:|
| MULTI 全部：POP_RAW_k3 − RAW_x30 | 27 | −0.0279 [−0.0580, −0.0056] | −0.0309 [−0.0621, −0.0062] |
| MULTI external：POP_RAW_k3 − RAW_x30 | 25 | **−0.0264 [−0.0585, −0.0029]** | −0.0277 [−0.0599, −0.0026] |
| UCR：POP_PCW_k3 − PCW_k3 | 10 | −0.6058 [−0.7790, −0.4200] | −0.5862 [−0.7665, −0.3890] |
| Pilot 全部：POP_RAW_k3 − RAW_k3 | 40 | −0.0775 [−0.1633, +0.0054] | −0.0745 [−0.1750, +0.0204] |

分層 detector VUS-PR group means：

| Stratum | Groups | POP_RAW_k3 | POP_PCW_k3 | SELF_RAW_k3 | POP_SELF_RANK_MEAN |
|---|---:|---:|---:|---:|---:|
| MULTI（含 2 fallback） | 27 | 0.797 | 0.729 | 0.768 | 0.804 |
| UCR | 10 | 0.057 | 0.047 | 0.416 | 0.126 |
| NONUCR | 3 | 0.464 | 0.459 | 0.571 | 0.479 |
| 全 pilot | 40 | 0.587 | 0.538 | 0.665 | 0.610 |

as-run 與事後嚴格 pool 修正敏感度的主對比均未達 gate；兩者點估計為負且 95% CI 上界均低於 0。因此沒有執行 `preflight_full.py`，也沒有執行 289 條全量評分。由於修正重播是在看過 as-run 結果後才定義，它只能確認結論對此 parser 偏差穩健，不能冒充預登記確認性檢定。

### 覆蓋、污染與診斷

- 40/40 target cache 命中且均有分數；MULTI 27/27（25 external、2 fallback）、UCR 10/10、NONUCR 3/3。外部 bank 共 14,411 個 selected windows；fallback 的 2 組另外使用 564 個 self-reference windows，故 run manifest 記錄的實際 reference 總數為 14,975。無外部 pool 的兩組 fallback 分數與 SELF_RAW_k3 相同。
- UCR Archive `.txt` 的數值 train-length adapter 實際影響 11 個 target bank：10 個 UCR target 各約 268–273/400 selected windows，及 1 個 MULTI `UCR-linked-source` target 的 257/400。其餘 24 個 MULTI external、3 個 NONUCR external 沒有 `.txt` reference。這是覆蓋量揭露，不是標籤導向篩選。
- 嚴格 `_tr_`-only 修正 preflight 未讀 Label 或分數：11 個受影響 targets 共 223,139 候選 windows、重新抽取 4,400 refs；每個 target 均至少有 3 refs，新增 out-of-E20 forward 上界 3,118（低於 25,000）。事後 label-free 重播 11/11 完成，CPU 7,495 秒、2,759 forwards；其餘 29 組直接沿用 as-run scores，未執行全量評分。
- target prefix 事後標註稽核：MULTI 12/27 乾淨、15/27 含異常（185 點）；UCR 10/10 乾淨；NONUCR 3/3 乾淨。抽樣／建庫／打分時沒有讀 Label，也未以標籤排除任何 reference。
- Reference prefix 事後稽核：519 個不同來源中，400 個有可用逐點標籤（312 乾淨、88 含異常，合計 957 個 prefix 異常點），119 個標籤不可稽核（包括原始 UCR `.txt`）。可稽核來源貢獻 11,459 個 bank entries，其中 1,933 個所屬視窗含異常，共 5,504 個異常點 occurrences；按來源去重後稽核 4,858 個 distinct sampled windows，其中 294 個含異常。上述只作污染揭露；前綴標籤未參與 bank 建立或評分。
- 乾淨 target 且 sampled external reference 全部有標籤、且 prefix 乾淨的敏感度子集只有 6 組，其中 MULTI 3 組：`POP_RAW_k3 − RAW_x30` 為 −0.0328 [−0.0823, −0.0036]；UCR 可稽核組為 0，因部分 UCR archive `.txt` reference 沒有可用逐點標籤，不能證明 bank 乾淨。此事後子集不取代主結果。
- Label-free `route_gap` 與 `POP_RAW_k3 − RAW_k3` VUS 差的 Spearman ρ=−0.340（n=40，描述性 p=0.032）；高 route-gap 三分位的平均 paired VUS 差為 −0.197、低三分位為 +0.003。此為診斷關聯，不作選臂、路由或因果解釋。
- Parity 檢查：外部樣本 `SELF_RAW_k3` 對 E20 `RAW_k3` 的 VUS 最大絕對差 <8×10⁻⁸、AUC-PR <8×10⁻⁷；fallback `POP_RAW_k3` 與 `SELF_RAW_k3` 完全一致。這支持讀出／對照契約對齊。

`reference_prefix_audit.csv` 保存逐來源標籤稽核；`strict_prefix_preflight.csv/json` 保存只按 `_tr_<n>_` 建 pool 的 label-free 覆蓋審計；`strict_replay_*` 保存 11 組重播及全 pilot 合成敏感度結果，不能取代 as-run pilot 結果。

## 重現與交付

- 預登記：`preregistration.md`
- 凍結名單與選樣：`pilot_manifest.csv`、`selection_metadata.json`、`select_pilot.py`
- Label-free 評分：`pop_runner.py`；label 評估器：`evaluate_pilot.py`
- 事後規則偏差修正敏感度：`strict_replay_note.md`、`strict_prefix_preflight.py`、`strict_prefix_preflight.json`、`strict_prefix_replay.py`、`evaluate_strict_replay.py`（不屬確認性預登記分析）
- 若 pilot 達門檻，先執行 `preflight_full.py` 盤點 289 條全量 cache／forward 配額，再依預登記規則決定是否啟動全量。
- Label-free preflight：`preflight_coverage.csv`、`preflight_coverage.json`
- 歷史對照：`../S4_MAIN/e20_all.csv`；DEV-A split：`../S4_DATA/dev_split_v1.csv`
- 原 pilot 環境：CPU、Python 3.12.3、NumPy 1.26.4、pandas 2.3.3、SciPy 1.16.3、PyTorch 2.13.0+cu130；run manifest 記錄 5,707 次 runner forwards。原 pilot 遠端 ledger 匯入 `local_ledger_delta.jsonl` 共 1,589 筆、5,853 CPU forwards（差額是初次 SSH 中斷前已完成的 146 次），SHA-256 `f5fa455463868078c2bd4af6368ae4ea3c73e2145f3dd534d2bad8094666d4d3`。嚴格 replay 另有 394 筆、2,759 CPU forwards，`strict_replay_ledger_delta.jsonl` SHA-256 `a02c90673e573568d265ab35eaf03147c65593a6a950c2741a6cdcfef7b6b339`；本機 Stage 4 ledger 現含 S4_POP 共 1,983 筆、8,612 CPU forwards。大型 token／逐點 NPZ 僅存遠端 `~/core2612/S4_POP/`。
