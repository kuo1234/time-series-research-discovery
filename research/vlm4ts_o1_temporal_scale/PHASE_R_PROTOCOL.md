# Phase R 協定草案：論文時期 ViT4TS 的單一精確設定重現

**狀態：`AMENDMENT_1_SEALED_FOR_RUN`（2026-10-24）。** Reviewer 在 #20 的最終判定（comment 6382455359）要求三個前提：owner 確認 Yahoo 使用權、修正 B3 並加入不做 forward 的 preflight、封存修訂後的單一設定。owner 已在對話中確認 Hugging Face 存取權已開通、已閱讀授權條款，並指示「運算請移至 kuo」。**§9 Amendment 1 與 §10 Amendment 2 優先於本檔前面任何牴觸的段落**；被取代的文字保留，以 ~~刪除線~~ 標示。封存 commit 的 SHA 會回報到 #20，任何資料讀取與模型執行都只發生在該 commit 之後。

<details><summary>v3 狀態（已被取代）</summary>

**狀態：`DRAFT_NOT_AUTHORIZED`（v3：凍結 CLI 實際生效值，並預先登記入口程式修補）。** 本檔只在 Issue #20 的 Reviewer 要求下事先凍結設定與閘門；**沒有授權**任何下載、CLIP forward 或 GPU。正式執行前須：(1) owner 另行授權；(2) 確認 Yahoo S5 使用權；(3) 把本檔與 [phase_r_config.json](phase_r_config.json) 的最終版本 push 成封存 commit，並在 #20 回報 SHA。之後才能讀資料或跑模型。

</details>

## 1. 為什麼只重現一種設定

論文文字、論文時期程式碼與 HEAD 是三種不同設定（D1–D3、D5，見 [vlm4ts_mechanism_audit.md](vlm4ts_mechanism_audit.md)）：

| 來源 | 骨幹／權重 | 窗口 | 影像 | 尺度融合 |
|---|---|---|---|---|
| 論文文字（arXiv v2） | ViT-B/16 + LAION-400M | 224 點，stride 56 | 224 px | harmonic（宣稱） |
| 論文時期 `0be0fc5`（2025-11-08） | ViT-B-16-plus-240 + `laion400m_e31` | 240 點，stride 60 | 240 px | 算術平均 /3 |
| HEAD `8ab8c16`（2026-02-13） | ViT-B-16 + `openai` | runner 240 點 | 224 px | 算術平均 /3 |

Phase R **只重現 `0be0fc5`**。理由：它是 arXiv v2 之前最後一個 commit，最可能產生論文表格；可執行；1 點 = 1 像素欄。論文文字的 224 設定不在 Phase R，之後任何比較也不能把跨設定的差異歸因於時間尺度。

## 2. 設定（完整欄位見 JSON）

- 前處理：整條序列線性 detrend，再全域 min-max 到 [0,1]。
- 繪圖：240×240 px、dpi 100、黑線 `linewidth=1`、`marker='*'`、**`markersize=0.1`（CLI 實際值，見 §2.1）**、`ylim=(0,1)`、只做 `ToTensor`。
- 模型：`ViT-B-16-plus-240` / `laion400m_e31`、patch 16、float32、無梯度。checkpoint SHA-256 在取得時記錄。
- Memory：每 patch 位置對該序列所有窗口取 median（含被評分窗口），以 universal cross-patch min cosine distance 評分。
- 尺度：48/32 px 池化，與 patch 尺度做算術平均，再雙線性上採樣。
- 聚合：每欄取前 25% 列的平均，重疊窗口平均，`align_anomaly_vector` 對齊。
- 閾值：EWMA（span = max(1, ⌊0.01T⌋)）後取 mean + z(1−α)·std，α ∈ {0.1, 0.01, 0.001}，padding 0。
- DataLoader：`batch_size=20, shuffle=True`，未設 seed。median 與順序無關，分數依 `window_id` 排回；理論上只剩浮點批次差異，實際差異會記錄。

### 2.1 CLI 實際生效值 vs 函式預設（v3 更正）

Phase R 的入口是 `src/preprocessing/preprocess.py --dataset_name <D>`。它的 `__main__` 呼叫 `process_dataset()` 時會**覆寫**函式預設值，所以凍結的是 CLI 實際生效的值：

| 參數 | CLI 實際值（凍結） | 函式預設 |
|---|---|---|
| `plot_params` | `('-', 1, '*', 0.1, 'black', None)`，即 markersize **0.1** | `('-', 1, '*', 2, 'black', None)`，即 markersize 2 |
| `dpi` | 100 | 100 |
| `image_size` | (240, 240) | (240, 240) |
| `use_count_as_timepoints` | True | True |
| `standardization` | True（y 範圍改為 (0,1)） | True |

v2 寫的 `markersize=2` 是函式預設，不是論文時期 CLI 的設定，**撤回**。markersize 會改變點陣化後的影像，不能視為等價。若要用 2，只能另列為「非論文時期」的比較臂，不得放進 Phase R gate。

### 2.2 入口程式的已知缺陷與預先登記的中性修補（v3 新增）

照 `0be0fc5` 文件寫的方式執行跑不起來。以下修補都不改變任何計算，在此事先登記；其他任何修改都要先 push amendment，否則判 `R_DATA_OR_LICENSE_BLOCKED`。

| 編號 | 缺陷 | 預先登記的修補 |
|---|---|---|
| B1 | `vision_inference.py` 傳 `--n_shot` 給 `vision_inference_subproc.py`，但子程序的 argparse 沒有這個參數。子程序以 argparse 錯誤結束，父程序只印出「Processing failed」就繼續，**沒有分數、也不報錯** | 從子程序命令中移除 `--n_shot <值>`（`main()` 本來就不使用 n_shot） |
| B2 | 子程序 `__main__` 傳 `semi_supervised=args.semi_supervised`，但 argparse 與 `main()` 都沒有這個參數 | 移除這個關鍵字引數 |
| B3 | 相對路徑不一致：`run_ViT4TS.sh` 先 `cd models`，父程序卻啟動 `models/vision_inference_subproc.py`；前處理與推論在不同工作目錄解析 `../results/` | ~~三個入口都以 `<checkout>/src` 為工作目錄執行，並傳入同一個結果根目錄~~（**錯誤，已由 §9.2 取代**：每個入口載入時都會 `os.chdir(os.getcwd()+'/../')`，從 `src` 啟動會落到 checkout 根目錄） |
| B4 | 所有 CLI 都讀 `<data_dir>/datasets_multivariate.csv`（資料集 → 檔案清單），repo 沒有附上 | 由 Orion `datasets.csv` 產生三個 Phase R 資料集的清單（資料準備，不改程式） |

每個修補都在私有執行目錄存成 unified diff 並記錄 SHA-256。Phase R 報告只摘要修補內容，不複製上游程式碼。另外加一條 gate 防護：**任何一條訊號沒有產生分數檔，就判 `R_DATA_OR_LICENSE_BLOCKED`**，避免 B1 那種無聲失敗被當成有效結果。

## 3. 資料與參照值

| Orion 資料集 | 訊號數 | 事件數 | 角色 | 論文 ViT4TS F1（α=0.1 / 0.01 / 0.001） | F1-max（Table 1） |
|---|---:|---:|---|---|---:|
| `YAHOOA3` | 100 | 939 | 主要：點異常 | 0.614 / 0.449 / 0.329 | 0.614 |
| `artificialWithAnomaly` | 6 | 6 | 長事件；E1b 缺口最大 | 0.260 / 0.545 / 0.286 | 0.545 |
| `realAdExchange` | 5 | 11 | 長事件 | 0.400 / 0.615 / 0.353 | 0.615 |

參照值是論文表格的 3 位小數值（[解析檔](evidence/vlm4ts_paper_f1_per_alpha_parsed.csv)）。NAB 兩個資料集只有 6 與 5 條序列，變異大，所以只當重現與 E1 檢查，不當效果證據。

## 4. 評估器

- **主要（gate 用）**：`0be0fc5` 的 `evaluation_utils.window_wise_metrics`，每個 α 跨訊號加總 TP/FP/FN（pooled），F1-max 取 α 的最大值。這與論文 Table 1 的定義一致（審計以 132 格核對）。
- **描述性（不影響 gate）**：Orion 公開入口 `contextual_confusion_matrix(weighted=False)`（`sintel-dev/Orion@10b76ac`），每個 α 跨訊號加總 tp/fp/fn。兩者的差距就是 E1 在實際預測上的大小，也用來核對 [E1b](evidence/e1_published_f1max_per_truth_bound.csv) 的上界推論。
- 另外記錄每個真實事件被幾段預測覆蓋、各段長度。

## 5. 閘門（預先固定）

- **`R_REPRODUCED`**：三個資料集**各自**滿足 |F1-max（主要評估器）− 論文 F1-max| ≤ 0.05。
- **`R_REPRO_GAP_STOP`**：有效執行下，任一資料集超過 0.05。此時停在重現，不進 G1，也不調參去追論文數字。
- **`R_DATA_OR_LICENSE_BLOCKED`**：任一情況成立即判：
  - Yahoo S5 使用權未經 owner 確認；
  - 序列或 checkpoint 取不到，或無法記錄 SHA-256；
  - 訊號數或事件數與論文 Table 4 不符；
  - 程式需要 `allowed_patches`（含 §2.2 的 B1–B4）以外的修改；
  - 任一條訊號沒有產生分數檔。
- 每個 α 的差距、Orion 計數結果與碎片統計都只作描述，不改 gate。

## 6. 資源上限（提案）

- 預估約 6,000 次影像編碼（memory pass + scoring pass）；序列長度為估計值。上限 8,000 次、牆鐘 3 小時。
- ~~單一 backend：本機 CPU。~~ 由 §9.1 改為 kuo GB10。更換 backend 須事先 push amendment。
- 0 VLM 呼叫、0 訓練、0 付費 API。
- 若獲授權，下載僅限：111 條訊號 CSV、`anomalies.csv`、上述 checkpoint，全部記錄 SHA-256。這些檔案、上游程式碼與 checkpoint 都**不提交**。

## 7. 授權前提

1. **Yahoo S5**：屬 Yahoo Webscope 授權。Orion 的公開 bucket 有提供，但不代表本專案有使用權；需 owner 確認。若不能用，`YAHOOA3` 這個主要證據來源就無法重現，依規則判 `R_DATA_OR_LICENSE_BLOCKED`，不改用他處 mirror。
2. **上游程式碼**：VLM4TS 無 LICENSE 檔（README 宣稱 MIT），只做本機研究執行，不重新散布。
3. **NAB 資料**授權：取得時另行記錄。

## 8. 這份協定不做的事

不比較時間尺度（那是 G1，另案授權，見 [G1_CONTROLLED_MATRIX.md](G1_CONTROLLED_MATRIX.md)），不跑 all-pairs memory（上游未釋出，只列「可行性待證」，不擋 Phase R），不呼叫 VLM，不碰 HEAD 或論文文字的 224 設定。

## 9. Amendment 1（2026-10-24，執行前封存）

依 #20 Reviewer 最終判定（6382455359）與 owner 在對話中的授權撰寫。這次修訂只改**執行環境、資料來源與入口程式的啟動方式**，演算法設定（§2）、評估器（§4）、閘門（§5）、參照值與容差**全部不變**。執行腳本在 [phase_r/](phase_r/)，與本檔同一個 commit 封存。

### 9.1 Backend 與環境（取代 §6 的「本機 CPU」）

- 唯一 backend：`ssh:kuo`，NVIDIA GB10，CUDA，float32，無梯度。本機 CPU **不再使用**。Phase R 的所有編碼都在同一台機器、同一個環境完成。
- Python：系統 `/usr/bin/python3` 3.12。venv 以 `--system-site-packages` 建立，沿用系統的 `torch 2.13.0+cu130` 與 `torchvision 0.28.0+cu130`（GB10／CUDA 13 只有這組 build）。
- 上游 `requirements.txt` 沒有釘版本。會影響計算的套件一律鎖在 **`0be0fc5` 日期（2025-11-08）當天或之前的最後一個 PyPI release**：`pandas 2.3.3`、`matplotlib 3.10.7`、`scipy 1.16.3`、`scikit-learn 1.7.2`、`Pillow 12.0.0`、`open_clip_torch 3.2.0`、`timm 1.0.22`；`psutil` 與 `safetensors` 不影響計算。
- 已知偏差（照實記錄，不視為修補）：
  - numpy 沿用系統的 `1.26.4`，以免破壞系統 torch 的相依；論文當時的 numpy 版本不明。
  - torch 版本比論文晚。
  - 兩者都只可能造成浮點層級的差異。
- `pip freeze` 完整存在私有執行目錄。

### 9.2 B3 更正：每個入口從自己的模組目錄啟動

v3 寫「以 `<checkout>/src` 為工作目錄」是錯的。Reviewer 指出，三個入口在載入時都會執行 `os.chdir(os.getcwd()+'/../')`（preprocess.py:15-17、vision_inference.py:7-9、evaluation.py:10-12）。正確的啟動方式：

| 入口 | 啟動目錄 | chdir 後的 cwd |
|---|---|---|
| `preprocess.py` | `src/preprocessing` | `src` |
| `vision_inference.py` | `src/models` | `src`，從這裡啟動 `models/vision_inference_subproc.py` |
| `evaluation.py` | `src/evaluation` | `src` |

這樣論文時期的預設值 `--data_dir ../data/raw/`、`--results_base_dir ../results/` 與 evaluation.py 寫死的 `../results` 都會解析到 `<checkout>/data/raw` 與 `<checkout>/results`。三個階段讀寫同一個目錄，而且**不需要改任何程式碼，也不必傳路徑參數**。

子程序命令裡的 `"python"` 由 venv 的 `bin/python` 提供，因此原本允許的「修改 python 執行檔路徑」這項修補**不會用到**。

### 9.3 新增預先登記的中性修補 B6

- **缺陷**：`vision_inference_subproc.py` 把分數存成 `<signal>_agg.npy`（`cls_name` = `base_series_id` = 檔名），evaluation.py 卻讀 `<signal>_agg_allshot.npy`。找不到檔案時只印 `missing, skipping` 就繼續，所以每條訊號都會被略過，同樣是不報錯的失敗。
- **修補**：把 evaluation.py 讀取的檔名改成 `<signal>_agg.npy`。這是單一字串替換，不改任何計算。

全部修補 = **B1、B2、B6 三處程式碼替換**，加上 B4（資料準備）。由 [phase_r/patch_upstream.py](phase_r/patch_upstream.py) 以「恰好匹配一次」的替換套用，unified diff 與 SHA-256 存在私有執行目錄。preflight 會檢查 `git diff --name-only` 恰好是這三個檔案。

### 9.4 Preflight（不建模型、不做 forward）

[phase_r/preflight.py](phase_r/preflight.py) 必須回傳 `PREFLIGHT_PASS`，才能開始 gate run（run 腳本會再跑一次）。檢查項目：

1. upstream HEAD = `0be0fc5`，只修改了已登記的三個檔案，雜湊一致。
2. 三個入口各自從模組目錄啟動時，`chdir` 都落在 `src`；子程序檔 `src/models/vision_inference_subproc.py` 存在；PATH 上的 `python` 是 venv 的 python。
3. `data_dir` 與 `results` 從 `src` 解析正確；`results` 為空，代表是全新的一次 run。
4. `datasets_multivariate.csv` 列出的每條訊號都有 CSV 與標籤。
5. 以 `cwd=src` 模擬上游的 import（不建構模型）。
6. 套件版本符合 §9.1 的鎖定值；CUDA 可用。
7. checkpoint 只下載並計算 SHA-256 與大小，不載入模型。
8. Orion 評估器檔案存在並記錄 SHA-256。

### 9.5 資料來源（B5）

- **Yahoo A3**：Yahoo 官方在 Hugging Face 的 release `YahooResearch/ydata-labeled-time-series-anomalies-v1_0`，commit `02e73028fe7a5fe9253585115bcbace6acbc2db5`，檔案 `A3Benchmark/A3Benchmark-TS{1..100}.csv`。**不使用 Orion bucket 裡的 Yahoo 資料。**
  - [phase_r/prepare_data.py](phase_r/prepare_data.py) 轉換規則：時間欄為 `timestamps`（或 `timestamp`）；輸出 `(timestamp, value)`；事件 = `anomaly == 1` 的最長連續列段，記為 `[首時間戳, 末時間戳]`。
  - 欄位不符就判 `R_DATA_OR_LICENSE_BLOCKED`。
- **NAB**：`artificialWithAnomaly`、`realAdExchange` 共 11 條訊號，取自 Orion 公開 bucket 的訊號 CSV，以及其 `datasets.csv`／`anomalies.csv` 中**只屬於這兩個資料集的列**。
- **計數檢查**：模型執行前核對下列數字，任何一項不符就判 `R_DATA_OR_LICENSE_BLOCKED`，不改寫標籤：
  - A3：100 條訊號、939 個事件、943 個異常點、168,000 個點，而且每條訊號都至少有一個事件；
  - Art：6 條訊號、6 個事件；
  - AdEx：5 條訊號、11 個事件。
- 每個輸入與輸出檔都記錄 SHA-256（`data_manifest.json`，私有）。

### 9.6 Yahoo 授權條件（LICENSE.md, 2024-12-09）的執行方式

- 只用於非商業研究，不用於訓練 LLM。
- 資料只存在 owner 本機的工作區暫存，以及 kuo 的私有執行目錄；**不提交、不存成 artifact、不提供給第三方**。
- 公開的只有彙總的衍生結果（每個資料集 × α 的 TP/FP/FN 與 F1、碎片統計）。
- 任何公開文件都標註資料來源：Yahoo Webscope S5（Yahoo Research）。
- 授權終止時刪除所有副本。

### 9.7 Gate run 與輸出

[phase_r/run_phase_r.sh](phase_r/run_phase_r.sh) 的流程：

1. 跑 preflight。
2. 對三個資料集做前處理。
3. **預算防護**：渲染出的窗口數 × 2（memory pass + scoring pass）≤ 8,000，否則停止，不做任何編碼。
4. 推論與上游評估。
5. 執行 [phase_r/evaluate_phase_r.py](phase_r/evaluate_phase_r.py)。

gate 只用上游 evaluation.py 輸出的 pooled global JSON（主要評估器）。evaluate 腳本另外用上游函式重算一次主要計數，兩者必須完全一致；不一致的格會列在 `primary_recompute_mismatches`。Orion unweighted 的結果與「每個真實事件被幾段偵測覆蓋」只作描述。

缺少任何分數檔就判 `R_DATA_OR_LICENSE_BLOCKED`。牆鐘上限 3 小時。

只提交彙總結果：`phase_r_verdict.json`、`phase_r_per_alpha.csv`、`phase_r_fragmentation.csv`，以及 preflight／budget 摘要。

## 10. Amendment 2（2026-10-24，gate run 前封存）

第一次 preflight（尚未建模型、未做 forward）中，只有 `pinned_versions` 失敗，其他 18 項都 PASS。失敗原因出在 preflight 腳本本身：kuo 系統的 torch／torchvision wheel 在 dist metadata 裡的版本是 `2.13.0`／`0.28.0`，沒有 local tag；執行期的 `__version__` 才是 `2.13.0+cu130`／`0.28.0+cu130`（`torch.version.cuda` = 13.0）。

- **修正**：[phase_r/preflight.py](phase_r/preflight.py) 對這兩個套件改用執行期 `__version__` 比對。鎖定值、環境與計算**都不變**。
- **同一次 preflight 的已知事實**（照實記錄）：
  - **資料計數**：A3 為 100 條訊號／939 個事件／943 個異常點／168,000 個點，每條訊號都至少有一個事件；Art 6/6；AdEx 5/11。三者都與 Table 4 一致（`count_check = PASS`）。
  - **Yahoo A3 完整性**：100 個檔都由 HF connector 依 commit `02e7302…` 分段讀取，逐檔以 HF tree API 的 git blob SHA-1 與檔案大小核對，全部一致。
  - **Checkpoint**：open_clip 3.2.0 對 `ViT-B-16-plus-240`／`laion400m_e31` 的 pretrained cfg 優先使用 HF hub `timm/vit_base_patch16_plus_clip_240.laion400m_e31`（snapshot `6dbe024bee4f13f90ad3676d92957e68868a616d`），檔案為 `open_clip_model.safetensors`，833,543,412 bytes，SHA-256 `f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840`。cfg 中另列的 GitHub `.pt`（`vit_b_16_plus_240-laion400m_e31-8fb26589.pt`）沒有使用。兩者是同一組權重的不同容器；論文當時用哪一個不明，列為已知偏差。
