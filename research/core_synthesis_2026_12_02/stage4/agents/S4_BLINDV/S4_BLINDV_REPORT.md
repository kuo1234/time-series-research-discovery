# S4_BLINDV：真實 DEV-A 下的視覺時序異常偵測盲測

> **執行狀態：GPU 與 CPU 基線已完成；使用 repo 正式版 harness 的 CPU 評估正在執行。** 33/33 DEV-A 序列完成 31,413 次 forward，GPU 摘要 SHA-256 為 `33b060f4d5ba4a4d3451d84099901134a1598c396d021db244ffbb8d9e0fc660`；slot 4 已釋放。基線也已產生 33 個逐序列檔。先前兩輪評估分別漏讀基線、使用版本不一致的遠端 harness，均不採信。

【事實】DEV-A 試驗集預先選定 33 條序列、33 個不同 `group_id`（UCR 17、TSB-AD-U 16）；選取規則與 hash 見 `selection_dev_a.csv`。
【事實】我已先檢視 33 條原始波形與逐點標註，接著檢視兩個候選表示的事件窗影像；圖檔見 `contact_sheet.png`、`candidate_representations.png`。
【假說】應測量三種不同瓶頸：跨位置任意 patch 配對遺失局部形狀、折線圖對斜率／曲率的編碼、以及稀疏折線對週期時間關係的編碼。
【事實】首次 runner 因 `torch.cuda.mem_get_info()[0] < 10 GiB` 的程式門檻而退出；沒有執行模型 forward。依主模型指示修正後，GPU pilot 已完成 33/33，摘要 SHA-256 如上；31,413 次 forward 已同步至本機 ledger，slot 4 已由 trap 釋放。
【事實】CPU 基線已完成 33 條；第一輪 metrics 因 wrapper 與當時遠端 harness 的 baseline 路徑語意不一致，只評估到 8 個 ViT 方法。第二輪雖修正路徑，但遠端 harness SHA-256 `506ea696…ede5` 與 repo 正式版不同；該輪亦不採信。目前遠端已同步 repo 正式版 harness（SHA-256 `f2665ca1…40f`），wrapper 使用其預期的 `out/baselines` 路徑，正式版評估正在重跑。
【推論】待修正評估完成並核實 Matrix Profile 等基線皆納入後，才能對新方法或 ViT4TS 相對 Matrix Profile 作效能判斷。

## 1. 範圍、契約與執行狀態

【事實】僅使用 `data_manifests/dev_series_v1.csv` 與 `dev_split_v1.csv`，以 `split == DEV-A` 篩選；33 條序列各屬唯一 group，避免將同源別名當獨立統計樣本。

【事實】選擇規則為：UCR 的 DEV-A、非空事件、`T <= 50,000` 來源群全納入；TSB-AD-U 則預先按家族與事件尺度選取 16 個不同來源群。預估視窗共 10,471 個，原始折線、RGB 變體、recurrence 變體各編碼一次，總上限 31,413 次，低於代理配額 80,000。

【事實】凍結選取檔 SHA-256：`2938cf7b0b92c1e0b0cb5794f40a48754afc2fd964558b690b4a9ec1075d9d09`。

【事實】資料可用性契約是 zero-shot self-reference：每序列只以同序列非重疊視窗作參考；沒有用標註調參。TSB-AD-U 的 `train_end` 僅供合法操作點校準；UCR top-1 是整條單事件序列評估。

【事實】共同工作說明要求啟動遠端 GPU 前 `free -g` 可用記憶體至少 10 GiB，程序設 `torch.cuda.set_per_process_memory_fraction(0.05)`，且取得 `~/core2612/S4_LEDGER/gpu_slot4.lock`。首次 runner 錯以 `torch.cuda.mem_get_info()[0] < 10 GiB` 作為停止條件，在模型建立前退出；這是可用量門檻誤判，不是模型配置失敗。當時另一個唯讀查詢的完整例外為：

```text
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "/home/p76141495/.local/lib/python3.12/site-packages/torch/cuda/memory.py", line 862, in mem_get_info
    return torch.cuda.cudart().cudaMemGetInfo(device)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
torch.AcceleratorError: CUDA error: out of memory
Search for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html for more information.
For more detailed error information, run with CUDA_LOG_FILE=stderr
```

【事實】該例外來自只讀 `mem_get_info()` 查詢；沒有模型 tensor 配置或 forward。首次診斷的 `free -g` 為 total 121 GiB、available 28 GiB；`nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu --format=csv` 輸出 `NVIDIA GB10, [N/A], [N/A], [N/A], 57 %`。因此依主模型核對改以 brief 規定的 `free -g` available 門檻啟動，`mem_get_info()` 改為只記錄參考值／例外。

【事實】當次本機資源檢查發現另一個 scratchpad venv Python 程序約 5.3 GiB RSS；為避免干擾，未在 MPS 上啟動編碼。

【事實】修正後啟動前的資源檢查顯示 `free -g` Mem row：`121 95 5 0 22 26`（available 26 GiB）；`nvidia-smi` 為 `NVIDIA GB10, [N/A], [N/A], [N/A], 96 %`；slot 4 當時為空閒。runner 自身的正式 gate 隨後記錄 available 30 GiB，`mem_get_info()` 參考值成功回傳 free `4,075,864,064` bytes、total `130,661,208,064` bytes。執行程序使用 `torch.cuda.set_per_process_memory_fraction(0.05)`、batch size 32。外層 shell 預檢曾輸出 `bash: line 1: [: Mem: integer expression expected`（表頭解析錯誤），但沒有中止；runner 內部獨立重新解析 `free -g` 並確認 30 GiB 後才載入模型／開始執行。slot 4 由 trap 管理，完成或失敗時釋放。

【事實】遠端 CPU 強基線已完成 33/33 序列，每序列包含 11 個方法；已同步 33 個基線 `.npz`。目前正在以 repo 正式版 `s4_metrics.py` 重跑官方評估與 group summary。

## 2. 先驗資料檢視

【事實】`contact_sheet.png` 是 33 條 DEV-A 原始波形與標註的全序列圖；`candidate_representations.png` 顯示兩條代表序列事件附近的上游折線、RGB level/slope/curvature 與 recurrence ε=0.10 影像。未以結果分數挑選圖例。

【事實】目視樣本包含週期背景上的短事件（UCR InternalBleeding、YAHOO 點標註）、快速振盪／高頻活動（IOPS、SED）、長事件／狀態轉換（Exathlon、MSL、OPPORTUNITY），以及振幅或背景型態變化。

【推論】折線渲染在高頻／長序列上有明顯像素密度與 aliasing 風險；CLIP 每窗僅 15×15 個 patch，且 OEWK 可跨整個參考視窗任意尋找最近 patch，可能把局部相似誤當整體形狀相似。這是方法動機，不是目前的效能歸因。

## 3. 候選研究問題與固定實驗

### A. 局部視覺上下文作比對單位

【假說】單 patch 的跨位置最近鄰忽略相鄰時間／振幅結構；將 3×3 patch 鄰域串接並正規化後再作相同 cosine matching，可能提升局部形狀辨識。仍用同一折線影像、k=3、同一參考視窗與重疊排除；只改比較單位。

【事實】CPU 單元測試已檢查 3×3 描述子的有限距離、輸出形狀及 recurrence 映射；測試不涉及模型或標註分數。細節見 `test_cpu_helpers.py`。

### B. 彩色 level／slope／curvature 折線

【假說】只畫原始 level 可能讓局部變化被趨勢或週期背景遮住；用上游同尺寸／同繪圖參數，將全序列正規化的 level、一次差分與二次差分分別畫入 RGB 三通道，可讓凍結視覺特徵同時看到值與局部變化。每窗仍只作一次 forward，分數讀出固定為 P-only OEWK。

【推論】候選影像預檢顯示二次差分通道會帶入高頻密集紋理；若結果下降，可能是噪聲放大或三通道互相干擾，而非純粹 backbone 不適用。

### C. Recurrence plot 表示

【假說】以 `R_ij = 1 - exp(-|z_i-z_j|/0.10)` 將每個 240 點窗轉成 240×240 密集 recurrence 圖，可能比稀疏折線保留更多週期與狀態關係。比對單位、參考集合及 cosine/k=3 與 B 相同；將 patch 距離圖的 row/column 均值對應回時間軸，避免把 recurrence 圖當一般折線圖讀出。

【事實】Recurrence plot 作為動力系統時間相關視覺化源自 Eckmann、Kamphorst、Ruelle (1987)；Gramian／Markov field 的時序影像化由 Wang & Oates (2015) 系統化。此處只測 recurrence 變體，未將分類結果外推至異常偵測。

## 4. 尚待完成的比較與判決

【事實】所有 ViT 臂與 CPU 基線分數檔已產生；第一輪 metrics 漏讀基線，第二輪使用版本不一致的遠端 evaluator。兩輪輸出均不作結論；目前以 repo 正式版 evaluator 及正確 baseline 路徑重跑，預期納入 Matrix Profile、多尺度 discord、TSB-AD Sub-PCA、POLY、IForest、KShapeAD、Sub-KNN 等基線。

【待驗證】修正後以 TSB-AD 官方 `VUS-PR`（`find_length_rank` sliding window）為主，另報全序列／test-only AUC-PR、UCR top-1 與合法 train-prefix 操作點；group-level 彙總與 bootstrap 以 `group_id` 為單位，保留每序列長表及寬表。

【推論】只有完成上述同資料、同讀出與同評估契約後，才能分類 ViT4TS／MP 各自成功與失敗的族群；目前沒有足夠證據主張任一新臂勝出或失敗。

## 5. 程式、重播與參考資料

- 選取與完整性：`select_dev_a.py`、`selection_dev_a.csv`、`inspect_waveforms.py`。
- 編碼／候選臂：`blind_experiment.py`（直接重用共用 harness 的上游 renderer、M0、OEWK 與 stitching helper；以 `free -g` 作啟動 gate，CUDA 記憶體查詢僅記錄參考值）。
- CPU 基線／官方評估包裝：`run_baselines.py`、`run_metrics.py`（搭配 repo 正式版 `s4_metrics.py`，baseline-dir 指向 `out/baselines`）；分組彙總：`summarize_results.py`。
- 後處理與絕對路徑同步：`finalize_remote.sh`、`sync_remote_outputs.sh`。
- ledger 同步：`sync_ledger.py`。同步器已改為冪等；本機現保留 231 筆唯一 S4_BLINDV ledger 記錄，合計 31,413 次 forward。
- 【事實】遠端 CPU helper 單元測試 3/3 通過；本機分組摘要器以合成資料 smoke test 通過。此測試不包含 backbone forward 或 benchmark 指標。
- 預定 backbone：OpenCLIP `ViT-B-16-plus-240`、LAION-400M e31；checkpoint SHA-256 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`。未使用 DINOv2／DINOv3／SigLIP。
- 參考：Eckmann, Kamphorst & Ruelle, “Recurrence Plots of Dynamical Systems,” *Europhysics Letters* 4(9), 973–977 (1987), DOI: [10.1209/0295-5075/4/9/004](https://doi.org/10.1209/0295-5075/4/9/004)；Wang & Oates, “Imaging Time-Series to Improve Classification and Imputation,” IJCAI (2015), [arXiv:1506.00327](https://arxiv.org/abs/1506.00327).
- 【事實】曾啟動的本機同步 shell（PID 32055，SSH 子程序 32056）使用相對路徑；依要求已停止。當時 shell 尚在等候遠端 `summarize.log`，尚未到達 `mkdir`／`scp`，且檢查確認錯誤 working copy 的 `/Users/kuo/Desktop/code/time-series-research-discovery/research/core_synthesis_2026_12_02/` 不存在；沒有誤建檔案或目錄可搬移／刪除。GPU runner 與 CPU 基線程序未被停止。
- 【事實】首次絕對路徑同步在結果尚未就緒時逾時；之後絕對路徑同步完成並下載所有輸出。它追加 231 筆時，本機 ledger 原已存在相同的 231 筆；經核對兩個連續 block 與 pending 逐行相同，只移除本次新追加的第二個 block，保留原 block 及其他代理行。去重後 231 筆皆唯一，forward 合計 31,413；同步器現會略過已存在的列。
