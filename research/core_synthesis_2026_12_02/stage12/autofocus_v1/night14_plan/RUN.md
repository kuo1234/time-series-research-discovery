# NIGHT14 原機執行手冊

[四線設計](PLAN.md) · [交付表](RETURN.md)

## 機器分工與先後關係

|工作槽|可立即開始|何時等待|
|---|---|---|
|CPU 預測|P0／P1／P2 共用一次逐檔推論，worker 可並行，正序、反序各一輪|輸入或凍結檔不一致就停止該輪|
|CPU 稽核與包裝|先完成回歸表、批次名額及計分介面|完整開標前只讀盲輸出。stage 用另一程序產生匿名 U350 鍵，不准回傳身份或標籤|
|GPU|P3 合成可與 CPU 同步|合成通過且目標清單封存後才可跑真實資料。若 GPU 未過，明記停止，CPU 照常進行|
|CPU 計分|開標後可分別跑 alarm、marks、native 以及完整官方計分|同一份封存及自行核過的 SHA。各工作使用不同輸出目錄|

## 快取、相依與程式範圍

從 `stage12/autofocus_v1/night14_plan/` 執行。Python 3.11+、NumPy、pandas、SciPy。GPU 另用原機的 PyTorch、open_clip 和既有 renderer。下載包同附 `night13_plan/` 中五個固定雜湊的 CPU／GPU 預測依賴，可在乾淨目錄解壓執行預測。**正式評分請使用 PR 分支完整目錄及原機私有封存**，已有同版分支不必覆蓋任何舊檔。`deps14.py` 會核對原型版本。

- 必要的預測輸入為 `../night11/manifest.json`，SHA-256 `7c6400768f33ebe15a8c9c1abfb0ecdea1315bd2f0607657f55749bf98003ef5`，以及 `../night11/blind/<32hex>.npz` 共 396 份。每份 `d,w2,c,c2,deep,fine,local,ink,R6,R7` 為同長一維視覺圖，`boxes` 為整數母框。保留原檔，禁 pickle。不要掛載 links、rows、labels、原始序列或權重給 CPU 預測程序。
- 若保有 `../night13/cpu/{sealed.json,pred/*.npz}`，可用 `--old-cpu ../night13/cpu`。舊封存 SHA-256 `e7afa8197a6187bd1ac5c1260ebb569c9980d695907bf38732f26b36ce6fdb74`。有舊封存時讀原始基準與窗，無此參數則從盲圖重建。兩模式都需要 NIGHT11。建議用同四鍵 smoke 先比陣列及 meta，二者不符先查版本及座標。
- 原機計分需沿用 [NIGHT12 labels](../night12/score12.py)、[NIGHT13 原型](../night13_plan/score13.py)、[alarm13](../night13/alarm13.py)、night09/base、night11/metrics11、scorecache02/cache。準備 night11 私有 links、receipt、rows；night10u/links、night10/reverse、night09/match；vit_parallel2/out/REAL_opened、private/REAL/labels；vit_parallel4 的 NORMAL4 開標收據及標籤。公開簡化版收據與真實私有檔用途不同。缺件時列預期版本、缺件與影響範圍，禁止以零補齊。新批資料須另封，不能繞過本輪 pin。
- CPU 預測輸出 18 條全長 float64 排名，空間先按 `18 × 全部盲輸入點數 × 8 bytes` 加 metadata、補臂與計分暫存估算。另有 P0 特殊警報與 P2 名單。重跑建新資料夾。版本凍結包含同層所有 .py 及 .md，自己加的程式放在另一路徑並另記版本和雜湊。

### 1　測試、smoke、CPU 封存

以下 Bash 每段都由原機執行。將 WORK 設成全新私有目錄。範例用兩個 worker，視實際資源調整。不要使用 `-O`。先排除快取版本錯誤、無效欄位、同分、左右邊界、跨窗間距、重複鍵和名額不足；不能看真值挑參數。

```bash
set -euo pipefail
umask 077
export WORK="$HOME/night14_v1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir "$WORK"
python3 -B -m unittest -v test14 2>&1 | tee "$WORK/tests.log"
old=()
if test -f ../night13/cpu/sealed.json; then old=(--old-cpu ../night13/cpu); fi
python3 -B seal14.py ../night11 "$WORK/smoke" --smoke "${old[@]}" | tee "$WORK/smoke.log"
python3 -B seal14.py ../night11 "$WORK/cpu" --workers 2 "${old[@]}" | tee "$WORK/seal.log"
sha256sum "$WORK/cpu/freeze.json" "$WORK/cpu/sealed.json"
```

seal14 會核對盲圖 SHA、M2 幾何、LOCAL 逐點、S 名單、舊 pool、鎖點、遮罩及反序陣列。私人 `pred/<k>.npz` 存完整曲線，`meta/<k>.json` 存帶、窗、全檔與框外清單、批次候選前綴、撤框和 GPU 目標。記下輸出的 FREEZE、SEALED，從獨立的收據保存值。若新增補臂，預測先封存、資料別名及反序一致後才可開標。

### 2　只給批次查閱的名額分配

`--stage` 在有授權的隔離 staging 機核對舊 links，僅輸出 350 個舊 U350 盲鍵。分配程序只取該名單和封存的盲輸出。真正的單檔方法不回讀這些資訊。每份表保存摘要並在開標前與 CPU、GPU 清單一併登記。另以反序名單複核各檔配額。

```bash
read -r -p 'CPU SEALED SHA-256 ' CPU
python3 -B batch14.py "$WORK/cpu" "$CPU" ../night11/links.json "$WORK/roster.json" --stage
read -r -p 'ROSTER SHA-256 ' ROSTER
python3 -B batch14.py "$WORK/cpu" "$CPU" "$WORK/roster.json" "$WORK/batch.json" --roster-sha "$ROSTER"
```

### 3　隔離開標與初步彙總

以下等所有事前工作封存後才執行。若 GPU 暫緩，先封存 P3 程式、目標、停止狀態及時間線，開標後更動列為探索。先確認 CPU 和 BATCH 摘要來自封存紀錄。若分開終端，沿用同一 WORK、CPU、BATCH 及執行緒設定。

```bash
read -r -p 'BATCH SHA-256 ' BATCH
python3 -B score14.py "$WORK/cpu" "$CPU" marks "$WORK/marks" --batch "$WORK/batch.json" --batch-sha "$BATCH"
python3 -B score14.py "$WORK/cpu" "$CPU" alarm "$WORK/alarm"
python3 -B score14.py "$WORK/cpu" "$CPU" native "$WORK/native"
for scope in marks alarm native; do
  read -r -p "$scope RECEIPT SHA-256 " RECEIPT
  python3 -B summarize14.py "$WORK/$scope" "$RECEIPT" "$WORK/$scope.csv"
done
```

- `score14.py` 核對完整封存、30 份重複及標籤鍵，U350 與 CLEAN16 分開。marks 含逐檔私有事件 ID、異常類別計數、各窗理論容量、固定與批次實送。陣列類別依序為單點、2–60、長件。outside 排除原框，new 另排除首窗，inside_fix 追蹤 D0 框內漏件；D0 本身只在真實面板核對中心。CLEAN16 只計正常成本。
- alarm 以舊版 Truth 重算兩種讀出、三門檻、同點數及同框同點數，附撤框和特殊讀出的父分對照。`private_flow` 依序含座標、相對父門檻距離、相對自身門檻距離、入框、成峰。parent_cut、parent_mask 的得失對父分，其餘政策對同讀出 M2。不得把不同基準欄相加。
- native 預設全部 18 臂各 350 檔，只呼叫原生 VUS-PR。可按 `--arms M2 W2 R7 LOCAL P1_CORE J14` 等拆成多批不同目錄，所有分片須按同鍵核對，重複的控制臂不重計。無斷點續跑，失敗保留記錄後用新目錄重做。summarize14 產生第一輪匿名表，含原生檔均及來源重抽、來源等權作者 F1 和一對一、標點及毛差。**不能只回傳這三個 CSV**。
- **原機另接**。完整 TSB-AD `get_metrics`、AP、Standard-F1、各項逐來源配對區間、指定分組、P0 私有交集報表、P1 span 的 2×2、P2 前綴與等實送額、動態拒答獨立定閾、D0 窗逐列核對、GPU 正式驗收與公開驗證器。可沿用 [NIGHT13 聚合](../night13/alarm13_stats.py) 和 [排名程序](../night13/rankwork.py) 的算法，新建臂清單、封存及輸出，不可把舊 22 臂或舊 CPU 路徑直接當本輪。完整需求見 [RETURN](RETURN.md)。

<a id="gpu"></a>
## 4　GPU P3 先行合成與進場條件

使用原機已封存的 eng.py、frame.npy 及 clip.safetensors。檔案摘要在 [gpu14.py](gpu14.py) 釘選。FP32、eval、inference_mode、停用 TF32。第 4、8、12 層去 CLS、正規化後 [B,15,15,896]。W60 短路看 L4，W240 長路看 L8 與 L12。每兩對參考一次送 8 圖。無訓練、無額外下載。下列 GPU 環境變數請改為原機既有路徑，輸出和 CPU 互不覆寫。

```bash
export ENGINE="$HOME/second-look/phase3070/code/eng.py"
export WEIGHTS="$HOME/second-look/phase3070/clip.safetensors"
python3 -B gpu14.py "$ENGINE" "$WEIGHTS" "$WORK/gpu_smoke.jsonl"
python3 -B gpu14.py "$ENGINE" "$WEIGHTS" "$WORK/gpu_forward.jsonl" --all-columns
python3 -B gpu14.py "$ENGINE" "$WEIGHTS" "$WORK/gpu_reverse.jsonl" --all-columns --reverse
```

**試驗單位**。合成配對只改一項背景或中央內容。原型有正負極性、15 個 W60 欄位的位相（W240 須另外檢查實際落欄）、孤立、雙峰、規律、晚規律、規律中一次幅度異常、83 點重現、拼接、背景平移、長台階與混合長短。`flat_control` 是無額外事件的週期底圖。腳本只寫診斷，未自動判定進場。`NO_SIX` 為未配足，不能當拒錯成功。

- 同尺度同檔排除目標窗及與原框相交的參考窗，從按時間去重的共同候選集取 6 個 donor。時間網格分三段，每段不足兩個則整組不比較。合成使用固定無母框的參考域，不餵真實事件邊界。
- early、late 依扣掉中心與左右相鄰欄後的背景距離，平手分別早／晚優先。random 隨機等量。spread 每段最近兩個。recall 每段取背景最近一個，第二個從該段背景距離前半（至少前二）剩餘者取中心畫素距離最近一個。記錄可見的重現次數、平手、目標與 donor 影像摘要。不能將看過中央像素的 recall 宣稱為無中心參考。
- 每位 donor 重播 [cf13.paired](../night13_plan/cf13.py) 的 2×2 原位替換和等寬偏移假置換。目標欄兩種背景下的內容差均要高於背景效應與假置換，且差向量內積為正。四票以上為 pass4。若至少兩個 donor 中央畫素均方差 ≤ max(1e−12,六者中位數×.1)，pass_veto 否決。五臂同額，pass4 與 pass_veto 共用證據。主比較固定 recall.pass_veto 對 early.pass4，另拆 recall.pass4、early.pass_veto 與 spread，避免把選參考和門檻混為一談。
- **原機補測**。加入自貼、同貼片、原位重畫、前後反轉、裁切位相重畫和接縫假替換。確認張數、位相、末端偏移、時序反轉與 CPU／GPU 版本。另凍結一批不同噪聲、振幅、週期和遮擋的合成配對，種子 14001–14020 用於工程檢查，14101–14120 只作保留驗證。兩個方向與同一條序列的位相不能當成獨立樣本。
- **建議事前進場線**。同裝置重播效應最大差 ≤1e−6、決策完全一致、零變化和自貼誤放 0。保留合成面板按案例族各報，regular、late_regular、regular83、seam、background 各誤放 ≤10%，單點、雙峰、混合短點、changed_regular、長台階、混合長件各保留 ≥90%，每族有效配對 ≥90%。未配足在真異常保留率中計未救，正常端另扣除拒答後計誤放。不能用容易的負例稀釋接縫。未達就停止正式 P3，交負例及費用。
- **只有通過才接真實**。取預先封存 meta.gpu 的 mix 短點與最多五個長帶錨點，renderer 在受信任環境用既有設定產圖，模型不讀來源及標註。W60 步長 60 取最早涵蓋窗，W240 步長 60 取最近中心。長路只報是否可能誤拒，先不撤 P1 核心。短路只否決 J14 已有增量，通過保留，未足六份保持原 J14 並列未判。對照全放行、同檔同數隨機否決、假置換及不否決。另存與 J14 同長新曲線後重跑主表。先導只查工程，缺 350 完整曲線不得報全體。宣稱精確換點須另跑同座標 ±1、±2 位相對照，不能由欄級 token 直接算單點。
