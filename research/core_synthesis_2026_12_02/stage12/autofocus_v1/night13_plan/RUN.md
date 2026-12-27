# NIGHT13 原機執行手冊

[實驗矩陣](PLAN.md) · [計分與回傳](RETURN.md)

## 分工與依賴

|可並行階段|原型範圍|原機待接與產出|
|---|---|---|
|0 資料核對|seal13 驗 SHA、欄位、M2 幾何和正反序|保留唯讀快取，記系統、版本、資料許可、程式 SHA、種子 13 和資源上限|
|1a CPU|一個預測程序同時計 A/B/C 以免讀錯版本|可先跑原型。若加其他補臂，另封目錄並在開標前完成|
|1b GPU|cf13 提供置換核心、配對、否決與還原分數|原機先做模型接線、影像與合成測試。真實目標只讀盲產生的 targets，禁止看分數選檔|
|2 盲封|每份封存含預測 SHA、參數、完整反序檢查|將 CPU／GPU 預測摘要、待驗主臂及預測程式版本存到不可覆寫的位置。公開只貼摘要。再由另一個程序讀連結與標籤|
|3 並行計分|score13 有 alarm、single、vus 三個模式|另做 AP、Standard-F1、完整官方指標、來源 F1、逐件稽核與公開彙總|
|4 打包|不含決策、標籤或實際資料|按 RETURN 清單交一份匿名結果 ZIP 及外部 SHA-256。各工作失敗也要有狀態|

### CPU 所需檔案

在既有 `stage12/autofocus_v1/night13_plan/` 內執行。若用下載包，放回相同相對路徑。原型是新增的計畫目錄，不寫入 night11、night12 或未來實作目錄。Python 3.11+、NumPy、SciPy、pandas，計分沿用原機 TSB-AD 環境。原始碼 ZIP 無私有快取。

- 預測程序只掛載 `../night11/manifest.json` 及 `../night11/blind/<32hex>.npz`。manifest SHA-256 為 `7c6400768f33ebe15a8c9c1abfb0ecdea1315bd2f0607657f55749bf98003ef5`。396 份匿名輸入，每份 `d,w2,c,c2,deep,fine,local,ink,R6,R7` 為同長有限一維圖，`boxes` 為 M×2 整數區間。禁止 pickle。沿用 [stage11](../night11/stage11.py) 的原檔，若已重建且金鑰或摘要改變，須獨立核對新舊映射、宣告新版本，禁止跳過驗證。
- 私有評分依 [score12.labels](../night12/score12.py)、[open11](../night11/open11.py)。需 `night11/{links,receipt,rows}.json`、`night10u/links.json`、`night10/reverse.json`、`night09/match.json`、`vit_parallel2/out/REAL_opened.json` 與 `private/REAL/labels/*.npz`，以及 `vit_parallel4` 的 NORMAL4 對應檔。公開精簡 receipt 未必等於原機私有 receipt，保留與 NIGHT12 同一批私有檔。需相鄰目錄 night09/base、night11/metrics11、night12 的 Python 依賴和原機 scorecache02/cache.py。開標端驗證 30 份重複的逐值與決策完全相同，U350 計一次，16 個 CLEAN 獨立列。
- 若少私有輸入，回傳缺件名稱、預期雜湊、現有雜湊及影響範圍。不要用靜默補零或公開彙總猜逐檔分數。New472／New248 只在同定義圖、deep 和對應鍵齊全時另建資料管線。不得混入 396 的封存或 CI。

### CPU 指令

以下均由原機執行。用全新工作目錄。執行過程不要改同目錄 `.py`、`.md`，變動會使封存失效。不要加 `-O`。評分程序會重新核對全部檔案，需要預留磁碟和 I/O。`pred/` 為每臂 float64 全長原分，約需「所有檔總點數 × 臂數 × 8 bytes」另加收據與輔助檔。視 CPU 與記憶體分配工作，避免多個 BLAS 執行緒疊加。

```bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WORK="$HOME/night13_v1"
mkdir "$WORK"
python3 -B -m unittest -v test_rank13 test_night13 2>&1 | tee "$WORK/tests.log"
python3 -B seal13.py ../night11 "$WORK/smoke" --smoke | tee "$WORK/smoke.log"
python3 -B seal13.py ../night11 "$WORK/cpu" | tee "$WORK/cpu.log"
sha256sum "$WORK/cpu/freeze.json" "$WORK/cpu/sealed.json"
```

第一次只跑四個匿名鍵，不解盲。檢查輸入涵蓋、是否有非零改動、形狀、鎖點、端點、名額，禁止依個案標籤改門檻。完整封存後記錄 stdout 的 SEALED 值並獨立保存。正式封存不能用 smoke，無需將私有 sealed.json 上傳。追加程式放別目錄，對輸入快照及新程式另寫 SHA。若同一機器無 GPU，可先封存 CPU 和 GPU 目標。

**開標後才跑下段**。`SEAL` 必須來自預測期已存妥的摘要。三種模式互不覆寫，可分終端執行。預設 vus 計 M2、W2、R7、N2、U2、PERM、C_JOINT，此處明列全部 CPU 臂。資源不夠可自訂互斥臂集合分目錄，配對統計須依同鍵合併，不能以成功子集代替全批。

```bash
set -euo pipefail
WORK="$HOME/night13_v1"
read -r -p '貼入開標前封存的 CPU SHA-256 ' SEAL
python3 -B score13.py "$WORK/cpu" "$SEAL" single "$WORK/single"
python3 -B score13.py "$WORK/cpu" "$SEAL" alarm "$WORK/alarm"
python3 -B score13.py "$WORK/cpu" "$SEAL" vus "$WORK/vus" --arms \
  M2 W2 R7 N2 U2 CAP240 FILE90 LOCAL PERM NO_LOCK SHIFT PLACEBO SHUFFLE \
  C_LONG C_SHORT C_JOINT S_ONLY C_SHIFT C_CLIP C_INK C_FONLY C_IONLY
```

- `single` 逐檔回傳可見單點、正常查閱點、標點花費、相異精確命中和正常標點。joint 用真實檔的 D0 作比較，CLEAN16 僅看追加成本，沒有還原其原 D0。`alarm` 用 [metrics11](../night11/metrics11.py) 的交疊邊與一對一計數，再獨立查事件集合與毛損。重切的峰為每框最早平滑最大值，與多中心 D0 不同。`vus` 只呼叫原生 VUS-PR，並附檔均差來源重抽。每個目錄有 opened、匿名逐檔 JSON 與 receipt。這些是私有中間檔。
- 原機另做 [RETURN](RETURN.md) 的合併表、驗收程式、D0 原位重播、等名額補查、全套官方評分與 GPU 曲線計分。不要只上傳原型輸出。若有中斷，保留失敗紀錄，用新目錄重跑受影響模式。原型沒有斷點續跑。先用歷史對照檢查計分環境，再解讀候選。
- 可選歷史重組為 `python3 -IB history/replay.py /path/to/vit_parallel3_results.zip "$WORK/old"`。只重組 VP3 舊表，不產生 NIGHT13 真實排名。舊包 SHA 在程式內。

<a id="d線"></a>
## D 線

### 原機新增 GPU 接線

1. 使用 [NIGHT07](../night07/run.py) 的模型、渲染及 hook 函式，參考 [NIGHT10 GPU](../night10/gpu/cache.py) 取 W240。勿直接 import 會啟動主程序的舊腳本，將必需函式包成獨立 adapter。對照下列原始 SHA-256，缺任何一項就停止 D 的正式重播，CPU 可繼續。
   - `clip.safetensors` 為 `f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840`
   - `eng.py` 為 `e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee`
   - `frame.npy` 為 `276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9`
2. 輸入取舊資料封存 OLD／OVER／REST／NORMAL4 與 renderer 的 normalized 設定。由可信 staging 程序輸出匿名視圖，GPU 預測端只取影像、起點、寬度、母框、目標和盲編號。不可傳檔名、來源、官方 w 或開標映射。保留渲染雜湊、時脈、前向張數、批次大小、顯存和相依版本。
3. `open_clip.create_model('ViT-B-16-plus-240', pretrained=..., device='cuda', precision='fp32').eval()`，停用 gradients 和 TF32，使用 inference_mode，離線載入。按舊版擷取第 4、8、12 層 block output，去 CLS，沿最後一維 L2 正規化。輸入 [B,240,240] 的灰階影像按舊版展開三通道，輸出三個 [B,15,15,896] tensor。若採序列優先張量先轉回 batch 優先。使用固定批次，避免 226 與 token 維度混淆。
4. 取 `sealed.files[k].meta.targets`。`short` 每檔至多 25 個 S 點，`long` 為至多五個最高 g 的帶錨點，`bands` 為同序區間，另有 `outside` 最多五個框外候選作漏門診斷，不回寫主曲線。不足 25 不補。重合位置可重用相同視圖，帳務記實際成本。
5. W60 使用 `eng.starts_of(T,60,60,tail=True)`，尾窗重疊取第一個涵蓋 p 的窗。W240 使用 stride 60、tail=True，在涵蓋 p 者選最近中心，平手早者。`cf13.column(p-start,W)` 對應 floor(240×offset/(W−1)/16)，末點截到 14。確認零起算、首末點、尾窗及 ±1 對照。W60 每欄約 4 點，不能從同欄 token 直接宣稱單點定位。長帶 W240 視野不足則列缺視圖。W480 只在 T≥2640 的可用子集上單列。
6. 在同檔同尺度找兩個彼此及與目標窗不重疊、且不碰原框的參考視圖。排除中心欄與相鄰欄，依其餘畫素的平均平方差選最近者，平手較早者。這只用影像，候選參考仍可能含漏報。若不足兩個，記拒答，禁止讀真值找正常 donor。`cf13.donors` 接 CPU NumPy 影像陣列。長檔可用分批串流等價計算並核對索引，勿一次把整檔留在 GPU。

### 2×2 交叉置換與否決

T 是目標視圖，D 是參考。第一個字母為中心一欄 16 畫素，第二個為其餘影像。產生 TT、DT、TD、DD。同位置原圖自貼、同寬離中心第 (col+7) mod 15 欄置換作對照。每層只讀目標欄，對 15 列單位 token 計平均餘弦距離 d。

- 內容效應 u=d(TT,DT)，v=d(TD,DD)。背景效應 b=(d(TT,TD)+d(DT,DD))/2。取 min(u,v)−b，再扣除離中心對照的正效應。要求結果 >0，且兩個內容差向量的平均內積 >0。兩個 donor 皆須通過，短路讀 L4，長路讀 L8 和 L12。這是一個待否證的條件，不能把敏感度直接等同異常機率。
- 原型接線如下。兩列目標相同，分別配兩個 donor。每個配對含四張實驗圖與四張對照圖，另記自貼、重跑與實際快取命中。若無配對，對應 ok 填 False，並保留原因。`apply` 的 bands 必須與盲封內的 long 完全對齊。

```python
import cf13
# target and donor are float32 tensors of shape [2, 240, 240]
obs = cf13.paired(target, donor, col, encode)
ok = cf13.accept(obs, "short")  # or "long" for W240
# After collecting an ordered decision for every target in this file
curve = cf13.apply(curves, targets, short_ok, long_ok, targets["bands"])
```

- D_ALL 同一受查清單全部 True。D_CF 使用真實通過旗標。每檔封存候選、donor、圖像雜湊、各層 real/sham/net、否決、回寫後曲線、與 CPU 增量相符的核對。不可對應的帶記拒答。禁止將一個 token 的通過當成整欄每一點額外命中。
- **D_PHASE 探索**。固定相同候選，重渲 W60 以基準起點偏移 −2、−1、0、+1、+2，合法且涵蓋 p 才取。每個候選連同 p±1、p±2 在同一組視圖查欄位，對所有偏移及 donor 的 L4 淨效應取中位數；須至少三個合法位相，且使用相同視圖、同一 donor 配對比較五個位置。只有唯一最高且超過原位才提議換點，平手、越界、重撞或資訊不足保留原位。逐相位計算是否真的分到不同欄，再和不換點、相同前向次數重複原位、±1 假偏移對照。僅改新增標點，不改 D0；若要評排行榜須獨立封存移動增量後的完整曲線。
- **開銷閘門**。先做無標籤小批及獨立合成正負例，含無事件、單點、間隔一點的雙峰、長台階、短點疊長段、背景偏移與拼接邊。檢查自貼差值、同圖重播容差 1e−6、目標欄索引、無交換還原與正反序決策一致。相同貼圖及無變化視圖不得放行。異常內容搬移相對接縫／正常尖峰沒有可辨識差異時，先交失敗包，無須消耗全量 GPU。若真實只跑部分檔，僅能報機制診斷。不得按真實標籤挑樣後外推至全體。
