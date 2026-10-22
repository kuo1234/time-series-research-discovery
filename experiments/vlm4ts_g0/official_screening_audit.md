# VLM4TS ViT4TS 官方 screening audit（Issue #9 / G0）

日期：2026-10-22（Asia/Taipei）
固定官方 revision：[`ZLHe0/VLM4TS@8ab8c16414eb2c1a861dfc3e76f458180035a879`](https://github.com/ZLHe0/VLM4TS/commit/8ab8c16414eb2c1a861dfc3e76f458180035a879)（`main`，2026-02-13，`Add institution logos to README`）

本查核只讀論文與官方程式；沒有下載 checkpoint、安裝新環境、執行模型、呼叫 VLM API 或下載 benchmark。目的只是確認 G0 要比較的官方 ViT4TS 到底做什麼，以及在「CPU 優先、零付費 API、零大型下載」條件下是否可取得原始 screening 證據。

## 1. 論文與官方程式的任務邊界

- AAAI 2026 論文明確把主要問題定義成 **univariate** time series；論文只說多變量可以嘗試 stacked 或 color-coded line plot，並把 inter-series relationship 留給 future work（[arXiv §3, lines 49–55](https://arxiv.org/abs/2506.06836)；[AAAI PDF](https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280)）。
- 官方 README 的輸入契約也是一個 `timestamp,value` DataFrame，`ViT4TS` 與 `VLM4TS` 都接同一個單值欄位（[`README.md#L227-L255`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/README.md#L227-L255)）。
- repository 沒有多通道 wrapper、channel axis 或 relation-aware renderer。Issue #9 中「逐通道執行後取 union」因此是新增的 baseline wrapper，不是官方已提供的 multivariate model；不能把它寫成官方的 joint screening。

## 2. 官方 ViT4TS candidate pipeline（固定 SHA）

### 前處理、視窗與 renderer

[`src/models/vit4ts.py`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py) 的實際流程如下：

1. `orion_to_internal` 讀入單一 `value`；預設 `standardize=True`，呼叫 `preprocess_time_series`。該函式先用 SciPy `detrend` 移除線性趨勢，再對整條序列做 global min-max 到 `[0,1]`（[`preprocess.py#L13-L42`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/preprocessing/preprocess.py#L13-L42)）。
2. 預設 `window_size=224`、`window_step_ratio=4.0`，所以 `step_size=int(224/4)=56`；`n_windows=int((T-224)/56)+1`（[`vit4ts.py#L74-L89`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L74-L89)；[`vit4ts.py#L161-L190`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L161-L190)）。長度不足 224 時 renderer 沒有 window，`predict_scores` 會回傳全零分數。
3. 每個 window 畫成 `224×224`、DPI 100 的黑色折線圖，marker `*`、markersize `0.1`；因為已 standardize，y-limit 固定為 `(0,1)`。x/y ticks 都移除，圖充滿 canvas、無 legend/axis decoration；每個 window 的 tensor 存入臨時 `.npy`（[`preprocess.py#L45-L138`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/preprocessing/preprocess.py#L45-L138)；window loop [`preprocess.py#L141-L230`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/preprocessing/preprocess.py#L141-L230)）。

這與論文描述一致：每個 tick 對應一個 pixel column、窗口長度 224、stride `floor(Lw/4)=56`，而不同 window 使用相同 global y limits（[AAAI PDF §3.1, lines 199–210](https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280)）。

### Vision encoder 與 anomaly map

- `ViT4TS.__init__` 以 `device="auto"` 選 CUDA，沒有 CUDA 就選 CPU；接著立即建立 `CLIP_AD`（[`vit4ts.py#L101-L112`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L101-L112)）。
- [`src/models/clip_vision.py`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/clip_vision.py#L34-L75) 呼叫 `open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai", vision_cfg={"output_tokens": True})`，只使用 image encoder 的 patch tokens；多尺度 pooling 在 patch size 16 下使用 48 px（3×3）與 32 px（2×2）kernel。
- `_run_inference` 先用 **全部 window** 建立 median memory，再逐 batch 對 large/mid/patch tokens 做 cosine dissimilarity；三個尺度用 harmonic aggregation 平均，bilinear upsample 回 224×224（[`vit4ts.py#L270-L348`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L270-L348)）。
- memory 的實作是把同一 series 的所有 window embedding 收集後逐 patch 取 median（[`model_utils.py#L121-L176`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L121-L176)）。這是作者「異常稀少」假設的 operationalization；它不是只用 train-prefix 的 normal calibration。若 synthetic relation anomaly 佔比高，memory 可能被污染，G0 必須記錄 anomaly density 並保留低密度條件。
- 每個 column 取 anomaly map row 的 top `ceil(H*agg_percent)` 平均，預設 `agg_percent=0.25`；重疊 windows 以 56 步平均 stitch，之後線性插值至 `T_full`（[`model_utils.py#L180-L254`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L180-L254)；alignment [`model_utils.py#L384-L430`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L384-L430)）。

### Threshold 與 candidate intervals

- `get_intervals` 呼叫 `compute_detection_intervals(score_vector, alpha)`；預設 `alpha=0.01`，實際函式的 `smoothing=True` 會先做 EWMA，span=`max(1,int(T*0.01))`（[`vit4ts.py#L213-L252`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L213-L252)；[`model_utils.py#L256-L322`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/model_utils.py#L256-L322)）。
- 非 sliding 模式使用 `threshold = mean(scores) + norm.ppf(1-alpha)*std(scores)`，取所有連續 `scores > threshold` 的 index intervals；沒有 padding。README 說 `alpha` 與 `window_size` 應調參，論文報告 `alpha∈{0.1,0.01,0.001}` 並以 F1-max 掃過這三個設定（[README](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/README.md#L252-L260)；[arXiv §A.3](https://arxiv.org/abs/2506.06836)）。
- 論文方法段落同樣設定 map row quantile `q=0.25`，再以 `(1-alpha)` Gaussian quantile threshold 取 contiguous intervals（[AAAI PDF §3.1, lines 380–400](https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280)）。

## 3. 權重、成本與可執行性

### Checkpoint 來源與大小

- 官方程式沒有 local checkpoint 參數；`CLIP_AD` 固定 `pretrained="openai"`，因此第一次建立 `ViT-B-16` 需要 open_clip 解析並下載權重（[`clip_vision.py#L34-L55`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/clip_vision.py#L34-L55)）。
- open_clip v3.2.0 的 `ViT-B-16/openai` 設定列出官方 OpenAI checkpoint URL：[`pretrained.py@v3.2.0`](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/pretrained.py#L231-L239) → [`ViT-B-16.pt`](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt)。對該 URL 做 HTTP `HEAD`（2026-10-22）得到 `200`、`Content-Length: 350,837,078` bytes（約 334.5 MiB），不需 API key 或付費服務。
- 這個 checkpoint 可免費下載，但在 Issue #9 明確的「零大型下載」限制下，它已超出本 G0 可核准的資源邊界。另需注意論文 §4.1 寫的是 OpenCLIP ViT-B/16、LAION-400M，而 fixed-SHA 官方程式選的是 `pretrained="openai"`；若日後允許下載，仍應把 checkpoint lineage 當成可重現性欄位記錄，不可默認兩者相同。

### Python/套件環境

官方 [`requirements.txt`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/requirements.txt) 要求 Python 3.10，並固定 `torch==2.9.1`、`torchvision==0.24.1`、`open_clip_torch==3.2.0`、`numpy==2.2.6`、`pandas==2.3.3`、`matplotlib==3.10.8`、`scipy==1.15.3`、`Pillow==12.0.0` 等。當前 G0 工作環境是 Python 3.14.3、CPU-only `torch 2.12.0+cpu` / `torchvision 0.27.0+cpu`，且 `open_clip` 尚未安裝；沒有在本查核中改動環境。

### CPU 可行性判定

- 程式本身支援 CPU：`device="auto"` 在沒有 CUDA 時選 `torch.device("cpu")`，ViT4TS stage 1 不建立 OpenAI client，也不需要 VLM API。
- 論文宣稱 CPU-only ViT4TS 在數千點序列上可於數秒完成，並另外報告 V100 上的 elapsed time；這是作者報告，非本工作樹實測（[AAAI PDF lines 533–542](https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280)；[arXiv lines 129–132](https://arxiv.org/abs/2506.06836)）。在目前「禁止大型下載」且套件版本不符的環境，不能把這個宣稱升格成已驗證的 G0 runtime evidence。
- 完整 `VLM4TS` 第二階段會建立 `OpenAI()` client 並呼叫 `gpt-4o`；需要 `OPENAI_API_KEY`，且不是本 G0 授權範圍。僅 `ViT4TS` screening 可在無付費 API 下執行（[`vlm4ts.py#L1-L80`](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vlm4ts.py#L1-L80)；官方 README [#L217-L226](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/README.md#L217-L226)）。

## 4. G0 gate 結論

**唯一 verdict：`G0_ORIGINAL_SCREENING_BLOCKED`。**

理由是可核對的資源門檻，而非模型效果判定：固定 SHA 的官方 ViT4TS 依賴約 334.5 MiB 的 checkpoint，且目前環境缺少 `open_clip`、Python/torch 版本也不符合官方 pin；本 Issue 又明確禁止大型下載與擅自建立替代環境。因此本輪沒有取得任何官方 ViT4TS candidate trace，不能對 H1「原 screening 會漏掉 relation-only anomaly」作性能結論。

G0 可以繼續做的是 **numeric proxy feasibility**（B1/B2/B3/B4），但報告與 PR 必須把它標成 proxy，不能稱為官方 ViT4TS 或 VLM4TS 證據。若日後另行批准一次性 checkpoint/環境下載，最小官方復現應固定上述 SHA、checkpoint URL/hash、`window_size=224`、`step=56`、global detrend/min-max、median memory、`agg_percent=0.25`、EWMA 與 `alpha` sweep，並先驗證單通道輸出，再進行逐通道 union；這仍不會把該 wrapper 變成官方 multivariate model。
