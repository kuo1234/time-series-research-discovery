# 原機工作單　一次編碼，兩個評估範圍

[總計畫與決策](README.md) · [CPU 定位核對](CEILING.md) · [交付](RETURN.md) · [機器可讀設定](protocol.json)

**操作範圍**　只執行 TSB-AD-U Eva。原機負責資料轉接、ViT、神經融合推論、評分、重抽、定位、封存和打包。已提供的程式是[既有逐條評分](../tsb_score.py)和本輪[定位核對](ceiling.py)。原機仍需把 U 名冊、點分、預測、官方輸出及群統計接到自己的 runner。下列命令可完成環境核對、定位與打包，沒有假設已存在一支 U 端到端驅動。舊 PAPER11 的名冊與等群平均不能直接拿來跑 U。

## A　準備與事前紀錄

在包含本計畫的 PR checkout 根目錄執行。使用 Python 3.11 以上及原神經融合環境，保留 NumPy、SciPy、pandas、PyTorch、safetensors 與官方評分依賴的版本。`TSB_SRC` 指向釘選的 TSB-AD checkout，`U_DATA` 指向原機已解壓的 U CSV 目錄。勿覆蓋 PAPER11 或既有合成工作目錄。

~~~bash
set -euo pipefail
umask 077
MP=research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp
SPEC=$(realpath "$MP/tsb_ad")
PLAN="$SPEC/u_final"
PY="${PY:-$HOME/vlm4ts_phase_r/venv/bin/python}"
: "${TSB_SRC:?set path to pinned TSB-AD checkout}"
: "${U_DATA:?set path to extracted TSB-AD-U data}"
TSB_SRC=$(realpath "$TSB_SRC")
U_DATA=$(realpath "$U_DATA")
U_WORK=$(mktemp -d "$HOME/tsb-u-final.XXXXXXXX")
mkdir -p "$U_WORK"/{private,public,logs,out}
printf 'U_WORK=%s\n' "$U_WORK"
git rev-parse HEAD > "$U_WORK/logs/plan_commit.txt"
test "$(git -C "$TSB_SRC" rev-parse HEAD)" = 2d7471eb05d94061bdb5ffbbc38741201124e9e9
LIST="$TSB_SRC/Datasets/File_List/TSB-AD-U-Eva.csv"
test -s "$LIST"
test -d "$U_DATA"
git -C "$TSB_SRC" show HEAD:Datasets/File_List/TSB-AD-U-Eva.csv | cmp - "$LIST"
(cd "$TSB_SRC" && sha256sum -c "$SPEC/upstream.sha256")
sha256sum "$LIST" "$PLAN/protocol.json" "$PLAN/ceiling.py" > "$U_WORK/private/input.sha256"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$TSB_SRC:$SPEC" "$PY" -B "$SPEC/lab_check.py" -v 2>&1 | tee "$U_WORK/logs/metrics_test.log"
CUDA_VISIBLE_DEVICES='' "$PY" -B "$PLAN/test_ceiling.py" -v 2>&1 | tee "$U_WORK/logs/room_test.log"
~~~

若缺上游 checkout，按[舊工作單第 1 節](../RUN.md)取得相同 commit。在原 shell 保存 `U_WORK`、其他路徑與命令，續跑時直接用保存值。以上 `CUDA_VISIBLE_DEVICES` 只套在 CPU 測例子程序。

1. 原機回報的 U ZIP SHA-256 為 `0c47020d3423723c70773736dbd800369f2b487328becbf339450d1ae5020961`。用原包或既有全檔核對收據，保存來源、清單和每個輸入摘要。只取 [350 條清單](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/Datasets/File_List/TSB-AD-U-Eva.csv)。排除 HP 調參清單、Eva-Full、其餘 U 和 M。按 CSV 原順序，不計表頭，編為 `u0001` 至 `u0350`。不能用檔名前的數字當列號。
2. 資料端依[官方入口](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/benchmark_exp/Run_Detector_U.py#L45-L100)先 `read_csv(...).dropna()`，確認末欄為 Label、只有一個數值通道，記錄清理前後長度、保留列索引、有限輸入與 0／1 標記。保留列對照只放原機。真值另存，之後的推論程序只能讀匿名 key、x、T。**檔名的 `1st_…` 會透露事件資訊**，不得讓偵測器、選峰器或提示讀檔名、資料集、`tr_`、首異常座標、標籤和重疊旗標。來源名取官方檔名第二欄，保留大小寫。`tr_` 前綴不拿來重訓或校準這些凍結方法。
3. 用原機既有比對名冊確認 71 條為整條相同或任一方向子段，YAHOO 30、NAB 18、SMAP 16、MSL 7。保存比對方向、長度、offset、rtol 1e−7、實際 atol、原始／清理座標、比對程式與名冊摘要。多重對應仍只排除該 U key 一次。**不能只湊齊各群數目**。若缺原清單先按原規則重建並確認個別身分，未核定的 279 表不可放行。兩表不因分數、純正常、重複值自行刪檔。
4. 封存 `freeze.json`，含 UTC 時間、程式與權重版本、原機有效模組摘要、必測／附加臂、p7 全有或全無、呼叫上限或 `null`、候選規則、事前已看過的結果。整批未預先具備 p7 就用五路，不臨時選有 p7 的部分資料。若使用先前已計算輸出，保留原始時間戳與曝光狀態。

## B　缺什麼才跑什麼

|原機現有資料|動作|
|---|---|
|完整相容的模型輸出與 N2 候選點分|核對輸入、程式、權重、方向及座標摘要，直接重播區間。只有已平滑 H 無法還原未平滑選峰|
|有 29 路或必要五路點分|CPU 載凍結模型產 d、p 和警報。只要五路來源、數值及版本可核實，無須為湊 29 路重跑|
|只有舊警報、摘要或 PAPER11 同名片段|無法代替全條 U 點分。僅對缺件重建，子段不能沿用不同長度的全域記憶與門檻|
|沒有相容快取|原機 GPU 跑原圖與 V3 各一次，所有方法共享。CPU 投影、神經推論及統計|

**版本與轉接。** 可沿用之前已核對的 `P11_WORK` 驅動環境，只讀其中的程式與凍結 train。缺程式時可由[prepare.sh](../../paper11_benchmark/prepare.sh)解出獨立目錄。`FROZEN_TRAIN` 指向 `model_registry.csv` 與 `weights/` 所在處。使用 [PAPER11 核對表](../../paper11_benchmark/review/AUDIT.md)中的版本及原機 neural-v1 合成權重。登記 seed 26011 的狀態須為 ok，逐一核對 safetensors。保留 ViT 與作者評估器摘要。設定 `NF_WORK="$P11_WORK"` 僅限該子程序，不在舊目錄寫結果。不同版本同名模組按程序隔離，記錄實際載入的檔案摘要。

- ViT 用 [tri 4841f6ea](https://github.com/kuo1234/time-series-research-discovery/commit/4841f6ead653b90b6573fee5dd7906f076c95838) 的 `tri_validation/driver/predict.py` 與 `scores.py`。對一條 x 重用 `compute(key, x, weights, eu, scratch, 16)` 的兩種視圖與 `scores.project`，每條使用獨立暫存。窗長 240、步長 60、原 batch 16、FP32、TF32 關，原記憶、索引、尾段外推及非有限網格處置保持不變。保留 A、B 原索引與 D000 本格讀法。新產 29 路時做 `scores.validate` 並記網格例外。五路均須為長 T 有限數。
- 長序列先按最長 T 做無標籤容量檢查。可在磁碟暫存 token 或分塊投影，不能把每塊當獨立序列重新求記憶、正規化、EWMA 或門檻。若沿用多機，先用相同無標籤輸入比對點分與段峰。記錄環境及各機分工。區間或候選不一致時回到基準機，不能按分數選主機。
- CPU 沿用 [edfcc627](https://github.com/kuo1234/time-series-research-discovery/commit/edfcc62793975e5aac13017b3f2fb9ee16e8c808) 的 `neural_fusion/driver/{nf,data,infer,registry}.py` 與[原呼叫順序](../../paper11_benchmark/run.py)。模型輸入順序為 `A, B, D000, local_P, overview_P`。神經輸入由 `data.model_input` 做全條 Z 及裁切。`infer.setup()` 後載入凍結權重，用 CPU FP32、eval、batch 1、單執行緒，`infer.run` 各模型每條只跑一次。N2 檢查 p＝d。所有方向使用相同未平滑 d、p。
- 若附 FULL，用 [f2f88625](https://github.com/kuo1234/time-series-research-discovery/commit/f2f886257e555685bc51ccd8c4da20952566a168) 的 `tri_v2/driver/detect.py` 最終警報。不能用 X、U、二元遮罩插值或投票生成它的排名。若有完整 p7，只取 26011 定位頭，核對原 3、6、9、12 層輸出與末層等價。沒有就明列未納入。

## C　封存兩方向分數、三檔警報與段內候選

**先完成全批預測與 [CPU freeze](CEILING.md)，再讀真值計分。** 與原驅動的接法如下。`pts` 是單條點分字典，`models` 為已驗證的模型字典。回傳值給原機寫檔器，空段也要存鍵。

~~~python
def predict_u(pts, models, nf, data, infer, np):
    learned = {}
    for name, model in models.items():  # N2, N6, optional N4
        d, p, _ = infer.run(model, data.model_input(name, core=pts))
        if name == "N2":
            np.testing.assert_array_equal(d, p)
        learned[name] = (d, p)
    scores, alarms = {}, {}
    for direction in ("F", "Bi"):
        free = nf.free_scores(pts, direction)
        for method in ("N0", "N1"):
            h, loc = free[method]
            scores[method, direction] = h
            alarms[method, direction] = nf.alarms_from(h, loc)
        for method, (d, p) in learned.items():
            scores[method, direction] = nf.smooth(np.asarray(d, dtype=np.float64), direction)
            alarms[method, direction] = nf.learned_alarms(d, p, direction)
    return scores, alarms, learned
~~~

- N0 的 H 為 `s(A)`，定位取原 A。N1 的 H 為 `Z(s(A))+Z(s(B))`，定位取 `nf.U(pts)`。N2、N6 的 H 為 `s(d)`，用未平滑 p 定位。禁止把 p 當 H、做 sigmoid 或重複平滑。F 使用 `ewm(span=max(1,T//100),adjust=True)`，Bi 正反對齊平均。
- `alarms[method,direction][alpha]` 是閾值與 `(a,b,peak)` 清單。以原全條 H 的平均加常態分位數乘母體標準差，嚴格大於才陽性。連續陽性合成最大半開段，段內平手最早。作者閉區間換為 `[a,b)`，驗 `0 ≤ a ≤ peak < b ≤ T`。N0 F 與釋版內建平滑、N0 Bi 與關閉內建平滑的同一 Bi 曲線核對。可用原 `detect.predict` 時也核 N1＝X。每條保留連續 H、三檔遮罩、區間與峰的獨立 SHA-256，註明 dtype、形狀、時間軸和序列化格式。
- 從固定 N2 Bi 0.1 產 `predictions.jsonl`，照[第 1 步](CEILING.md)封存。每條含零段的記錄，與原 N2 段及峰逐一重播吻合。保存全部輸出摘要、候選封存摘要與時間。任何改動須記錄原版與理由。

## D　開標後先完成官方 U 表，再補固定檔

1. 對每條用相同 x 取一次 `w = window_for(x)`。沿用 `find_length_rank(x.reshape(-1,1), rank=1)`，125 也照收。先記錄官方 `get_metrics(H, y, slidingWindow=w, pred=None, version="opt", thre=250)`，逐檔輸出 `file,Time,AUC-PR,AUC-ROC,VUS-PR,VUS-ROC,Standard-F1,PA-F1,Event-based-F1,R-based-F1,Affiliation-F`。後五項用標籤尋找門檻。官方 Time 記錄實際推論秒數，拆出共享編碼、各頭推論與計分時間。使用快取要標示，不以讀檔時間冒充端到端推論時間。
2. 以官方清單左接結果，每方法每方向都須完整 350 列，從同一份結果排除凍結 71 條得到 279 列，不另跑、不另選預算。官方例外依原腳本記九個零並留錯誤，不能用它通過驗收。保留非有限與未定義狀態，不假裝為有效零。舊官方腳本發現已存 `.npy` 會跳過，續跑後必須從名冊重新組表。先存兩表的檔案等權結果與摘要。
3. 對每檔、模型、方向將三檔封存段填成同長有號二元遮罩（半開段用 mask[a:b] = 1），再用[逐條評分函式](../tsb_score.py)的 `score_series(method,y,w,H,masks)`。`masks` 的鍵用 float，FULL 的 H 傳 None。保留 4 個排名、5 個真值選檔、每檔 8 個固定指標的鍵。可直接重用第 1 步已核對的相同官方九項，只再呼叫 `get_metrics_pred`。單類與空警報依舊規格另列狀態和分母。固定檔無定義的指標不得補零。測試集主排名沿用官方全名冊，禁止套舊計畫的等群宏平均。
4. 各群同檔合計作者 TP（每個相交配對一次）、FP（完全未碰到的警報）、FN（完全未覆蓋的真事件）。`F1=2TP/(2TP+FP+FN)`，分母為零依舊規記 0 並註明。每群從三檔中取最大 F1，平手列出全部並按 0.1、0.01、0.001 順序展示，再對該範圍實有資料集等權。另用最大一對一配對數計 TP，兩側未配數計 FP、FN，獨立選最佳檔。報重複 TP、整條全漏、純正常觸發、誤標正常點與正常分母。
5. 真事件取清理後 y 的最大連續陽性段，含首尾陽性。每件只計一次覆蓋與標中。逐寬、逐檔對 N0 同方向同 α 列皆中、新得、失去、皆未中。把舊標中失去分為未覆蓋及仍覆蓋但峰失準。記錄上游末端事件實作的差異，保留官方值。D、C 與作者計數一律用完整半開座標。用 D 表中的 N2 警報數、短事件母數、覆蓋、峰數核對 [CPU score](CEILING.md) 的同一批欄位。

## E　直接配對與穩定性

兩個範圍各自運算。所有有曲線的方法各對 N0，N2 加對 N1 和 N6，做同向 VUS-PR、同向作者 F1-max。另列各自 Bi 減 F。固定 0.1 比作者 F1、Standard-F1、R-based-F1 及 VUS-F，可用時另列 FULL。每個比較先對齊鍵並報雙方有效、共同有效和缺值原因。主判覆蓋整個正式名冊。缺主要分數時不可只取共同有效子集放行。

- 依資料集名稱 UTF-8 排序。各範圍重設 `numpy.random.Generator(numpy.random.PCG64(4218402))`，一次產生 `integers(G, size=(10000,G))`。G 是該範圍實際非空資料集數。所有方法共用同一抽樣表。相同資料集重抽到幾次就計幾次，不能以集合去重。
- 若群 g 的逐檔差合計為 `S_g`、檔數 `n_g`、本次抽中次數 `m_g`，VUS-PR 差為 `100 × Σ(m_g S_g) / Σ(m_g n_g)`。作者 F1-max 用 `100 × Σ(m_g ΔF1max_g) / Σm_g`。固定檔作者 F1 也以群等權，其餘逐條固定指標用共同有效檔案等權。不能將兩份獨立區間相減，不能對片段或點重抽。
- 報 2.5、97.5 線性百分位，逐一移除來源後重算原權重與差、最差群、勝平負、有效次數。指定種子下的穩定領先按[計畫第 3 節](README.md)判。主比較缺群或刪後無分母就不宣稱穩定。FP、FN、精確標中是同檔原始計數，不從作者最佳檔拼接。
