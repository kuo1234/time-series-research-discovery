# 原機執行與接線

本包提供可讀原機 NIGHT16 快取的盲算原型、開標後函式、合成探針和測例。完整原生計分、工作排程、合成封存及報表仍須原機接線。所有 NIGHT17 測例與實驗由原機執行。舊版程式保留原樣，建議在相鄰的新工作目錄完成適配。先讀 [規約](PLAN.md) 和 [驗收](RETURN.md)。

## T0　環境與盲算

使用原機 NIGHT16 Python 3.11+ 科學運算環境，NumPy、SciPy、pandas 與原計分套件版本不動。執行處為本包 `night17_plan`，BASE 指向原機有私有快取的 `night16_all870`，WORK 設成新的私有輸出路徑。不要把公開的結果包當成私有快取。若歷史快取需重建，是否沿用由原機決定。變更摘要須先逐值查明原因與記錄對應，再更新副本的 PINS、重新封存，切勿跳過校驗。

```bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${BASE:?set absolute path to private night16_all870}"
: "${WORK:?set absolute path to new private work dir}"
mkdir -m 700 "$WORK"
python3 -B test17.py -v
python3 -B seal17.py "$BASE" "$WORK/smoke" both smoke
python3 -B seal17.py "$BASE" "$WORK/rank" rank full > "$WORK/rank.log" &
rank_pid=$!
python3 -B seal17.py "$BASE" "$WORK/loc" loc full > "$WORK/loc.log" &
loc_pid=$!
wait "$rank_pid"
wait "$loc_pid"
sha256sum "$WORK"/{rank,loc}/{freeze,sealed}.json
```

記憶體或 I/O 有限可用單一 `python3 -B seal17.py "$BASE" "$WORK/both" both full` 取代兩個 full 工作。不可覆寫舊輸出。smoke 每路取匿名鍵順序前兩筆，只驗格式。每次 full 正序寫入、反序重算，比對全部曲線 bytes、dtype、形狀與交換決策。比對的是數值和決策，建立時間不同的整包檔案不要求同 SHA。

[seal17.py](seal17.py) 直接鎖定 A `freeze_public.json` 的 visual、deep、overlap、new 四個摘要。各檔用途如下。

|私有檔|用途|
|---|---|
|`visual.json`、`visual/<k>.npz`|870 份 d、fine、local、c、c2、ink、boxes，重疊 350 另含 deep|
|`deep_seal.json`、`maps/<k>.npz`|另外 520 的 w240 與長度 ≥2640 時 w480，沿用原映射與逐點最小融合|
|`{overlap,new}/sealed.json` 及同目錄 `<k>.npz`、`<k>.json`|舊曲線 M2、J14、R_TAPER 與 CTX 的實際起點、標點|
|只供核驗的 `centers.json` 與舊 D0 窗、舊預測摘要|由原機隔離核對 D0 中心 12,367 枚與窗逐位一致，推論不讀真值或來源|

補跑本包未代辦的整合測例。每種長度至少抽一個可用樣本與 `night08/routes.py` 的 backproject、`night15_plan/rank15.py` 的 smooth、`alarm13.top` 對齊。驗證檔尾補窗、兩種深圖、相同 c/c2、全同分、k=0、無母框、少窗、跨窗間距、原有某窗零枚、長段恰為 60／61／62、檔首尾、空退回。故意改動輸入副本一位、少一鍵、重複一鍵、切換 lane，均應拒絕。保留例外原因。每一個舊輸出都走回歸，禁止刪失敗檔湊足分母。

## O　封存與開標

1. 在隔離預測環境只提供上面預測所需檔。確認實跑 350+520、rank 與 loc 鍵集合一致、每鍵七條新曲線、九個新定位清單、反序 870/870。雜湊舊輸入、程式與本機修改、官方四清單、方法順序、三項主比較、評估器、原生依賴與輸出清單。
2. 在 #128 先貼不含私有鍵的合核 SHA、UTC、執行版本及偏差清單。開標入口核對公告摘要、時間順序與封存檔再掛載真值。新種子 GPU 線另行封存。遇到不一致停止該線，標 INVALID，保留原紀錄，改版重封。不能在看過結果後補稱事前規約。
3. 這是對已曝光資料的流程隔離。若缺未見面板，CONF=NOT_RUN。若無相同資料處理、切分、平滑、原作評分與扣款方式的 ViT4TS 原作收據，列出差件，不得以 M2 改名。

## N／A／L／Q　原機必須修改的接點

以 197f2fb8 的 `night16_all870/score870.py`、`report870.py`、`audit870.py` 為參考，另建 NIGHT17 執行入口、獨立輸出和快取鍵。請勿原樣啟動舊入口。以下程式段示範單檔接線，變數由原機在核對 SHA 與開標後提供。

```python
from rank17 import NEW
from post17 import outside_audit, rank_audit
from review_cases import Events
from evidence16 import alarms

# old_curves and extra are already pinned private arrays from the two runs
assert tuple(old_curves) == rank16.NAMES and tuple(extra) == NEW
curves = {**old_curves, **extra}
assert len(curves) == 24 and all(v.shape == y.shape for v in curves.values())
truth = alarm13.Truth(y.astype(bool), centers)
table = alarms(curves, truth, alarm13, score14.threshold)
assert len(table) == 720
meta = old_meta["outside"]
events = Events(y.astype(bool), boxes, meta["first"], centers)
loc, swap_upper = outside_audit(events, meta["output"], loc_meta["outside"])
assert len(loc) == 21
# vus maps each arm to this file's native VUS-PR. Run after all scores exist.
ledgers, ceilings = rank_audit(y.astype(bool), curves, vus)
```

- **N 排名**　沿用 `judge13.native`、`rankwork.evaluator`、`native16.validate`、同一評估窗 w、原始浮點曲線、opt-250 及 PointF1 正規化。按原始真值摘要、檔案綁定、w、曲線 bytes 與 dtype、評分版本確認快取。保持 17 份舊收據可追溯，新增七份對 870 全做。舊 worker 的 `if ... u350: continue` 和 `read_rank` 的 U350 舊帳捷徑不能用於新臂。新快取分開，不能用臂名當曲線鍵。逐相異曲線有 opt-250 核對，同檔同曲線才可共用。另在六層各取最短、中位、最長檔，長度排序後同長依固定匿名鍵，索引 0、(n−1)//2、n−1，逆序無快取抽驗 18 × 24 = 432 筆。六層為 U350、四個 New472 來源、Tuning48。
- **A 警報**　24 × Bi/CAP240 × .1/.01/.001/points/boxes_points × M2/J14/R_FLOOR 三基準，共每檔 720 列。去除只報 R16 的篩選，報所有相對 M2 的結果及主臂相對 J14、R_FLOOR。`attest17.trace` 補齊四個固定／等點條件的平滑峰與原分峰證明，其他讀出、交叉框峰試驗及長度、密集、成本報表由原機補。`boxes_points` 的混合權重要保留，不能冒充未回退曲線。每檔讀完立即彙總，原始座標不上傳。
- **L 定位**　舊 `outside` 寫死四臂。用 `outside_audit` 產生原四臂與 C17 三臂，K=1/3/5 共每檔 21 列。舊 12 列須逐值回歸。額外用 `Events.dense` 跑 alarm13 與 connected 兩個定義，列 D0 聯集。保留交換機會表，補上從機會到視覺門檻到實際得分的漏斗。十窗 MILP 用原 `capacity16.upper`，無服務與求解失敗分開。
- **Q 上限與統計**　舊報表的 17 臂、510、12、520、5,950 等固定驗收常數只可留給舊版回歸。新表由實際 roster 生成。以每檔 24 個原生 VUS-PR 送進 `rank_audit`，只在開標端保存逐件紀錄。上限解不得提供給盲選。跨來源重建方法見 [回傳](RETURN.md)。

## G　可同步交給 GPU 主機

G17a 在原機按 `night16_recheck/ties.py` 載入已封 `raw`，主臂取 `raw[0,:,0]`，起點與回傳點均為原序列零起算。G17b 由原機接好既有 G16 引擎與 `gpu14.setup`，固定解析度與權重。預測進程只取得匿名化影像輸入，fixture 的事件資訊只留評估端。

```python
# Synthetic examples only. Use probe17.SEEDS and fixtures on the preparation side.
from probe17 import infer
from locate17 import plateau

maps = infer(x, gpu16, eng, encode, "cuda")
base = gpu16.readout(maps["G16"])["G16"]
for name, stack in maps.items():
    own = gpu16.readout(stack)["G16"]  # L4 four-phase median for this map
    for window in (base, own):
        for rule in ("early", "mean", "isolated", "pair"):
            for paid in (1, 2):
                pts = plateau(stack[None, ...], window["start"], paid, rule)
                # Write decisions with arm, window source, rule, budget and strength.
```

先測原路徑 `gpu16.infer` 與本包同圖 G16 圖面、座標、讀出逐值一致。既有 `gpu16.readout` 會返回多種圖，取鍵 G16 才是目前輸入的四相位 L4 中位數。固定窗時用**該臂在該窗**的最大中位秩判斷拒答，封存各自 dev 門檻。另起同成本兩窗試驗時先固定第一窗，在不相交起點中以相同選窗規則取第二窗，只給每窗一枚且跨窗仍需滿足間距，必要時第二窗跳過距第一枚不足 3 的點。報無合法解。每例每遍共用 192 張前向，額外重畫、重播與回歸另計。煙測、dev、holdout 不混算。
