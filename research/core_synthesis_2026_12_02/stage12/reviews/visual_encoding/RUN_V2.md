# V4 v2 ｜ lab 執行與回傳清單

[研究問題、試次和判定](PLAN.md) · [收分程式](v2/lab.py) · [驗收與封裝](v2/bundle.py) · [CPU 測試](v2/check_v2.py)

**請跑一輪固定收分。** 先做 `prepare` 和 `g0`，確認資源可負擔，再跑 `g1`、`g2`、`pack`。成功後只需交回 `return_v2/` 內的全部檔案。程式沒有上傳、開標或訓練步驟。不要另選最佳窗、重抽底圖、加入 RGB、週期估計或其他專家。這份操作單用既有 lab 的路徑與權重，雲端已核對 CPU 夾具，實際 CUDA 與上游環境由 G0 驗收。

## 1. 先確認 lab 資源

- Linux、Bash、Git、GNU tar／split／sha256sum、flock，使用 lab 原有 `~/explore_2612/S7_SRC_RERUN/venv/bin/python`，建議 Python 3.10+。維持原版 NumPy、SciPy、pandas、Matplotlib、Torch、OpenCLIP 和 CUDA。單 GPU、單程序、執行緒 1，Torch 配置上限 25% 顯存。若原環境需排程，先取得同一型號可用 GPU。
- 既有 `~/explore_2612/S12_PERIOD/{src,model.pt,pinned,deps}`，上游 `0be0fc5`，權重 SHA-256 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`。保留原上游版號標記或 Git 資訊。不下載新權重。
- 原 DEV `~/explore_2612/S7_SRC_RERUN/core/S4_BENCH/data/series/<key>.npz`，key 為 ID 的 SHA-256 前 24 碼。只讀 id、x，校驗展平轉 float64 的原始位元組。若仍有 `~/explore_2612/S12_R01/{scores,e1,repair}/`，請保留到封裝，便於比對舊 B0。舊快取缺失會記錄，不需為此重跑舊實驗。
- 最長 ID 有 14,997 視圖，單份 FP32 token 約 11.3 GiB。PCW 兩份暫存約 22.5 GiB。建議至少 32 GiB 可用 RAM、工作區 50 GiB 可用空間及 25,000 個可用 inode。預留依實測調整。可設 `export V4_SCRATCH=/已有的本機暫存目錄` 將 PCW 暫存分開。峰值與工時依 G0，勿由圖數推算每秒吞吐量。

## 2. 從現有 repo 根目錄取出固定版本

以下抓兩個 Git 物件，保持現有工作樹原樣。新增程式那一版即本次 v2，請對照 PR 留言的完整 SHA。若本地為淺層 clone，須先補足其歷史。研究提交供應 PR 缺少的 S4、S7 相依程式。只在**首次**建新目錄執行。

```bash
set -euo pipefail
v=research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding
git fetch --no-tags origin research/core-synthesis-2026-12-02
git fetch --no-tags origin refs/pull/123/head
pin=$(git log -1 --diff-filter=A --format=%H FETCH_HEAD -- "$v/v2/stage.sh")
test -n "$pin"
echo "$pin"
run="$HOME/explore_2612/S12_V4_V2"
git show "$pin:$v/v2/stage.sh" | bash -s -- "$pin" "$run"
cd "$run"
sha256sum --quiet -c SOURCES.sha256
```

`PIN` 依序記錄 PR 提交及 `6dd01a6eb2e307d9a23e4ad6d2c418cf4d1d168b`。若只想先做本機 CPU 核對，在 Git 可讀兩提交的環境把 run 設成空閒新路徑，進入該目錄後以裝有上述 CPU 相依的 Python 執行 `MPLBACKEND=Agg python -Bu check_v2.py` 即可。不需任何 lab 資料、權重或 GPU。只需 CPU 時到此為止。

## 3. 準備與 G0

在 lab 已配置 GPU 的工作階段使用下列命令。每段命令均由同一個 run 目錄執行。使用 `tee -a` 留下失敗與續跑紀錄，`pipefail` 保證程式失敗時停止。

```bash
set -euo pipefail
cd "$HOME/explore_2612/S12_V4_V2"
bash job.sh prepare 2>&1 | tee -a prepare.log
lock=$(cat out/LOCK.txt)
bash job.sh g0 "$lock" 2>&1 | tee -a g0.log
```

`prepare` 先跑 CPU 夾具，再核 559 條輸入、軟體、CUDA、上游與權重，生成 `out/manifest.json` 及其 SHA-256 `out/LOCK.txt`。固定名冊雜湊為 `7e1cd77c57cc890f9c923a9046415bbcf63234a81d4509728c86d38e35449833`，與個別機器的 lock 用途不同。後續每階段重驗程式清單與 lock，GPU 階段另驗環境、x30 與讀出。

`g0 PASS 40` 才續跑。40 份包含最短與最長各五條 × 四臂，未讀事件。B0 必須通過獨立 S7 近鄰與點分重播。各任務 JSON 包含繪圖、編碼、PCW、近鄰與回填秒數、程序累計最高 RSS、該任務 Torch 峰值配置與暫存估計。估工時請分開看長短 ID、繪圖方式及合法配對數。若資源足夠不必等我回覆即可接續。若需先評估工時，只回傳 `PIN`、`out/manifest.json`、`out/g0.json` 及 G0 的 40 個 `out/scores/*.json`，並註明「僅 G0」。

## 4. 完成收分和封裝

```bash
set -euo pipefail
cd "$HOME/explore_2612/S12_V4_V2"
lock=$(cat out/LOCK.txt)
bash job.sh g1 "$lock" 2>&1 | tee -a g1.log
bash job.sh g2 "$lock" 2>&1 | tee -a g2.log
bash job.sh pack "$lock" 2>&1 | tee -a pack.log
(cd return_v2 && sha256sum --quiet -c SHA256SUMS)
```

|入口|工作|通過時|
|---|---|---|
|g1|依序執行 G1A、G1B，各跑 B0、V4、V1、V3、V4mask|`g1 PASS 9760`，其中 8,480 份單事件與對照、1,280 份雙事件與配對|
|g2|559 條固定 DEV × B0、V4、V1、V3|`g2 PASS 2236`，首次正常會重用 G0 40 份，另算 2,196 份|
|verify|可選 CPU 單獨驗收，`bash job.sh verify "$lock"`|11,996 份唯一任務。逐檔雜湊、欄位、dtype、形狀、有限性、參考幾何及回填重播一致|
|pack|內含 verify，用白名單串成 tar，按 1,500 MiB 分片及驗 SHA-256|印出 `Return return_v2/`，拒絕覆蓋已完成封裝|

**中斷時重跑同一階段即可。** 沿用原 `lock=$(cat out/LOCK.txt)`，例 `bash job.sh g1 "$lock"`。同目錄限一個寫入程序。已封存且指紋相符的任務跳過，只有尚未封存的部分重做。若在同一合成底圖中途續跑，可能重建該底圖的乾淨特徵，核像素與 L12 指紋後才使用。不要跨 lock 搬分數或改寫舊收據。程式、權重、GPU 型號或環境改變須另建目錄，保留前一輪。

**遇錯先回報。** 提供 pin、階段、任務 tag、lock（若已產生）、錯誤前後約 40 行與該階段已完成數。先遮蔽私人路徑及機器資訊。若是 OOM，加可用 RAM、VRAM 與暫存空間。若是上一階段收據、SHA、座標、重播或非有限錯誤，停止後續，不刪除壞檔或放寬條件。不要直接重跑全量。

## 5. 只回傳這些

請回傳 **`return_v2/` 全部內容**，附上本次 pin、lock、耗時、是否中斷或調整過環境。可用可存取的下載連結。不必再壓 ZIP。若要放公開 pre-release，先確認 DEV 衍生分數可公開，否則用私人檔案管道。完整目錄應有

- `VERIFIED.json`，列出 lock、各階段雜湊、試次和總數。
- `SHA256SUMS`，覆蓋上述摘要與所有分片。
- `v4-v2.tar.part-000` 起的**全部連號分片**。不得只交第一片或最佳臂。

分片中含 `PIN`、`SOURCES.sha256`、`out/manifest.json`、`out/{g0,g1,g2,VERIFIED,PRIOR}.json` 與 `out/scores/<四位名冊序號>_<臂>.{npz,json}` 各 11,996 份。使用 manifest 的 rows 零起算索引反查任務。`PRIOR.json` 列舊 R01 B0 逐條最大點差或缺檔原因。`VERIFIED` 指封裝完整，歷史對帳和效益判定仍由審查端完成。

|NPZ 欄位|形狀與類型|用途|
|---|---|---|
|starts、refs、legal、k|各為 int64，長度依序 N、m、N、N|絕對編碼起點、參考窗索引、合法數及 x30 除數。N 是編碼窗數，m 是參考庫大小|
|grid|N×225 FP32|白化及近鄰後的 patch 距離，供全景、共同讀出和定位分析|
|vectors|N×240 FP32|拼接前回填，供反轉、分段、換帶和逐點重播|
|points|T FP32|正式逐點分數，供全部選窗、峰距與負擔重播|
|pixel_changed、l12_rms|只限合成，N×225 uint16、FP32|同底圖、同臂每格改變的像素數與白化前 896 維特徵差的均方根|

每份 JSON 綁定輸入、像素、L12 和 NPZ 雜湊、容量 C、運算時間及資源。請勿另附原始序列、真實標籤、影像、整批 token、模型、個人目錄或完整主機日誌。收到後我會從這些中間量重播所有診斷，按 [v2 計畫](PLAN.md) 交付結果。
