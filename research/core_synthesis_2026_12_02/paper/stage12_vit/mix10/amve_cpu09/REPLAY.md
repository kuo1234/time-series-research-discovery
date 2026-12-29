# CPU09 重現、驗收與成本

[主表](results/held.csv) · [封存](results/seal.json) · [逐片成本](results/cost.json) · [檔案摘要](SHA256SUMS) · [公開彙總釘選](PUBLIC.json)

從本目錄執行。標準庫快速核對會檢查摘要及跨表關係。完整重現需 Linux、Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0，使用和封存時相同的平台及浮點函式庫最穩妥。沒有使用 GPU。原機公開彙總的下載與合成重播互相獨立。

```bash
python3 -IB verify.py
bash replay.sh /path/to/persistent/amve09
```

第二條同時是**續跑指令**。請用可持久保存、只供本次重播的工作目錄。已完成的預測片只核摘要、索引與結構，缺片才重新計算。正常校準和彙總驗證會重新執行。另有 `python3 -IB public.py /path/to/aggregates --download`，透過 GitHub CLI 僅取公開 Git blob；備妥檔案後移除 `--download` 可離線驗算。也可將該目錄當作 `replay.sh` 的第二個參數。沒有存取真實逐檔資料。

## 入口與順序

1. [world.py](world.py) 與 [rules.py](rules.py) 分別負責七路分數生成、只看分數的決策。[pipeline.py](pipeline.py) 檢查 [LOCK.json](LOCK.json)，跑獨立正常尺度、校準、第 2、3 階段分片。母波編號只在生成及排批端使用。每片 16 根，每根 64 版。先寫臨時檔，完成刷新後再原子換名。實體檔為 ASCII SHA-256 一行再接 gzip 壓縮的 JSON，對外只提交摘要。
2. 每片固定名稱、版本、階段、起始母波、校準摘要和分數內容鍵。拒收額外檔名、重複 JSON 欄位、重複預測鍵、錯片、損毀及衝突覆寫。以 128 根為一組，每次從每根取一版，循環 64 批，每一版恰出現一次。雜湊包含批次索引、全部臂的每一個中心和順序，原始分數與標籤不寫入 Git。上傳後以版本控制的摘要作外部比對，沒有數位簽章或防系統管理者改動的保證。
3. [score.py](score.py) 先重建校準值、核全片及全部分配承諾，再依新程序產生事件及逐件集合比較。主要計分採中心落點。`touch_s` 才是五點聯集觸及數。所有 CSV 依固定欄位順序重建，遇到原有表不一致立即拒收。[checks.py](checks.py) 做小域窮舉、獨立均值驗算、故障與同伴測試。[diagnose.py](diagnose.py) 只用已封存結果作事後歸因及分布反例。
4. [replicate.py](replicate.py) 按 [REPLICA.md](REPLICA.md) 額外產生 32 片留出及 1 片公開模擬。[replica_score.py](replica_score.py) 讀 [第二道封存](results/replica_seal.json) 先核全片，才計強專家結果。[public.py](public.py) 只用標準庫讀原機公開彙總，將 36 個模擬計數與自製實作比對。
5. `--hours` 控制主預測腳本的排程，預設 6 小時內停止新增批次，已發出的片會跑完。完整重播各階段仍受執行器時間限制；若中斷，重新給同一目錄即可。`--workers 1` 可個別提供給兩個預測腳本。此任務不為湊足時長重複運算。

## 成本與實測故障

|工作|實際牆鐘秒|CPU 或記憶體記錄|
|---|---:|---|
|小樣 12 版|0.090|在主預測時間內，未計分|
|主預測與封存|113.30|40 片合計 worker CPU 352.06 秒，worker 峰值最高 48,552 KiB，片檔合計 6,293,069 bytes|
|主開標、分桶及重抽|32.95|峰值 385,252 KiB|
|幾何、竄改及第一輪變形|15.90|峰值 53,004 KiB|
|事後路徑、反例、128 檔變形|12.91|峰值 200,716 KiB|
|原機規則重現 33 片|37.72|worker CPU 139.29 秒|
|原機規則重現計分|10.49|user CPU 10.24 秒|
|另驗單片續跑|16.10|工作副本保留 39 片，只重算 s3-496，與原片逐位元一致|
|另驗完整斷點指令|74.09|重用 73 片，重算計分與驗證，各張表一致|

本機 cgroup 可用 4 CPU，預測最多 4 workers，BLAS、OMP 各 1。各段有重疊，表中時間不可作端到端推論延遲相加。未包含下載、閱讀或撰寫時間。計時檔保留首跑觀察值，不要求其他機器重現秒數。摘要包含程式、版本、規約、彙總及兩份封存；研究解讀文字由 Git 固定。

## 查表

- [dev.csv](results/dev.csv) 與 [held.csv](results/held.csv) 的 `i/s/l` 為單點、短、長。`den/hit` 限 Bi 完全未覆，`all` 為含碰框事件分母，`D` 為固定舊點所中，`vs_D` 是不重計 D 命中的新增。`spill` 包含已碰框事件，`spill_new` 為 D 沒中的部分。`repeat` 含與 D 重複及追加內重複。`normal5` 是五點窗內正常點總和。
- `gain/lost` 預設對 G_HARD。`eq` 對逐檔 E 前綴，`e2` 對固定 E2，`paired` 在 POOL 對 RAW_POOL、ALT_FIX 對 E2、ADD 對相同百分比 RAWADD，其餘對 G_HARD。`lost_any` 是失去任一原長件的檔數，`ref_long` 為有參考長命中的檔數。`up` 指相對 G_HARD 的正常中心增加檔。
- [buckets.csv](results/buckets.csv) 多種分層互相重疊。`short_width` 和 `dense` 只選短注入檔，統計該檔所有未覆事件。`long_phase` 和 `occupancy` 只選長路注入檔。`interaction.csv` 另限原長目標實長至少 61。分母不一時不可直接相加。
- [intervals.csv](results/intervals.csv) 各召回和一般成本欄為相對 G_HARD 的差值。`clean_rate` 為絕對觸發率，`risk_*` 為有相應參考長命中條件下的毛損比例。`zero` 是分母為零的重抽次數。`family.csv` 的 `only` / `leave_out` 是該族／去掉該族後由總分子和總分母重算。`no_D_loss` 的 0/0 保持 NA。
- [checks.json](results/checks.json) 的 `first` 列首個變動簡例。[fullbatch.json](results/fullbatch.json) 以每臂逐位置清單是否改變為單位。主分片只保留已定排序的短清單，變形補查替換同伴後重作分配，不把重複樣本當成新母波。
