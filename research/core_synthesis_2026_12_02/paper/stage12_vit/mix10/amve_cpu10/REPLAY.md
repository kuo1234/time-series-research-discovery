# CPU10 重播與資料字典

[研究報告](README.md) · [主規約](PLAN.md) · [程式鎖](LOCK.json) · [檔案雜湊](SHA256SUMS) · [資源紀錄](results/resources.json)

## 執行

在本目錄用 Linux、Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0、cgroup v2 執行。系統需能讀取 CPU 配額。版本沿用 CPU09 鎖定的環境，逐位比對亦受平台、浮點庫和壓縮庫影響。使用單執行緒 BLAS，預測最多四個程序。無 GPU、權重、網路或私人資料依賴。

```bash
python3 -IB verify.py
bash replay.sh /path/to/persistent/amve10
```

第一條只需標準庫及同一份 checkout 的 CPU09 目錄，驗所有結果摘要、程式鎖、開發選擇、跨表恆等式、舊臂對照、實際命中保留與判定。`pass: False` 是研究假設未通過。核對程式本身應正常結束。第二條會用同一份完整 checkout 重建預測，逐片比原承諾，重算表格並要求位元一致。用空的可寫外部目錄開始，重跑同一指令可續算。不要用 `-O`。程式拒絕改寫內容不同的已封存結果，請保留原 `results/` 和 CPU09。工作目錄的預測分片可由種子重建，不需上傳。

- 重新計算 CPU09 歷史位置承諾屬選做。按 [CPU09 說明](../amve_cpu09/REPLAY.md) 先備妥其 `work/` 與 `replica/`，再執行 `python3 -IB prior.py /path/to/persistent/amve09`。標準重播只需已提交的 [32 片位置摘要](results/prior.json)。`old` 從原合成母波重建全部四套位置及順序並核摘要，另比上輪兩張總表。
- `predict.py` 對主面板採固定分片、原子寫入、內外 SHA-256、身份順序、完整幾何、分數和形狀核對。`integrity.py` 在暫存目錄注入缺片、多片、位元破損與片號交換，並重新算出唯一缺少的一片，比對原檔。已封存的片不會自動用不同內容覆寫。若在陌生平台不一致，請留存差異。
- 主預測 88 片，分階段牆鐘合計 397.94 秒，工作程序 CPU 1,471.835 秒，單一工作程序觀察到的最高 RSS 為 49,152 KiB。額外正常校準約 40 秒，跨背景預測約 42 秒，最後反證預測約 68 秒。這些是首輪預測量測，不含開標、重抽、驗收與撰寫時間。`resources.json` 是原執行紀錄，重播不要求時間一樣。
- 主臂開發前固定 [預測](predict.py) 和 [選擇](select_arm.py)。[正常根](results/cal.json) 與 [開發根](results/dev.json) 封存後提交 [選臂紀錄](results/choice.json)。新留出、偏移及舊重播各自釘選選臂雜湊。`evaluate.py` 讀完封存才用 `world.events` 還原身份。合成器產生圖時需要事件幾何，送出函式只讀匿名圖、已鎖位置與正常參照。研究者可讀生成規約，這是程式層隔離，沒有第三方保管盲底。
- `shift_trial.py` 與 `last.py` 採新的根及獨立雜湊，程式中抽樣對照原計算。開標由 `shift_score.py` 與 `last_score.py` 執行。主要結果封存後才設計的實驗，只用於反證。

## 表格怎麼讀

`dev` 為開發，`new` 為唯一主留出，`shift` 為偏移，`old` 為上輪重播。二次測試中的 `base/gain/wide` 是同一批底圖套三種背景，`wide` 指 240 點寬平台，與主生成器的高變異背景族 `wide` 不同。新抽樣用 `last_` 前綴。各面板禁止相加當獨立檔數。

| 表格 | 意義 |
|---|---|
| [locked](results/new_locked.csv) | `sent/fp/empty/fp5` 是舊補窗，不含固定 D。`actual_*` 含 D、碰框及舊補窗，`old_s/i/l` 只取完全未覆，`old_lone` 為只靠原短路找到的長件。`miss` 為剩餘完整長件，`strict/loose` 是幾何可達，`pool` 是十二種最高點的聯集，僅算 HARD。|
| [retention](results/retention.csv) | 獨立重算追加前後逐檔真值區間的身份。摘要包含母波、版本、D、各舊中心和五點窗邊界。`shifted` 是舊位置或次序改變的檔數。|
| [paired](results/new_paired.csv) | 左欄為開發所選臂，`ref_` 為 FILE。`dynamic` 各自拒答，`own_count/reverse_count` 共用左／右送檔，`both_pass` 取交集，`every_legal` 所有可送檔。`gain_*/lost_*` 是相對右方額外命中的逐件得失，`up/five_up` 為左方花更多正常點的檔數。|
| [scan](results/new_scan.csv) · [matched](results/matched.csv) | 前者列 12 × 22 種入口，後者列同條件對 FILE 的同檔與異檔比較。`FIX.35` 指未校準的 ≥3.5，其他尾碼為千分位，0 為正常最大值且採嚴格大於，並無零風險保證。|
| [strata](results/new_strata.csv) · [routes](results/routes.csv) | 依背景族、長度、紋理、注入類型與持續度分層。`duration` 的 `-` 為無長注入，`kind` 是生成分支。`moved` 只比較兩個新候選坐標，`clean_silent` 是原本沒有舊補窗的正常檔新觸發，`no_supplement` 為全檔無補窗，兩者都不計 D。|
| [budget](results/new_budget.csv) | 每 128 個不同根組一批，每根每版使用一次。分數減本臂門檻排序。`forced` 付滿各批同額，`refuse` 保留通過本臂門檻的部分。共享額度依賴同伴，不享有逐檔不變性。|
| [intervals](results/new_intervals.csv) · [joint](results/joint.csv) | 前者為固定校準的根級重抽，`d_recall` 分母為剩餘長件，`d_active` 分母為正常檔，其他差為每檔，`drop_*` 為移除一族的點估。`loss_legacy` 是按追加構造設的零基準，實際確認見 retention。後者為重新抽正常根與測試根的總數差。|
| [tail](results/tail.csv) · [resampled](results/resampled.csv) · [transfer](results/transfer.csv) | 分組樣本數、次序、界、臨界值及測試成本，另列固定組大小重抽和偏移校準。transfer 的右方為同方法的原正常校準。|
| [guards](results/guards.csv) · [oracle](results/oracle.csv) · [bridge](results/bridge.csv) | guards 和 oracle 的右方為主 BANK，後者 −1 代表全域，其餘組可合計。bridge 全部固定 FILE 位置，右方為 FILE。|
| [transport_rows](results/transport_rows.csv) · [last_rows](results/last_rows.csv) | 前者 `ref_` 為 BANK，`tag` 依序為分組、β、風險千分值，後者為 FILE。另有 `*_locked` 和 `*_intervals`。`silent` 都指新增補窗觸發原無補窗的正常檔。|

**新補窗成本**。每一筆 `sent` 必落在 `normal + repeat + spill + long + short` 之一。中心正常與五點全空 `empty` 分列，`normal5` 為所有送出五點中的正常點數。`repeat` 指已被舊中心命中的同一事件。`spill` 指碰過 Bi 尚未中心命中的事件。`long/short` 為完全未碰框且舊中心全漏的事件，長度分界 61，`single` 是短件子集。計數以半開區間判定，不做容忍擴張。固定 D 在每檔都有兩點，故計入 D 的真正整檔零輸出始終為零。
