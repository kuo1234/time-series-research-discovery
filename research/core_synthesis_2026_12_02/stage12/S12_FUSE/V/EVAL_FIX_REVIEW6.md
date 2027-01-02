# Part V｜第六次審查 §5：開標前選窗核對

限制：只查選窗，不推算命中或誤報。Part V 仍暫停。依指派，本檔合併計畫和結果。

## 計畫（先推送）

1. 以 `f4ed546b` 為舊版。四支相同 FP32 輸入（600 點 .25→.43，600 點 .38）經 `systems` 後，七系統都應取 600。另測非精確小數尾段、隔離缺值、重複窗及真實小分差，保留既有七測。
2. 只改窗均值為逐窗 float64 直接平均。維持缺值遮罩、完整候選數決定的 K、同分取早、NMS、池化對照、校準和權重。記錄程式 SHA-256。
3. kuo 私有目錄單 CPU 工作，固定一次已發布 sidecar 清單，以無標籤 FIX240 索引取 T、train_end，唯讀驗分數並比對兩版七系統逐序列按順位排列的起點。報不同序列數、系統、順位和舊新絕對起點，區分換窗與僅換序；任何差異都列出，無論多少均不調參。無合法切點即停。
4. 不執行評估入口或 dry-run，不讀 benchmark、事件、評估 metadata 或 hold，不修改遠端 repo、runner、預登記或日誌。無 GPU 成本；不計帶標籤指標。

## 結果（計畫提交 `bb456f48`）

合成反例 K=1，七個相同候選起點 600 至 960，間隔 60。舊版 B0、B0_max 取 600，其餘五系統取 900；新版全取 600。同分若取晚為 960，距取早最遠 360 點；無事件資訊，不能判定最不利命中。原七測加四測，在本機 NumPy 2.5.3、kuo 1.26.4 均通過。

kuo 已發布 **412/450** 條，每系統共 172,758 個候選、預算 1,931。2,884 組序列與系統配對逐順位核對，缺值窗數相同，**沒有差異位置**。剩餘 38 條未核對。未評估任何事件或替代同分規則下的表現。

|系統|序列|起點集合改變|僅換序|
|---|---:|---:|---:|
|B0|412|0|0|
|W6|412|0|0|
|B0_max|412|0|0|
|B0+W6_mean|412|0|0|
|B0+W6_max|412|0|0|
|B0+L12OM_mean|412|0|0|
|B0+L6B0_mean|412|0|0|

[快照](eval_review6.json) 記錄新舊程式 SHA、每條分數 SHA 與差異清單，SHA-256 `bb9b37af474c0add90c76f9bbabd06d3bb64ac6a5d304a4abe41bf6183970fcd`。依固定清單重跑，`cmp` 完全一致。這項核對只回答舊新版是否選到相同起點，不能證明數值完全一致或預測未完成部分。

## 第七次審查：完整 450 條

2026-12-18 在 kuo `~/partv_eval_review6/` 以 CPU 重跑，省略舊快照參數。七系統各 450 條，共 **3,150 組，換窗 0、僅換序 0**，沒有差異位置。新增 38 條已納入。`pr123_review7_compare.py` 驗證通過：完整 450 個 key、原 412 條逐檔 SHA、兩版評估器、七系統、每系統 390,812 候選與 4,131 名額，`changes=[]`。

- 完整 `scores_sha256`：`771b81c360d69388f17688bbf2acd3207528d864cf8b8f1919f4f8e8d4735067`。另以 FIX240 名單逐檔執行 `sha256sum`，450 個 NPZ 均與報表一致；按 dry-run 規則排序、以 LF 連接且無尾 LF 再取 SHA-256，得到相同總值。
- 歷史核對限制：本代理先前未執行 dry-run；[既有日誌](../../STAGE12_LOG.md#L245) 只記載當時驗過 228 條分數，沒有可比的 450 條 dry-run 總 SHA。原 412 條快照對應子集總 SHA `115bfc0de4631dd5bcdc936c5b485682e06519d939772fff9b1e56828c2f9630`，原檔逐件差異 0。此次未執行會讀 hold 的 dry-run，未讀評估 metadata、hold 或標籤，未調參或解除暫停。
- [完整報表](full_comparison.json) 檔案 SHA-256：`3d144181e78a08d7dd327ad1d5cec971a32b3f8de7ca89c5611741d4f8dc5fe6`。

```sh
# kuo 隔離目錄
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 python3 -B compare_eval_review6.py \
  ~/tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/out/full/scores > full_comparison.json
# 本機 V 目錄
python3 -B ../../reviews/pr123_review7_compare.py full_comparison.json
```
