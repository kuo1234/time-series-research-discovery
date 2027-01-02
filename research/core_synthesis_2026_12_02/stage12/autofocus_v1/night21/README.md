# NIGHT21｜局部圖像能否重建全檔排名、補回單點？

**維持 J14 排名、M2 警報和原 CTX／H18 定位。** 在 Full822，單欄 P21 與五欄 T21 的原生 VUS-PR 分別為 .345309、.349980，低於 J14 的 .667133。兩個差值的來源配對 95% 區間都完全在零以下。兩臂各有四格警報未過。

局部放大能找到部分漏失單點，但要用原有的 25 點換入。Z21 在原五窗補回 32 件，同時移掉 28 件，淨增 4，低於預定的 10。換第五窗後，P21 找到 60 件新單點，失去 102 件。**建議停止本輪替換方案。**

這是已曝光資料上的離線開發實驗。凍結 CLIP ViT-B-16-plus-240，以不同視野重畫同一正規化圖，讀第 4、8、12 層的空間資訊。新排名獨立產生；定位沿原額度另算。全程沒有訓練、微調、依來源選臂或用新定位改寫排名。官方 U350 屬於 Full822；另 472 檔也曾曝光。All870、Tuning48 只供描述。原作 ViT4TS 同協議收據與真正未見資料皆缺，兩項確認均為 `NOT_RUN`。

## 從哪裡開始

- [結果與停止判決](decision.md)：三個面板、四格警報、單點得失、反例和真值上限。
- [方法與分母](protocol.md) · [執行差異](deviations.md) · [重播命令](commands.md) · [原機測試](tests.txt) · [公開驗收輸出](verify.log)。
- [原工單](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8155652159) · [開標前公告](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8172405445)。先封存全部決策，再獨立重驗時間與摘要。`audit.json` 記錄原始實作、讀取轉接器、程式與資料摘要；發行版本見 ZIP 內的 `manifest.json`。

## 表格索引

Git 的匿名統計位於 `public/`；ZIP 將這些表置於解壓根目錄。以 `panel`、`arm`、`reference`、`mode`、`policy` 選列。`NA` 表示未適用或無支持。正差表示候選較高；正常點、空框和毛失以低為佳。

|問題|資料表（.csv）|
|---|---|
|哪些結論通過？有無缺件？|`status`、`jobs`、`native`、`cache`、`regression`|
|排名、區間及安全切片能否重算？|`ranking`、`paired`、`cluster`、`gap70`、`stress`|
|舊分的改善空間在哪裡？|`d21`、`strata`|
|錯欄、平移、重畫與合成反例如何？|`phase`、`top`、`support`、`layers`、`synthetic`、`fixture_pairs`|
|警報花了多少，失去哪類事件？|`alarm`、`f1_source`、`f1_paired`、`gain_loss`、`parent_edges`、`dense`、`switch`|
|原窗換點、換第五窗、框內二次付款如何分帳？|`proposals`、`paid`、`window_transfer`、`guard`、`inside`、`location_source`|
|真值擇優最多能到哪裡？|`oracle`、`oracle_source`、`witness_checks`。只供診斷，禁止作為實付成績。|
|用了多少資源，如何核對重播？|`cost`、`frames`、`blind_checks`|

## 驗收範圍

原機完成 870 檔 × 60 臂，含 40,020 筆歷史引用、12,180 筆新算、0 筆共用，另做 630 次無快取複驗。43,500 組定位求解結果經獨立程序驗證。公開驗收器重算來源統計、支出、上下界及門檻，並逐表測試變造拒絕。逐檔身分、圖像、權重、原始序列、位置、曲線、私有解與工作日誌留在原機。
