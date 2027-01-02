# PR #128　NIGHT22 複審與 NIGHT23 平行工單

[詳細複審](REVIEW.md) · [原機規約](PLAN.md) · [工單](jobs.csv) · [驗收和回傳](RETURN.md) · [雲端機制對照](cloud_pilot.csv)

先讀複審，再鎖 P23、S0。原機可先用快取並行進行 X23、B23 的檢索及 L23、D23 的定位補查。G23 單獨排 GPU。J14、M2、O 保留。只處理 ViT，沿用 Frozen CLIP、單檔零樣本、無新增訓練、無原序列數值分支。

## 重播

Python 3.12、NumPy 1.26.4。以下在本目錄執行，NIGHT22 ZIP 從[原機發布頁](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-night22-64ef7804)取得。若只下載計畫 ZIP，從 64ef7804 的同層 night22_plan 取得 legal.py 放在相鄰目錄。核對程式無專案依賴，沒有原提交目錄時省略 --code。

```bash
sha256sum -c SHA256SUMS
python3 -IB check22.py /path/to/night22_results_v1.zip --code ../night22
PYTHONPATH=../night22_plan python3 -B -m unittest -v test_visual23
```

[check22.py](check22.py) 及 [verified22.txt](verified22.txt) 重算本輪公開彙總。[visual23.py](visual23.py) 提供三欄檢索、回投及兩主排名公式、L23 選槽的慢版基準。只提供小樣本核對，原機需接上私有資料與高效分批、實作消融、見證、評估和打包。另有 [test_visual23.py](test_visual23.py)。本次沒有執行原機 NIGHT23 或修改正式輸出。

cloud_pilot.csv 是另行完成的開發實驗，非原機成績。欄位 GRID_FRAME／ALL_FRAME／FRAME／CROSS_ALL 依序為 32 圖同欄、全部同欄、32 圖跨欄、全部跨欄。effect 是最後一組減第三組，lo／hi 按來源重抽 10,000 次，interaction 是跨欄擴庫增量減同欄擴庫增量。fp_diff 為等名額正常點差，fp、one、small、long 為最後一組的絕對計數。g1、g2、gl 與 l1、l2、ll 為相對第三組的逐事件新增及丟失。cloud_sources.csv 只提供 L0 全量各來源的差值與檔數，列順序按總差排序，與 NIGHT22 來源代號無關。雲端影像快取及私有偵測實作未公開。
