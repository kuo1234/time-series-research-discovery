# 自審｜Astra P1a/P2b

* **已做：先計畫。** `c3f6f35b` 已推送才計分。未改樣本、臂或門檻。事後按 seed 與 max 拆新增件數。成本限額內（表末時間為每次造圖至寫 NPZ 加總，不含環境、模型啟動、獨立稽核；記 allocated 而非整機顯存）。
* **已做：純視覺與資料界線。** NumPy 自產底圖，未讀任何真實資料或 E0 標籤，未碰 Part V、EDB、CONFIRM、封存池。造圖以外，PCW、讀出只用特徵和窗起點；配對差、事件、生成條件不參與排名。全部在 lab2，同一環境同一權重，載入前後檢查 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`。
* **已做：§5 P1a。** 4 寬 × 3 位置 × 6 種子、三種良性變化及原圖；一次前向四層，同正規化、patch／欄分存、B0 及只改 max。逐欄、峰、半高寬、正常尾、名次與得失見 JSON、表與遠端 NPZ。原生 L12 逐批完全一致。**部分**：只能描述集中與誤選，不能因果識別上下文作用；單點邊界及左緣定義見報告。
* **已做：§5 P2b。** 兩種單圖各自重算 B0；四類配對含中心與鄰圖，RGB 雜湊、像素差、四層距離、名次齊全。不測雙面板，故無解析度減半問題。前綴線性外推在長序列可能偏移，裁切與正常漂移可產生假線索。
* **部分：§6。** 固定離線名額、AP、正常負擔、成本已報。沒有真實來源組，未作組 bootstrap、VUS、線上延遲、選層或推論檢定。相同底圖重複、符號與 seed 綁定、僅單一強度及固定時間位置；全段正規化與近鄰可受事件污染，前綴 p99 並非因果校準。尤其 seed 4 集中新增，換相位或雜訊可能逆轉結論。不同層各自 PCW，不能把偵測差全歸因於深度。

## 重現與實測

本目錄 `python3 -B tables.py --check`（標準庫）重驗 18 組名單、像素碰撞一致性、峰寬、100 候選排名、同分、NMS、交集及表格；不帶選項重建。19 份 JSON 與 lab2 SHA 逐檔一致。另在 lab2 執行 `audit.py`，156 個 NPZ 全驗大小、SHA、逐點重建候選、反應圖重建欄值。seed 0 full clean 用 `A/xlib.py` 重驗渲染完全相同；原版分塊對照較小分塊的 L12 patch／點最大差 `8.940697e-08`／`5.9604645e-08`，低於 1e-6。不能排除近並列時分塊捨入改排名。

重算請在 lab2 自己的新空目錄，以 lab 的 `~/explore_2612/` 為根保留相對路徑複製 `S7_SRC_RERUN/{python,venv,code/stage4/harness,code/stage7/agents/S7_P1}` 和 `S12_PERIOD/{deps,pinned,src,UPSTREAM_COMMIT,model.pt}`（上游 `0be0fc5`）。放入本目錄 `probe.py,run.sh,launch.sh,audit.py` 和 `../A/xlib.py`，不複製 out。在該目錄執行：

```bash
nohup setsid bash launch.sh >run.log 2>&1 </dev/null &
# exit.status = 0 後
sed 's/probe.py/audit.py/' run.sh >audit.sh
bash audit.sh
```

`launch.sh` 重定位複製的 venv。續跑用 `bash run.sh`，逐 seed × 畫法檢查環境程式指紋及封存 SHA；缺完成 JSON 的組整組重算。運行路徑進指紋，新路徑不沿用舊 JSON。
