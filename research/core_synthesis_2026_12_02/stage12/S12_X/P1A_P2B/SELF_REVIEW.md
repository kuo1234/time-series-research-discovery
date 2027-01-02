# 自審｜Astra P1a/P2b

## 第六次 §3.2

* **已做，先計畫**：`dfcd9d13` 推送後 lab2 重算 372 次，全部使用合成資料，不讀 E0/E1、封存資料或 Part V。重用第五次環境、程式及權重，核對舊 manifest 與載入前後權重。3023.7 秒、GPU allocated 1.91 GiB。原三畫法全部候選重算最大差 0。
* **已做，同分**：逐窗 float64 直接平均或最大值，保留 `valid`，全有效。K=1 每臂每控制覆核取早、取晚、最差、最佳與均勻期望，無 epsilon，取早不變。手造交界同分及差 1e−15 測例通過。逐條件 72/72 或 6/6 個不同輸入 SHA，去重數字相同；跨畫法與控制共享輸入。
* **已做，局部性**：固定乾淨繪圖、位置中心、ZCA、乾淨庫與排重疊；6 條乾淨全段對照與 S7 全部陣列最大差 0。注入未交集圖與網格不變。一次改三項，命中變化不可歸給單一環節。反應量在 PCW 前，按寬度列差，另事後列固定不裁切組，分組受相位、強度影響。
* **已做，裁切**：預先固定三倍座標，重算 B0，逐條件報中心、全段與重疊超界點、AP、超標點段及誤選。檢查匹配對照逐圖帶方向遮罩 SHA；為配平，額外越界的正常點夾回框邊。NaN 配對斷線量另核，匹配的是取樣位置，穿框線段墨量可能不同。寬框也降低垂直解析度，不能排除解析度影響。
* **重現**：完成下述第五次環境與輸出後，在 lab2 同目錄加 `review6.py` 和 `audit6.py`。`sed 's/probe.py/review6.py/' run.sh >r6.sh`，`nohup setsid bash r6.sh >r6.log 2>&1 </dev/null &`；完成後 `sed 's/probe.py/audit6.py/' run.sh >audit6.sh`、`bash audit6.sh`。續跑按 seed × 畫法驗指紋、列數和 NPZ SHA。實跑 `audit6.py` 驗 372 檔完整性、反應圖、候選重算、AP、正常負擔及乾淨 parity，退出 0。48 份 `r6/*.json` 遠端與本地 SHA 相符；標準庫 `python3 -B tables.py --check` 只讀核對兩輪表格。

## 第五次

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
