# 實驗端交付與上傳 ZIP

[總覽](README.md) · [工作清單](jobs.csv) · [設定模板](freeze.template.json) · [驗收判定](ACCEPTANCE.md)

**原機計算完成後打包上傳 ZIP 與外部 SHA-256，直接在 [PR #129](https://github.com/kuo1234/time-series-research-discovery/pull/129) 留言。** 可以跑完多種方案後一次交付，也可以先交 CPU，無需等待 ViT。下載的計畫包不是結果包。所有實驗程式由實驗端實作，本計畫只給介面、參數與預期測例。

## 1　照此順序完成

1. 複製 [模板](freeze.template.json)，填入實際程式、計畫、設定、權重與依賴版本，登記 CPU／完整模式、執行工作、缺件、對照、全部臂名、各項判定 ID、計畫檔和程式 hash。CPU 也先以獨立版本鎖規則。未用的模型欄記 `NOT_APPLICABLE` 並註明原因。不得使用含未解 null 的模板冒充實際收據。
2. [工作表](jobs.csv) 的 `+` 表示全部前置，數字越小越優先。C0 可按可用資料分層放行。F0 需要 V0 及所有選入的新模組完成 DEV，T0 通過，先封存才可產生新確認母波。V1～V4 若缺件，寫明跳過，V0 的 ADD1 仍可獨立完成。R0 等所有選中實驗進入終態，Z0 即使部分失敗亦可打包。禁止跳過阻斷項後宣布該主張通過。
3. 新資料每批依序封存輸入、建題／解碼、輸出預測、開標、計分。CHECK2、SHIFT2 和 FIX2 可並行，所有選中確認批次的盲預測封存完成或已明示停止後才可開任一批真值。舊答卷與新題分資料夾。預測、評分與真值上限三個程序分離。在 `jobs.csv` 加入批次、基準、計畫與實際檔數、耗時、狀態 `DONE/FAILED/BLOCKED/NOT_RUN`、原因、輸入輸出摘要和 UTC。不能把未跑填 0。
4. 舊 U 僅重播，不直接寫回原工作區。保留私有點、父子區間、每個問題和候選的溯源，公開版另建白名單目錄。輸出 `reproduce.sh` 供審查者只讀公開表，檢查完整性、逐檔配對、長事件失守、合成測試及判定，不依賴 GPU、服務端或原始真實序列。
5. 產生 `decision.json`，列每個必要條件的值、單位、分子、分母、對照、判斷方向、是否可估、狀態和首個失敗原因。主結論與各模組獨立，另附未做項目和下一步。實驗端不需等待審查者核准才能執行計畫內可用工作。

## 2　回傳內容

UTF-8 CSV，欄位使用一致英文名與資料字典。通用鍵為 `run,split,baseline,key,arm,smooth,alpha,budget`，按粒度加子鍵。每個 U 檔只存一次，用 `source,u279` 在評分時投影，不能把 U279 再拼回 U350。合成保存 `family,base,variant,mother_group`。未觀察、拒答、無分母、結構上不適用、真零值分開，附 reason。下列欄位是最低內容，事件旗標要能重算分母及得失。

|檔案|必須保留|
|---|---|
|`README.md`、`env.txt`、`schema.json`、`code/`、`plan/`、`reproduce.sh`|精確重建命令、版本與差異、單元測試、各臂公式及欄位、實際計畫檔。不要只給圖或均值|
|`freeze.json`、`input_seal.json`、`pred_seal.json`、`truth_opened.json`、`score_seal.json`|以批次分鍵，清冊、設定、盲預測與評分摘要串接，時間順序可查。合成資料另有生成器與母波摘要|
|`inventory.csv`、`jobs.csv`、`roster.csv`、`checks.json`、`tests.json`|可用資料層、缺件、測試 ID、預期與實際、legacy／fixed 比較、封存核對、實際視圖上限|
|`baseline.csv.gz`、`alarms.csv.gz`|每檔基準與正式／影子輸出 hash、T、正常點數、警報點、框數、正常誤標點、TP/FP/FN、tp11/fp11/fn11、原覆蓋異常點、實失異常點、全漏。原生 VUS-PR、AP、其餘指標、繼承旗標|
|`thresholds.csv.gz`|C1 逐檔臂、方向、讀出、原與新 τ、均值、標準差、K、平手、正負改動與衝突點數、覆蓋四格、空框、固定門檻失守|
|`cert61.csv.gz`|每檔可移動、採納、拒絕、原有命中窗、失守窗、相對 M4 被擋的短新中及長舊失，分 PARENT／SET|
|`fixed_boxes.csv.gz`、`extras.csv.gz`|匿名 parent_id，寬度桶、候選池大小、資格、拒答、位移桶、原峰保留、原／新命中類別、名額、實際主峰／新增／總數、同額差、正常、已中、重複、新中。每個採納點留匿名 slot_id 及命中的匿名 event_id 或 normal|
|`transitions.csv.gz`|每事件一列每臂。event_id、長度桶、最近鄰桶、C/P/M/H、原命中旗標、舊中後失、容差命中、可達層、共同母框、長事件受影響旗標。舊 U 匿名 ID 沿用舊版順序映射，跨臂不變|
|`long_guard.csv.gz`|每原母框與所碰長事件一列，parent_id、event_id、原及新覆蓋、原及新主峰命中、原已覆蓋異常點數、失去點數、子框數、首次失守操作、原已破碎旗標。另存完整長事件分母，包括從未覆蓋者|
|`dense_pairs.csv.gz`|每真相鄰短對的 pair_id、左右 event_id、g 桶、跨格、原同框、雙端可達、是否問、拒答原因、P／M／HEIGHT 雙中、實切、有效拆、嚴格拆對。另列每個無真對可對應的切口與錯拆|
|`boundary.csv.gz`、`decision_bins.csv.gz`|匿名父子關係、是否動邊、兩側操作量桶、原和新絕對偏差及有號偏差的分組和、IoU 和、分母、正常點釋放、誤刪短／長點、可達與失敗階段。時間位置及真實端點留私有|
|`views.csv.gz`、`challenge.csv.gz`、`synthetic/`|逐批每階段候選、可送、已問、有效、拒答、衝突、採納、配對反例兩側結果。新合成另附匿名題庫、母波及事件映射、queue、options、答案、slots、列序、可重建圖的程式與摘要，按 body 可串接。無新題時標未執行|
|`summary.csv`、`source.csv`、`f1_by_source.csv`、`paired.csv`、`leave_one.csv`、`decision.json`|來源／家族分子分母、方向、α、固定和最大 F1、同額對照、抽樣設定、差值、區間、有效次數、刪一極值、每個 gate 和理由|
|`cost.csv`、`errors.csv`、`logs/`、`SHA256SUMS`|各階段 CPU/GPU 秒、記憶體、實送、邏輯視圖、快取、失敗、空額、脫敏日誌與內部校驗檔|

CPU 包至少要能重算可執行的 C0～C6、T0 和統計。未跑的模組對應表可只留欄名，工作表及 `decision.json` 寫原因。完整包包含 CPU 結果，或附前一包固定 URL、SHA-256 和一鍵合併核對命令。每個版本保留原包，不覆寫。

**公開資料邊界**。只上傳匿名事件、配對、分組、檢查與必要統計。實際真實時序、y、分數陣列、逐點位置、時間戳、原始檔名、圖片、真實題目／答卷、權重、token、絕對路徑與私有快取留原機。對外只給匿名 ID、分桶與無法還原座標的摘要。長事件表的點數按事件／母框統計，不提供真實區間。先檢查日誌、模型參數與命令列是否含秘密。不要直接壓整個工作目錄。

## 3　封裝與發布

建議 tag 分別用 `s12-vlm-local2-cpu-<code8>`、`s12-vlm-local2-full-<code8>`。檔名為 `vlm_local2_cpu.zip` 或 `vlm_local2_results.zip`。以下由實驗端在受控 shell 執行，變數 `PUBLIC_DIR` 指已脫敏的平面包根目錄，`OUT_DIR` 是其外部的全新產物目錄，`MODE` 為 cpu 或 full。固定 `CODE_SHA` 為實際執行程式已推送的完整提交。公開核對若用 Python，關閉 bytecode 避免修改包內容。

```bash
set -euo pipefail
repo=kuo1234/time-series-research-discovery
case "$MODE" in
  cpu) name=vlm_local2_cpu.zip ;;
  full) name=vlm_local2_results.zip ;;
  *) exit 2 ;;
esac
src=$(realpath "$PUBLIC_DIR")
mkdir -p "$OUT_DIR"
out=$(realpath "$OUT_DIR")
[[ "$out/" != "$src/"* && ! -e "$out/$name" && ! -e "$out/$name.sha256" ]]
[[ "$CODE_SHA" =~ ^[0-9a-f]{40}$ ]]
tag="s12-vlm-local2-$MODE-${CODE_SHA:0:8}"
(
  cd "$src"
  test -z "$(find . -type l -print -quit)"
  find . -type f ! -path './SHA256SUMS' -print0 | LC_ALL=C sort -z |
    xargs -0 -r sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS
  zip -q -X -r "$out/$name" .
)
cd "$out"
unzip -tq "$name"
check=$(mktemp -d "$out/verify.XXXXXXXX")
unzip -q "$name" -d "$check"
(cd "$check" && sha256sum -c SHA256SUMS &&
  PYTHONDONTWRITEBYTECODE=1 bash reproduce.sh && sha256sum -c SHA256SUMS)
sha256sum "$name" > "$name.sha256"
sha256sum -c "$name.sha256"
gh release create "$tag" "$name" "$name.sha256" --repo "$repo" \
  --target "$CODE_SHA" --prerelease --title "VLM local2 $MODE" \
  --notes "PR #129 · $MODE · $CODE_SHA · see decision.json"
mkdir "$check/download"
gh release download "$tag" -R "$repo" -D "$check/download" -p "$name" -p "$name.sha256"
(cd "$check/download" && sha256sum -c "$name.sha256")
cmp "$name" "$check/download/$name"
```

若同一提交需要補包，加新的修訂尾碼，保留先前版本。不要重新上傳已封存的舊 U 包。上傳後回 PR #129，說明下列項目。

- 版本、實作 commit、計畫 commit、tag、ZIP 連結、位元組、SHA-256、核對命令、完成／缺件／失敗工作。
- 先報基準逐檔差異與實際新 U 請求數，再報 M4 單峰、ADD1 對 HEIGHT 同額短命中、差與區間、正常額外點、失守長事件及失去點數。
- 列密集雙中與有效拆對、持續反例誤切、邊界 MAE／IoU、影子誤報與 F1、拒答及成本。分開舊 U、新 CHECK2、新 SHIFT2 和人工挑戰，附最壞來源或波形族。
