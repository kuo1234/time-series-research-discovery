# 原機回傳｜REL2 結果 ZIP

**各線完成後請上傳 vlm_rel2_results.zip 與 vlm_rel2_results.zip.sha256，在 PR #129 留下結果和下載連結。** 計畫 ZIP 只包含規格與原型。結果另用新 Pre-release，勿覆蓋 REL1。所有實驗執行、統計、匿名化及上傳由原機處理。

## 1　原機私有區

保留原始及對齊序列、真值、原圖與處理器縮圖、所有 d/H/遮罩、絕對座標、輸入索引、歷史完整回卷、HTTP payload 與原收據、每次嘗試、私有 JSON、盲選與最優解、匿名對照、環境和服務設定。不要直接上傳工作目錄、私有路徑、金鑰、端點或模型。只從新建 public/ 匯出。若授權限制逐件交付，先在原機重算，回傳允許的匿名彙總和集合摘要，標示缺口。

## 2　需回傳的檔案

所有 CSV 為 UTF-8 有表頭。每張表保留 stage、panel、匿名 file_id 或組鍵、arm 或比較臂。空檔記零，無有效分母記 NA。H、DEV1、PROBE、PAIR、DEV2、SYN_PIPE 與未來 CONF 分開。Bi_0.1、CAP240_0.1 各自獨立。檔號與事件號跨方向可連接，母框號限同方向，格號保持原生 A/B 語意。H 延續同版匿名鍵。每個必需檔都需存在，未執行只寫表頭並在 runs.csv 解釋。

|必需檔|內容與最小欄位|
|---|---|
|README.md、freeze.json|執行和計畫 commit、依賴及資料版本、曝光狀況、實際測項與結論、四階段摘要和 UTC、首次開標時間、各批設定與偏離。標清真值上限、歷史實得、開發實得。|
|runs.csv、environment.txt、deviations.md|每個 jobs.csv 工作 ID 的 DONE／SKIP／STOP／FAIL、原因、起訖、硬體、資源、模型 revision、processor、容器、種子、是否共用服務。|
|files.csv|全體檔案含 K=0，source_id、group_id、k、標註型態、來源隔離、原母框與入池數、事件分母、P0 命中、原分至主峰五項核對及差異數。|
|counts.csv、paired.csv|逐檔逐臂與主比較統計。按下方固定格式。H 的共同框與完整框以不同 arm 與 k 保留。|
|losses.csv、guard.csv|逐件增失 ID、事件長度組、來源、角色、對照臂與測試臂。另逐檔列缺原峰、變更警報、逐框長件毛失、具體匿名配對、同額核對、L61 通過與回退數，零失也列。|
|factorial.csv、allocation.csv|三種標記的八格原始結果、四個條件差、平均主效應與七項分解。每框原名次、是否接受、是否平手、調入與擠出、原格、最終格、換框得失、F03/E873 追蹤。|
|gap.csv|歷史 35 件每方向各一列，file_id、event_id、parent_id、是否原 20、是否差集 15、H/A/S/M 命中、是否已中或真正漏、共同格資格、越界與碰 P0 原因、各 LIFT/OUT_ONLY/ADD1 與 L61 命中、衝突事件、失守長件。禁止只交成功者。|
|eligibility.csv、supply.csv、opportunities.csv|每格是否送題、是否具舊收據、未問原因、逐層可達框與事件。列 P0 可補救、可選第二短件、同長段雙峰、兩格可區分、同檔長短競爭、密集對分層及雙中。|
|matching.csv、bounds.csv|匿名檔、母框、格、位置代碼、事件 ID 或 BG、長度組、屬 P0／對照／候選、L61 可行、逐框必保邊、獨立最優解選擇。每組額度、鎖、目標、範圍、status、上限、盲選、相差件數、枚舉核對及不可行原因。|
|localization.csv|每框每格、每視圖順序、還原偏移 0–4 或拒答類別、正反轉、原分偏移、最終選擇、兩票／四票、回退原因、落點事件、格邊、近失、真值在格內與否、PROBE 各位置與負例。|
|relations.csv、twins.csv|每框每格真假標記、有效 sham、X/Y 映射及左右順序、還原枚舉、是否一致、能否破平、代理類別與相異新事件。每母波家族、間隔、兩端長度、變體、整對是否成功、誤叫 NEW 與拒答。|
|source.csv、effects.csv|來源內、等權、去來源、勝平負、H 的三來源排除、G1/G2 母波及合成家族配對、點估計、區間與有效分母。所有消融及失敗方向均列。|
|cost.csv、receipts.csv|逐批、檔、臂的邏輯圖、實際請求、匿名 request_id、配對次序、狀態、finish、使用快取、嘗試、tokens、可見點與像素、服務和 GPU 成本。區分共享費用與單獨執行估算。|
|checks.json、reproduce.sh、code/|每個 T0、基線、盲化、名額、收據、匹配、事件、重算檢查的狀態與數量。附原機實際程式及修改、完整獨立重算入口，必含 reproduce.py、legacy.py、metrics.py、protocol.py、views.py。不得放私有配置。|

可選 errors.csv、thresholds.csv。code/ 只支援單層 .py、.sh、.md，設定集中在去識別 freeze.json。逐點輸出只准格內相對偏移與匿名關聯碼，匿名碼仍需人工檢查可否公開。

```text
stage,panel,file_id,source_id,arm,k,extra,single,two60,long,new,normal,repeat,repair,second
```

counts.csv 的 single、two60、long 均含 P0，new 為相對 P0 新增相異事件。DEV2、CONF 的每檔必含 true_000 和 MICRO4_L61，兩者名額與 files.csv 相同。不得以缺臂省略失敗檔。僅 H 或控制題時 paired.csv 只有表頭，搭配 effects.csv。原型 audit.py 產生私有 JSON，匿名表轉換與獨立驗算由原機補寫，不能直接改副檔名上傳。

## 3　封裝與重驗

先複製實際使用的程式與轉接器至 public/code，包含本版依賴的三個 REL1 模組。原機寫 reproduce.sh 時先驗 SHA256SUMS，再從公開表核對名單、名額守恆、逐件差、長件配對、C1 分解、C2 差集、C3 匹配見證、視圖共識、收據與來源統計。重算輸出另存，不覆蓋原表。code/reproduce.py 僅重建主比較的配對統計，不能替代完整驗收。打包器只驗白名單、文字、雜湊與 CRC。

```bash
set -euo pipefail
PUB="$WORK/public"
mkdir -p "$PUB/code"
cp code/*.py "$PUB/code/"
cp ../relation_v1/code/{protocol,metrics,views}.py "$PUB/code/"
# 另加入實際執行版本、匿名匯出與獨立驗算程式，確認程式無私有路徑。
python -B "$PUB/code/reproduce.py" "$PUB/counts.csv" > "$PUB/paired.csv"
python -B code/pack.py "$PUB" "$WORK/vlm_rel2_results.zip"
(
  cd "$WORK"
  sha256sum -c vlm_rel2_results.zip.sha256
  mkdir verify_public
  cd verify_public
  unzip -q ../vlm_rel2_results.zip
  sha256sum -c SHA256SUMS
  bash reproduce.sh
)
```

將 ZIP 與 sidecar 上傳新 Pre-release，建議標籤 s12-vlm-rel2-執行版本短碼。重新下載核對兩資產。#129 留言寫明可下載連結、完整 SHA-256、執行 commit、完成及缺少項、15 件的已中／真漏／救回、原 20 與逐框長件毛失、兩方向名額和正常／重複差、八臂中收益由哪個因素造成、G1 拒答和 G2 配對成功、自然第二短件機會、主比較區間及是否符合下一階段條件。若不宜公開，私下回傳去識別 ZIP，PR 僅留可公開摘要。
