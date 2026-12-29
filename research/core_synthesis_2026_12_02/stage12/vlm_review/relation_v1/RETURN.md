# 原機交付｜結果 ZIP、重算與上傳

**使用者在原機執行，完成後請打包上傳 ZIP 及獨立 SHA-256。** 這份目錄是計畫與原型。請勿把計畫 ZIP 當成實驗結果。舊 ADD1、ViT #128、論文 #131 各自分帳，這輪只回報 #129。

## 1　保留在原機

- 唯讀存放原始序列、標記、逐點分數、圖片、完整回答、時間座標、未匿名路徑、模型權重、所有對應表、佇列、HTTP 收據與每次嘗試。包含輸出 h.json、h_audit.json、queue.json、pred.json、audit.json、長件保護見證，**不要直接上傳**。
- 分四次存 UTC 和雜湊，記錄原版本、盲計畫、收卷與預測、首次開標。保留完整候選邊、逐檔解碼、原因多重表和獨立評分結果。不要覆寫失敗批。缺檔列檔名模式與數量，不在公開區留下主機路徑、模型服務網址或金鑰。
- 公開版採穩定匿名檔、來源、父組、母框、事件、請求代碼。映射只留原機。事件碼限同檔內唯一且各臂可連接，跨框不能改號。若真實資料授權不容許逐事件資訊，只留匿名逐檔統計與鹽化集合摘要，清楚標示無法公開重建的範圍。

## 2　另建乾淨的 public/ 目錄

CSV 一律 UTF-8、有表頭、缺值 NA；有定義但未發生為 0。每張數據表保留 stage、panel、file_id 或匯總組鍵、arm 或 comparison；一列只能有一個計量單位。未跑項目寫狀態及理由，必需檔仍建立表頭。H-only 版本的 paired.csv 可只有主比較表頭，歷史配對另放 effects.csv。

|必需檔|最少內容|
|---|---|
|README.md、freeze.json|執行與審查版本、歷史來源、模型/渲染/基線/設定摘要、檔數與資料重疊、實際完成範圍、首次開標點、結論與限制。移除路徑。|
|runs.csv、environment.txt、deviations.md|jobs.csv 每列 DONE / STOP / SKIP / FAIL，開始結束、CPU/GPU 時間、記憶體、依賴版本、失敗與補送、偏離規約及處理，沒有也明寫。|
|files.csv|每檔 stage、panel、file_id、source_id、group_id、曝光旗標、母框數、可配對框、入池數、K、全檔原始事件及 P0 單點/短/長件分母、原分/遮罩/框/峰一致旗標。|
|counts.csv|每檔每臂一列，見下方精確表頭。含空檔、回退與原始基準。|
|paired.csv|由 code/reproduce.py 產生的主比較表。其他消融與去來源結果另表。|
|losses.csv、guard.csv|每個比較的匿名新增、失去事件 ID、長度組、主峰/追加、補救/第二件；各檔各臂缺失原峰、失守的長件、失守的母框與長件邊、原警報更動、等預算違規。即使零損失仍需全檔 guard。|
|supply.csv|逐檔各階段的可達框數、相異事件、扣所有 P0 後仍有機會的事件、最深停留原因、已問/未問、每組候選及 K、可達上限、保長後上限與可行狀態。|
|cost.csv、receipts.csv|逐檔逐階段候選數、視圖、去重請求、成功/失敗、額外查閱點與聯集、tokens、耗時、GPU、拒答率。匿名 request_id、兩視圖配對、階段、順序版、狀態、finish、解碼類別、重試、回退、是否快取。H 收據費用與新增費用分開。|
|checks.json|T0、H 回歸數、同額、盲化、覆蓋、名額守恆、全數長件、渲染/反轉、獨立計分、窮舉、摘要驗證逐項狀態與計數。不能把未跑填 PASS。|
|code/、reproduce.sh|本批原型、原機實際修改的產生、送題轉接、解析、評分、匯出、重算與測例，移除私有設定；code/reproduce.py 必附。reproduce.sh 在乾淨環境重算可公開的結果，先驗 SHA256SUMS。|

```text
stage,panel,file_id,source_id,arm,k,extra,single,two60,long,new,normal,repeat,repair,second
```

- stage 採 H、DEV、CONF、SYN_DEV。DEV/CONF 只放真實資料，panel 採 Bi_0.1、CAP240_0.1，方向獨立。k 是該檔固定額度，extra 是臂的實際出點，P0 的 extra 為 0。single、two60、long 含所有保留原峰的相異精確命中，new 是相對全檔 P0 的新增數。normal、repeat 僅計追加。H 73 及 463 的面板名稱分開。
- 另附適用的明細，均在打包白名單內。V1 用 eligibility.csv、matching.csv 存跳過與原因、匿名框事件相交邊及是否鎖定；V2 用 relations.csv 存真假標記、語意對照及分歧；V3 用 localization.csv 存精確、偏移桶、退回、轉移；V4 用 allocation.csv 存調入調出名額及拒答；source.csv、effects.csv 存分來源、合成、輔助對照和剔除分析；errors.csv、thresholds.csv 存錯誤與不變性。沒有權限時改匿名匯總並說明。
- 原型 reproduce.py 只由 counts.csv 產生主比較，無法替代原機對原始圖像、盲選及匿名 ID 的獨立核對。統計程式使用 NumPy ≥1.22。原機另檢查與 files.csv 的完整鍵集合相等，不能僅憑 CSV 中存在的檔案計算。

## 3　打包與上傳

從計畫目錄執行，先將匿名表與實際程式整理在全新 public 目錄。H、DEV、CONF 分開保存時可在名稱加階段。ZIP 只允許上表平面檔案及 code/ 下的 py、sh、md。打包器會拒絕符號連結與額外目錄，檢查檔案名稱、文字格式、內外摘要和 CRC，**仍需人工檢查文字內的隱私**。

```bash
set -euo pipefail
PUB="$WORK/public"
python -B "$PUB/code/reproduce.py" "$PUB/counts.csv" > "$PUB/paired.csv"
python -B code/pack.py "$PUB" "$WORK/vlm_rel1_results.zip"
(
  cd "$WORK"
  sha256sum -c vlm_rel1_results.zip.sha256
  mkdir verify_public
  cd verify_public
  unzip -q ../vlm_rel1_results.zip
  sha256sum -c SHA256SUMS
  bash reproduce.sh
)
```

在全新目錄比對獨立重算的逐檔表、主比較及各保護列，任何差異附處理紀錄。將 `vlm_rel1_results.zip`、`vlm_rel1_results.zip.sha256` 上傳同一個新 Pre-release（建議標籤 `s12-vlm-rel1-<執行版本短碼>`），重新下載核對兩份資產。在 PR #129 留下載連結、執行 commit、完整摘要、完成與缺少項、資料是否曝光、各臂實際追加數與成本、V4 對 HEIGHT_GRID 的單點/2–60/長件得失、正常與重複差、逐框長件毛失、來源配對區間，以及可否進下一階段。若不宜公開，在原對話私下上傳去識別 ZIP 與 SHA-256，PR 只留安全摘要。
