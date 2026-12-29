## 上一輪核對與本機接線

從以下預發布取得原名 ZIP 和外部 .sha256。將 ZIP 置於同一資料夾 prior，不需解壓。核對程式已固定三份外部摘要，直接讀公開匿名表，不載入 ZIP 裡的程式。Python 3.10+、NumPy 1.22+，不得用 -O。兩線共同的舊結果只需查一次。

- [night21_results_v1.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-night21-cc18a6a9)
- [vlm_rel5_visual_review_v1.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vlm-rel5-visual-review-v1-53743b5a)
- [vlm_format_marker_review_v1.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vlm-format-marker-review-v1-53743b5a)

```bash
python3 -IB check.py ./prior > prior_check.txt
python3 -B -m unittest discover -v -p 'test_*.py'
```

上一輪範例輸出見 verified.txt。公開彙總可重算來源區間、配對、幾何及上限加總，無法以此重建私有推論或逐檔見證。若父版不一致，先記錄差異並停受影響項目，其他獨立工作可繼續。

## 原機接線清單

- 先用 schema6.py 產出結構與排程摘要。schedule() 只含合成 A/C 的題鍵、列序與符號平衡，真圖由原機私有渲染器產生。front_letters 與 front_sides 是抄讀答案，只供合成渲染與隔離評分端，不能插入提示、題目 ID、圖檔名或真實推論。R1、R2、R3 的 physical_target 經 display_order 對應顯示位置。by_slot 還原，paired_bases 要求指定臂每個底題四個符號結果齊全。無效／錯誤列 False，不准略過。R0 與 R1 每題圖 SHA 必須一致。
- 原機補 H 的完整請求材料、歷史 v1/v1.1 parser、送題服務、xgrammar 啟用核對與獨立收據。schema6.history() 產生舊鍵規格，fixed(task,rows) 產生新欄位。使用固定模板，重播時不能插入新字眼。歷史重播依舊解析器權威實作，在送題前用舊 960 份驗證本版 restore_h 的對應結果。若有邊界差異，先封轉接版本並記 raw、原 parser、prototype 三表，禁止以寬鬆新規則替換舊判。
- history6.fingerprint 輸入完整未加 schema 的請求、影像摘要及執行設定。須另驗 ON 去除唯一結構欄後與原 body 完全一致、服務曾實際使用 schema、三臂獨立執行。join 的 schedule 是 qid 到 (private_pair_id,start,reverse,base_fingerprint) 的映射。records 含 qid、arm、start、reverse、fingerprint、receipt、schema、cached、status、finish、text。原機從實際請求建欄，不能從預期排程代填。失敗實送也要獨立記錄。缺圖、重複或未送時不宣稱完整，另列狀態。
- 另實作 B/Z 渲染、T1 反事實與自動間隔驗證、候選快取串接、上限求解和獨立見證、真題映射、條件式最終複審、統計及匿名驗收器。程式原型本身不會送出任何請求。詳 [PLAN.md](PLAN.md) 與 [COMMON.md](COMMON.md)。

```bash
python3 -IB schema6.py > schema_and_roster.json
```

## 驗收表

1. 歷史 ON/OFF 每個面板保留全體與共同有效子集，檢定以底題為單位。CAL 用雙向唯一正解，T0 用兩向整題全對。paired_bases 接 pair_counts 取錯轉對、對轉錯及雙尾精確檢定。歷史 CAL 及選配舊 T0 四任務的 ON−OFF 比較視為一家族，Holm5，未跑留 p=1。新 R0–R3 另用 Holm6。真題按同檔保留所有相依窗，10,000 次整檔配對重抽，seed 62013，列 95% 區間。H33 僅三來源，另列逐來源及逐一去來源，不能當成跨來源確認。
2. H 重測沿用 [舊 H 工程門檻](https://github.com/kuo1234/time-series-research-discovery/blob/53743b5a600e008d7e7ef457c28172e05b3b32b6/research/core_synthesis_2026_12_02/stage12/vlm_review/rel4_proposal_followup/NEXT.md)。FIND 各面板雙向有效 ≥95%，CAL ≥114/120，M 至少兩來源，同 k 均勻／循環位移／檔內五窗置換上尾各 ≤.05。沿 seed 4218436，10,000 次含等號。U＋模型安全上限須高於 467，模型命中 M 能同解保留。B39 182 正常窗共識 ≤18，H33 含新件窗共識率更高。逐檔保護及實得另判。CAL 技術改善不等於自主定位成功。
3. REL6 真題按面板、題型各雙向有效 ≥95%。必要類別至少 20 個不同原窗，報不同實體件數。A 單端真等權召回勝 V、ink、較晚、A0，危險換出不高於 V。B39 放行 ≤18/182，H33 ≥120/160。C 同件、異件各 ≥70%。Z 唯一真單點五格的精確命中嚴格勝中心、V5、Z0，另列 ±1/2、長段誤精修與拒答。主分母含拒答和失敗。H 的共識提案不能填 B 的放行率。
4. 聯合 J6 要 H33 實得 ≥420，三來源各增、逐一去來源仍正、正常嚴格下降，勝原 O、同槽純視覺、ink、V5 與同窗等量隨機期望。B39、X48 單點不減。三面板各逐檔保事件、D0、長邊、完整密集群與成本。X48 至少 20 可挑戰長件窗、5 實換窗、10 個原完整群受候選影響。機會不足記 INSUFFICIENT，不能拼入其他面板。保持警報與分數，無新 VUS-PR 或作者 F1 改善主張。
5. 負測試包括錯欄、額外鍵、重複鍵、空陣列、重複點、布林索引、非法代碼、空白格、反向錯一格、錯配題、同收據跨臂、後端未啟用、缺方向、時序逆轉、把技術失敗算拒答、漏長邊與以淨增掩蓋毛失。正常合法的 none/uncertain 加空陣列須通過，不能只測拒收。

## 專屬表

- history.csv、transitions.csv、format.csv 列版別、模型、兩臂或重複臂、合規、語義改變、正錯轉移、共同有效、實付集合差、同圖驗證、全分母和配對區間。
- rows.csv、symbols.csv、controls_xy.csv 列 R0–R3、任務、單／雙列、左右、上下、字母、兩列同異字、距離、方向、整張及單符號分母、輸出互換與錯位。
- synthetic.csv 列反事實雙狀態、間距實測、各對照、空圖、拒答、錯誤及分母。opportunity.csv、joint.csv、movement.csv 列不同窗及密集機會、各來源同解見證、固定中心與移動、是否複審、移動後失去的事件及安全退回。test 失敗也保留全部表名。
- manifest 的 line 用 rel6。打包後交 PR #129，預發布標籤建議 s12-vlm-rel6-原機提交短碼。

```bash
python3 -IB pack_return.py rel6 ./public ./dist
python3 -IB ./public/verify_public.py ./dist/vlm_rel6_review_v1.zip
(cd dist && sha256sum -c vlm_rel6_review_v1.zip.sha256)
```

## 交付封包

每個公開資料夾設獨立 staging。只放清單內的匿名檔案。CSV 為 UTF-8、標頭唯一、每列帶 version,panel,arm,scope,units,missing,status。各表明列分母單位，無成績留一列 NA、NOT_RUN、INCOMPLETE、CAPACITY_LIMITED 或 TECHNICAL 並給 reason。不可只交正面結果。所有表先核分母、唯一鍵、同版來源合計和時序。

- 共用表 join.csv、flow.csv、reasons.csv、capacity.csv、paid.csv、guard.csv、source.csv、controls.csv，定義見 [COMMON.md](COMMON.md)。另交 jobs.csv、cost.csv，列每項預定、完成、缺件、跳過原因、CPU/GPU 裝置與用量、峰值記憶體、快取與重算、請求及 tokens、實際牆鐘。這兩張為結果表，不能用計畫工單替代。
- README.md 列入口、表格字典與限制。manifest.json 記 line、版本、父提交、原機提交、程式與資料摘要、預算、觀測數、狀態。deployment 必為 false。人工檢查匿名後才可設 privacy_reviewed 為 true。locks.json 記時區、初封、候選封、答卷／盲預測封、獨立核對、開標和所有變更，有 UTC 與 SHA-256。未封前故障須保留原日誌摘要和修正原因。
- environment.txt、commands.md、tests.txt、decision.md 分別交環境、可重播指令、正反測試與分項判決。另實作本輪 verify_public.py，以 Python 標準庫或列明依賴直接讀 ZIP 檢查 CRC、摘要、成員唯一、範圍、配對、加總和停止條件。check.py 僅重播上一輪，不可當本輪驗收。
- 新私有模型服務、原圖、原序列、個人路徑、權重、逐題原文、答卷、鍵對應、逐點定位座標、逐檔真值與求解見證留原機。公開僅匿名分組、無敏感資訊的驗收器和版本摘要。pack_return.py 只做包裝與基本格式拒收，不能自動判定匿名或科學正確性。
- 在全新目錄重讀成品、跑公開核對及變造拒收，確認完整後建立該線 GitHub Pre-release。上傳 ZIP 與外部 .zip.sha256 兩個資產，回下載逐位元核對，於原 PR 回報提交、連結、位元組、SHA-256、主要分母、通過／失敗／缺件及保留輸出。不要覆蓋歷史包或混用兩線結果。任何私有工件不隨公開 ZIP 上傳。
