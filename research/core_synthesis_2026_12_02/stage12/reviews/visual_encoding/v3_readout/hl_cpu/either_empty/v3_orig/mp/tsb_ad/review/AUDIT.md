# TSB-AD 補測的封存、統計與程式審查

[回到結果](README.md) · [原機回報](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7908197762) · [原評分規格](../protocol.json) · [交付要求](../RUN.md) · [核對與摘表程式](extract.py)

**判斷**　公開資料支持本輪的 PAPER11 排序、固定檔、作者 F1 及短事件比較。未見原警報被換掉、漏掉某個方法或把定位頭拿來評排序的證據。未曝光的真實資料驗證 R_NF 仍無結果。原始 PAPER11 序列、逐條預測和逐條評分依約留在原機。本次審查核對公開封存、版本、程式和已回傳表格，未重新推論、計分、擬合、抽樣或搜尋策略。

## 1　輸入與版本

|檔案與發布頁|SHA-256|
|---|---|
|[paper11_tsb_v1.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tsb-ad-v1-9e34dc0)|`25b8d195a9bbaa1e24fd333d3ecccaf553f1bad7a0a729798604cb251968e06b`|
|[nf_v1_tsb_v1.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tsb-ad-v1-9e34dc0)|`c082c159f9efde58d5c79e53e27a3c1b8abb66777221463756a081acbe7e3f96`|
|[paper11_all.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-paper11-all-9450246)|`99d7ff928cca02fb984ac31165143685e14d8dac2ea8eeff9dc945262258cccf`|
|[nf_v1_results.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-results-9423e4f)|`6a39fee8cd92c28c20838b350f5d5a8b35b47d5dfea9adac277d1a9bfe7de639`|

- 兩個新 ZIP 分別為 1,328,305 與 55,715,766 bytes，與 GitHub 發布摘要、隨附校驗檔和留言一致。壓縮檔測試通過，`SHA256SUMS` 所列的 29、30 個成員分別逐一吻合，無重名或額外檔案。兩份舊包也逐檔核對。
- 新包記錄規格版 [9e34dc03](https://github.com/kuo1234/time-series-research-discovery/commit/9e34dc03a748c70c9804560024f7da915b7d22be)。包內 `protocol.json`、`tsb_score.py`、`lab_check.py`、`upstream.sha256` 與 PR 版一致。釘選 [TSB-AD 1.5](https://github.com/TheDatumOrg/TSB-AD/tree/2d7471eb05d94061bdb5ffbbc38741201124e9e9) 的評分相關原始碼符合[摘要清單](../upstream.sha256)。
- PAPER11 的 `checks.json` 與前包的名冊、封存、執行程式、神經與規則融合程式、模型清冊及私人預測摘要相符。預測檔 SHA-256 為 `c608e4d6615ed1eee64f79613ba92595c81f5aa8d272dd819a3d67fbfc8f4bf8`。本輪私人逐條評分檔回報 `8a3d7d42ef006c3e6a556a899c26c0aee7bf3a5534ed75e2def4233142e71146`。兩者是不同用途的檔案。公開證據只能跨包比對記錄，無法獨立查驗私人逐條檔內容。
- 合成五批的封存、名冊與預測檔摘要均對上前包。合成逐條長表整檔摘要與 `checks.json` 一致。原機回報 PAPER11 只在原機執行，合成才分三機。兩台其他主機各以同四條 S10 比對 8,454 值，最大絕對差 3.33×10⁻¹⁶。這項抽驗的範圍限於該四條。

## 2　實際核對到哪一層

|項目|本次查核|限制或判讀|
|---|---|---|
|PAPER11 分組|舊 `counts.csv` 的 2,178 列與新 `risk_and_peaks.csv` 同鍵，TP、FP、FN、事件、段數、正常點、短事件母數與命中等吻合|只核對兩表共有欄，含單向、雙向、三檔與全種子|
|PAPER11 全體|舊 `fixed.csv` 的 198 列均對上新表 ALL 的 FP、FN、誤標正常點、純正常觸發及兩種短事件覆蓋與標中|作者固定 F1 從舊表讀等群欄，不取新表 `author_F1_pooled`|
|逐件得失|N0、N1、V2 三個參照間，新增與反向失去互相對得上，自比為零|神經方法採用原機已按事件身分比對的 `new_only`、`old_only`。只有總數，無從指認某條私人序列|
|合成風險|與舊 `risk_by_arm` 原始模式 1,188 列及 `event_cells` 兩個寬度的 2,376 列對應計數相符|S 與其三批分表有重疊，不能再相加|
|公開合成逐條表|對 2,944 個批次及序列鍵逐一核對名冊、群、長度、配對、資料種子、設定鍵唯一性與分數狀態。每鍵均有 66 個設定，每設定各 33 格|PAPER11 同規格的逐條完整性依賴原機回報|
|七個範圍的宏平均|P11、S、S10、S11、S12、CLOSE3、Q4 各自的等群與等條鍵完整。所有有連續輸出的 VUS-PR 有效數均等於雙類母數|FULL 的排序與真值選檔保留 `NO_CURVE`。兩包 `errors.csv` 皆無錯誤列|

原機報告 PAPER11 的區間與峰重播比對共 103,320 次。`code/prep_p11/prep_p11.py` 第 205–245 行先比對固定方法，再用 `free_scores` 驗 N0、N1 的另一條實作路徑。因此次數包含對相同預測的交叉檢查，不能將其視為額外樣本。固定檔仍直接取封存警報。

**交付上的小缺口。** 合成 `per_series.csv.gz` 有 `w`、`constant_curve`、`n_predicted`、`empty_alarm` 和狀態，但未單列每個 H 和每檔遮罩的內容雜湊。能比對整包、名冊與預測，無法只從這張表證實兩條曲線或遮罩逐點相同。建議日後匯出時附上資料型別、長度與標準化位元序列的摘要。現有缺口不影響引用已封存的彙總，無需因此重跑或上傳私人檔。

## 3　從分數到指標的程式路徑

1. **取窗與方向。** 原機先核對原始序列，再按原始 x 取一次 `window_for(x)`，各方法共用。這個長度只用於評分。N0 是 `s(A)`，N1 是 `Z(s(A)) + Z(s(B))`，N2–N7 是 `s(float64(d))`。s 為原版單向 EWMA 或雙向對齊平均。定位輸出 p 只影響選峰。FULL 因縮邊、補段及拆分會隨檔位改變，不能用 N1 的曲線代表。
2. **座標與警報。** `prep_p11.py` 與 `tsb_worker.py` 將封存零起算半開區間 `[a,b)` 還原成逐點聯集。合成用原始模式 `alarms.csv.gz`。同一區間換峰不會改變遮罩、作者 F1 或 VUS-PR。若要提升這幾項，需改偵測分數或警報區間本身。單獨改峰只能從逐件標中看出效果。
3. **官方指標。** [評分函式](../tsb_score.py)分開取連續排序、真值選檔和實際二元警報。`opt` 與 `thre=250` 沿用釘選版。4 項排序、5 項真值選檔、每個實際檔 8 項。FULL 的三檔遮罩都能比較固定指標，無法拿它比較 AP 或 VUS-PR。
4. **兩處上游行為需要保留註記。** [事件轉換](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/TSB_AD/evaluation/basic_metrics.py#L309-L360)對延伸到尾端的事件使用 `tim-1`，末點可能被忽略，影響官方 Event-based-F1。PAPER11 共有 29 條尾點陽性。回報的 27 次覆蓋差異跨設定和檔位，同一條可以出現多次。作者 F1 與本專案標峰使用原座標。[固定 VUS-F](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/TSB_AD/evaluation/basic_metrics.py#L760-L805)的視窗迴圈把更新後的 labels 帶到下一窗，再平均各窗的 F。[連續 VUS-PR](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/TSB_AD/evaluation/basic_metrics.py#L587-L655)每一窗從 labels_original 開始。保留兩者原始輸出，沒有證據可把末端事件處理或固定窗實作當成 VUS-PR 增益的成因。
5. **缺值。** 原機列出 32 個缺群格，集中在 PAPER11 的 0.001 檔 Affiliation-F 與 VUS-Precision。部分群所有雙類序列都沒有警報，未定義值留空。這不影響主表 VUS-PR 和固定 0.1 的三項主讀數。`tsb_worker.py` 捕捉例外寫入 `ERROR`，同時抑制 Python 警告，零例外不能推論從未有數值警告。

## 4　「穩定」支持到哪一步

- **配對單位。** `code/tsb_aggregate.py` 的 `paired` 先對齊各方法共同有效的序列，再逐群計差。PAPER11 沿用 PCG64 4218402，每輪從 11 個群等機率有放回抽 11 次，共 10,000 輪，取差的第 2.5、97.5 百分位。逐一刪群的最小值另報。主文的作者 F1 對照直接讀[上一輪](../../paper11_benchmark/review/AUDIT.md)各來源選檔後的配對欄。兩套區間各自解讀，不拼接。
- **五次同向不代表五次區間均排除零。** `five_signs` 與 `seed_reversal` 只查點估計方向。可在[比較表](evidence/tsb_intervals.csv)篩出 N6、Bi、V2、Bi、R-based-F1，核對 `group_lo_pp`。26012、26013、26015 低於零。主文引用原機區間，沒有以五種子平均替換指定種子。
- **N2 的穩定性主要在測批次順序。** [模型清冊](evidence/n2_registry.csv)五個 `init_sha256` 相同，最終權重摘要互異。[N2 程式](https://github.com/kuo1234/time-series-research-discovery/blob/9423e4f96259301e04bf82914169358f86e7b85b/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/neural_fusion/driver/models.py#L73-L86)把五個權重參數 w、偏置 b、尺度參數 g 全設為零，輸出 `b + softplus(g) × Σ softmax(w)ⱼ xⱼ`，偵測與定位共用。改變 b、g 本身不會調換原始點分的次序。這是很受約束的五路加權，尚無證據顯示更深的神經網路是必要條件。
- **訓練順序也有重疊。** [批次生成器](https://github.com/kuo1234/time-series-research-discovery/blob/9423e4f96259301e04bf82914169358f86e7b85b/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/neural_fusion/driver/train.py#L51-L60)使用 `PCG64(seed + epoch)`。同一鍵集下，26011 第 2 輪與 26012 第 1 輪使用相同亂數流。這不等於兩次權重相同，但限制了對獨立重現性的解釋。下一版可事前固定 `SeedSequence([seed, epoch])`，若要評估初始化另設消融。此處不改舊版。
- **合成成對統計。** 新包 `pair_means` 先按背景與批次整對重抽，對共同有效鍵重取分子和分母。明確檢查形狀為「10,000 次 × 4 背景 × 比較」，再沿背景軸平均。沒有沿用[前次需訂正的區間](../../neural_fusion/review/AUDIT.md)。CLOSE3、Q4 含共用區塊，只作描述。
- **推論邊界。** 這是同一批已曝光基準的多方法複審。群區間沒有多重比較校正，七組非合成切片、FP、FN、誤標正常點、逐件獲失均依原表作描述。不得把 11 組區間套到七組，也不能以兩個方法分別勝 N0 就推論彼此有顯著差距。

## 5　重現公開摘表

在本目錄使用 Python 3.11 以上及標準函式庫。將上列四個原名 ZIP 放在同一個目錄。輸出目錄需尚未存在，避免覆蓋舊表。

~~~bash
work=$(mktemp -d)
python3 extract.py "$INPUT_DIR" "$work/evidence"
diff -qr evidence "$work/evidence"
~~~

[extract.py](extract.py)驗四包及內檔雜湊、規格、關鍵預測與版本識別、PAPER11 共有計數和基準互換，再按鍵摘錄已評分欄位。它不會執行封包內的程式。第 2 節的合成長表全鍵、跨包合成計數、宏平均鍵與第 3、4 節的原始碼檢閱是本次額外查核。

|輸出|回傳表與篩選|
|---|---|
|[paper11](evidence/paper11.csv)、[sources](evidence/sources.csv)|新 `macro / by_group / risk_and_peaks` 對舊 `macro / selected / counts / fixed`。全體保留五種子，分組保留固定模型及 26011。排序與 F1-max 在每個 α 重複顯示，不能加總|
|[exchanges](evidence/exchanges.csv)、[subsets](evidence/subsets.csv)|全部 Bi、0.1 的逐件得失及各切片全體列。`outside` 是正常點誤標數，`one_peak`、`two60_peak` 以真事件為計數單位|
|[tsb_intervals](evidence/tsb_intervals.csv)、[author_intervals](evidence/author_intervals.csv)|各自保留對 N0 的全部比較及固定模型與首種子的其他比較，前表另含 N6 對 V2 全種子|
|[rank_and_oracle](evidence/rank_and_oracle.csv)|PAPER11 首種子和固定模型，兩方向等群排名與真值選檔|
|[synthetic](evidence/synthetic.csv)、[synthetic_intervals](evidence/synthetic_intervals.csv)|合成 S、CLOSE3、Q4 的 Bi、首種子 VUS-PR 和固定 0.1 VUS-F，及合併 S 的同向配對|
|[n2_registry](evidence/n2_registry.csv)|原 `model_registry` 的 N2 五列，供查初始化、選定輪次與權重識別|
