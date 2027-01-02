# 原機工作單　先用現有點分，最後一次開標

> **已封存五批另補 TSB-AD。** 依[原機 CPU 工作單](../tsb_ad/RUN.md)重用各批點分與實際區間。以下原訓練、校準和開標程序無須為補測再跑。

[計畫](README.md) · [模型](MODELS.md) · [驗收](EVALUATION.md) · [檔案清單](RETURN.md)

## A　準備版本與資料

計畫基準為 PR [#123](https://github.com/kuo1234/time-series-research-discovery/pull/123) 本次提交。令 `PLAN_SHA` 為留言中的完整 SHA。下段只取版本並隔離工作目錄，模型與 v2 須另行實作或取回已核驗的版本。不要把下列舊 driver 當作本輪一鍵入口。

```bash
set -euo pipefail
umask 077
cd "$(git rev-parse --show-toplevel)"
: "${PLAN_SHA:?Use the neural-v1 plan commit from PR 123}"
git fetch --no-tags origin refs/pull/123/head
git merge-base --is-ancestor "$PLAN_SHA" FETCH_HEAD
git fetch --no-tags origin refs/heads/exec/s12-tri-v1
git fetch --no-tags origin refs/heads/exec/s12-ad-v1
TRI=4841f6ead653b90b6573fee5dd7906f076c95838
AD=0d9dfefc7d237371aa87cf4ea12958254e0640fb
ROOT=research/core_synthesis_2026_12_02
MP="$ROOT/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp"
WORK=$(mktemp -d "$HOME/neural-v1.XXXXXXXX")
mkdir -p "$WORK"/{plan,ad,tri,archives,cpu,train,val,cal,n7,registration,pred,verified,scored,delivery}
git archive "$PLAN_SHA" "$MP" | tar -xf - -C "$WORK/plan"
git archive "$AD" "$ROOT" | tar -xf - -C "$WORK/ad"
git archive "$TRI" "$ROOT" | tar -xf - -C "$WORK/tri"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY="$HOME/vlm4ts_phase_r/venv/bin/python"
MODEL="$HOME/explore_2612/S12_PAPER11/upstream/model.pt"
EU="$HOME/vlm4ts_phase_r/VLM4TS/src/evaluation/evaluation_utils.py"
printf '%s\n' "$WORK" "$WORK/plan/$MP/neural_fusion" "$WORK/tri/$MP/tri_validation/driver"
```

舊版在各自解開的樹執行。保持完整路徑，避免 Python 混載同名模組。分支若移動依釘選提交取回。新程式另存實作提交與依賴摘要。CPU 補查使用 `CUDA_VISIBLE_DEVICES=''` 子程序。保留作業系統、Python、PyTorch、NumPy、pandas、SciPy、Agg、字型、裝置、驅動、精度和所有實際命令。禁止 `python -O`。權重及作者評估器 SHA 依 [protocol.json](protocol.json)。

|原機核對項目|預期 SHA-256|
|---|---|
|ViT 權重|`8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`|
|釋出版評估器|`1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae`|

舊合成點分補查可從已核對的封存與真值開始，不用為缺少本地權重而重跑編碼。新資料或補層取分前須確認模型與評估器摘要。

### 現有點分從哪裡來

|來源與版本|取回檔案|能做什麼|
|---|---|---|
|[AD v1](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-ad-v1-0d9dfef)，[封存摘要](../ad_validation/review/evidence/coverage.csv)|`ad_v1_results.zip` 及 `ad_v1_{S1,S2,S3,Q}_points.zip`，舊執行 `0d9dfefc`|合成 TRAIN，從該版產生器重建真值|
|[tri-v1](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tri-v1-4841f6e)，[封存摘要](../tri_validation/review/evidence/coverage.csv)|`tri_v1_results.zip` 及 `tri_v1_{S4,S5,S6,CLOSE,Q2}_points.zip`，執行 `4841f6ea`|合成 TRAIN、VAL、CAL，v1 舊數值回歸|
|[v2 計畫](../tri_v2/README.md)|釘選 `75571b782863501b2086c51d63b6a76417d7c054`。若另有正式執行提交，取其完整程式、參數、測例和封存|同條重播 V2。S7–S9、CLOSE2、Q3 留給 v2，神經實驗不取這些樣本|
|舊 P11、EXT6、O1、PAPER11、PERIOD、其他真實或保留批|只在隔離程序比對來源與曝光清冊|**訓練機目錄不要掛入這些資料。** 舊真實診斷可在本輪全部確認結果封存後另做，標 DEV|

花括號代表多個獨立檔案。優先取原機保留的唯讀副本。每包核對公開 SHA、內層 `SHA256SUMS`、清單、seal、收據、逐檔與逐陣列摘要。將結果包和點分對回 `<batch>/local/<key>.npz`。只用上表各批本來的執行版重建事件，絕不可將同名新舊 ZIP 混用。外層及舊版細節見 [AD 審核](../ad_validation/review/AUDIT.md)與 [tri-v1 審核](../tri_validation/review/AUDIT.md)。

### 先按整個批次切分

|角色|哪些資料|唯一允許的用途|
|---|---|---|
|TRAIN|S1、S2、S3、S4 各 576 條，Q 544 條，CLOSE 672 條。正常與注入全部保留|梯度更新、N4 靜態權重估計|
|VAL|S5 576 條、Q2 544 條，整批留出|僅依兩批等權 Ldet 選 checkpoint。事後可列此集合的開發診斷|
|CAL|S6 只取正常側，依原本配方每 T 96 條，共 288 條|凍結後只校準獨立安靜模式。注入側不進本輪訓練、驗證、校準或確認|
|保留|v2 的新種子、歷次試跑、已曝光真實批、未核准及來源不明資料|零更新、零選模、零校準。v1 輸入回歸若需 S6 注入側，只在隔離的舊程式核對|
|TEST|新 S10–S12、CLOSE3、Q4、獲准 R_NF|完全凍結後做一次確認|

`pair` 的兩側、同 block 的所有背景變體、同一輸入的兩個視圖、所有層及重疊窗都屬同一角色。CAL 沒用的另一側仍跟隨 CAL 隔離。不得逐點、逐窗亂數分割。對 key、seed、原始小端 float64 輸入 SHA、pair 根、block 根做跨角色交集及來源追溯。角色內已知共用背景保留同一 block。跨角色重覆或與舊資料碰撞先停，公開差異，在開標前重新登記。不得挑保留較容易的變體。這些舊合成資料都已看過，只是本次訓練或開發來源。

### 交給原機實作者的資料邊界

每個程序只開自己的輸入。逐條未平滑分數由取分程序產生，學習器與評分器使用同一欄序。兩種計畫中同名的 N6 以本目錄的 [模型表](MODELS.md) 為準。

|程序|允許讀入|只能寫出的結果|
|---|---|---|
|隔離及登記|來源清單、授權、時間與值摘要、舊曝光紀錄|分角色名單、碰撞結果及排除原因。禁止交給模型個案中繼資料|
|訓練|TRAIN 五路或四層五路、合成遮罩、凍結設定|epoch checkpoint、狀態與 loss。TRAIN／VAL 的診斷明細不作模型特徵|
|驗證與校準|驗證程序讀 VAL 和待評 checkpoint，校準程序只讀 CAL 正常及已選模型|驗證只用指定 Ldet 決定 epoch，校準只產生額外安靜模式的門檻|
|盲測|已鎖定版本、權重、正常校準及該條點分|未評分的逐點輸出、警報、峰和收據。中繼資料只由外層路由讀取，模型只見張量|
|開標|全批通行檔、未改寫的預測、真值及群組|配對、統計與結論。與訓練目錄隔離，不覆寫任何 checkpoint|

## B　現在可直接做的 CPU 補查

|編號|工作|過關或需回報的內容|
|---|---|---|
|C0　輸入|檢查 T、29 路名稱、長度、dtype、finite、A=A11、B=B11、D=D111、所有舊摘要和身份。取回原版本的 `truth(batch)` 與原 `manifest`|由已核對的 key 和輸入 SHA 對齊原配方。y 用真標籤最大連通段，正常全空。CLOSE 保留多事件，禁止把所有序列當一件。缺件分欄，不用警報猜標籤|
|C1　基準|重播全方向、三檔 N0、N1、Y、A3P、N1_pre。依釘選 [v2 規則](../tri_v2/METHOD.md) 實作並重播 FULL，保留中間去留和峰谷|N0_F 對作者、N0_Bi 對關平滑的 Bi(A)、N1 舊表、A3P 恆等。舊 S4–S6 回歸可讀舊彙總核對雙向 55.94%／66.63%，不得用作選模目標|
|C2　v2 身分|登記執行 SHA、參數 SHA、測例和輸出摘要，逐一核對 [v2 必測項](../tri_v2/RUN.md)，包含提案、段內外、名額、近鄰、縮邊、禁切、回退與完整重播|若已有 lab 版本，同條對比每個遮罩與峰。只有規格時先明列 `V2_spec_rebuild`，同計畫逐條收據與回歸無歧義才標為規格重建。若缺正式等價證據，和原機正式 v2 的比較保留待核，不能以 X 或 GUARD 代替|
|C3　先查可學空間|僅在 TRAIN、VAL 分別出 A／A3P、X、Y、V2 的事件得失、純正常八格、單點及多事件上限|按原 A 有但 X 失、Y 可補、X／V2 仍覆蓋但峰錯、長事件被拆等分類。不可將此表輸入模型|
|C4　模型與讀出測例|手工小陣列驗恆定路、尾端外推、平手、單點、近鄰兩件、無事件、無正常點、邊界半開、相同輸入換 label／key／配對另一側不改預測|關閉 GPU 可跑小批前後向，檢查 loss、梯度、重載權重、重播、同 d/p 兩方向、最終遮罩。N6 同段換峰時 F1 必須恆等|
|C5　隔離與報表|寫 `split_manifest`、禁止清單與碰撞彙總，測假資格、模擬重複、缺一比較臂、故意破壞最後一批、只回傳群組|受污染樣本不能被訓練器開啟。任一登記批次失敗都不得產生開標紀錄。模擬資料一律排除結果表|

完成即回傳 `nf_v1_cpu.zip`。C0 來源錯誤或隔離未過時先修正再訓練。V2 尚未取得時，N2–N6 訓練與 N0 對照可照做，記明缺件。如要驗證勝過 V2，須在同一確認批次開標前凍結 FULL 和全部預測。

## C　合成訓練與校準

1. **啟動隔離。** 訓練程序只有 TRAIN 的分數與標籤權限。每次驗證由只讀 VAL 的獨立程序計算標量，按 [固定準則](MODELS.md)選 epoch。隔離檢查由第三個程序處理，只回傳清單狀態。訓練 loader 只接受白名單中的合成 key 和欄位。保存每次讀入的角色、版本、樣本數與清單摘要，確保沒有真實來源讀取。不能以歷史真實成績擬合權重或挑候選。
2. **基準與訓練。** 固定 N2–N6 程式與五個種子，依次完成訓練和預先定義的消融。保留每次初始化、epoch 曲線、最佳 epoch、最佳權重及 VAL 的 d、p、警報。TRAIN 和 VAL 的效果分列。記錄 CPU 與 GPU 成本。只做點分融合時不可重編舊輸入。
3. **校準。** 所有 checkpoint 先封存，再讀 CAL 正常側。依下節建立各方法的門檻。CAL 不回傳任何梯度或權重選擇訊號。若未完成 N7，只先凍結核心模型，N7 在相同切分下照同樣程序獨立凍結。
4. **交付。** 回傳 `nf_v1_train.zip`。若有失敗初始化或模型，記缺口及錯誤原因，不能重新抽較佳種子。結果不理想也不得回頭用真實資料調整。

<a id="quiet"></a>

### 另做純正常安靜模式

原作者相對門檻對每條都會重新定位，故另測只靠合成正常樣本決定整條是否值得發報。這個對照與 v2 原有 QUIET95 分開命名為 `NF_QUIET`。只對 0.1 產生的警報做整條保留或整條清空。主檢驗與三檔 F1-max 均不套用。

1. 對 N0 取 `s(A)`，N1 取 `H_X`，N2–N7 取 `s(d)`。先算全條 Z，取該方法最終陽性點上的最大 Z 為序列強度。V2 的段可能來自多個來源，對最後陽性位置取 `max(Z(H_A),Z(H_X),Z(H_Y))`，再取全條這些位置的最大值。各法無警報記負無限，列入分母。
2. 在 S6 正常側，按方法、初始化、方向分格，混合全部 T 與背景。取由小到大的第 `ceil((n+1)×(1−ρ))` 個值，索引從 1 起。ρ 預定 0.05，另列 0.01、0.10 敏感度。無有限門檻標 `INSUFFICIENT`。保存 n、k、c、資料 SHA。實測強度嚴格高於 c 才保留原輸出，否則整條清空。不可依真實 T、來源或結果重新校準。
3. 在新 S、R_NF 及各長度層比較相同目標下的實際正常觸發率、FP、事件外時間、FN、短事件覆蓋及標中。新 S 每 T 各判，R 的 T 另分 <1440、1440–2880、2881–5760、>5760，報支援條數。超出合成長度的資料另列外推風險。相同名義 5% 不表示實際誤報相同，不能用 R 標籤反查等誤報閾值。

## D　補中間層及 N7

- 先查是否已有同權重、原始值、兩視圖、窗口位置與版本的逐層表示。只有 tri-v1 的 29 路末層 NPZ 或 PERIOD 的週期曲線時，需要原機從相同合成種子重建輸入，逐條核對舊輸入摘要後取層。從 [encode.tokens](../../encode.py) 的 12 個區塊加只讀擷取，不改殘差流，不把第 3 層輸出當作下一層的正規化輸入。每張圖單次前向同時取得 3、6、9、12 層。
- TRAIN、VAL、CAL 正常側均須補齊。以相同投影在每層得到 A、B、D000、L、G 五路。用第 12 層與舊 NPZ 逐條逐路比對 dtype、shape、座標與位元組 SHA。出現不一致先查 batch、精度、編碼、CLS、層編號和拼接。原機設備差異無法重現時另存偏離版，兩邊在同一新取層版本同條重跑 N6／N7 才能做探索，不把不一致結果補回正式配對。
- 按 [N7 規格](MODELS.md) 另訓練並完成校準，回傳 `nf_v1_n7.zip` 及分批層分數。若層缺失列 `NOT_RUN` 或 `INCOMPLETE`，不得用末層複製冒充真取層。若分階段，先將本輪要確認的臂、不可用原因和時間登記，任何一批開標後不得再將後補臂視為該批事前確認。

## E　未見真實資料是主要檢驗

**截至計畫提交尚無已核准的新真實來源名冊。** 原機先填 `real_manifest.private.csv` 和允許公開的摘要。真實序列由評估端保管。模型開發者在凍結前只接觸資格與資料結構，不看真實分數或標籤分布。下列條件不滿足不影響先完成合成訓練。

- 對照[歷史來源規範及曝光登記](../ad_validation/RUN.md)、v2 清單和 lab 後續紀錄。每候選記版本、取得及公開授權、來源系統、設備、時間範圍、取樣規則、標註語義、共享前綴、與舊資料的重疊／重採樣檢查、納排原因及 `lineage_group`。不能靠換檔名、鏡像、相鄰片段或同系統新通道取得獨立資格。
- 每條至少 660 點、順序及間距可解釋、有限且非常數，不依異常位置截段、不按模型難度挑群。使用全部事前合格序列，含已完整標註的純正常。未標註不能當正常。系統級事件標籤套給個別通道的資料另列代理探索。共享來源或同一設備的多條通道納同一群。血緣不明不得進主表。
- 事前登記所有候選與結果揭盲規則，不按異常比例、寬度或標籤內容選組。若 v2 的 R 曾經評分、預覽、用來選方法，排除。若要與仍未開標的 v2 共用 R，須兩方的計畫、全部權重、程式及所有預測先鎖定，合併驗證後共同開標一次，不能先看 v2 成績再決定神經方法。
- 至少四個合格有事件的獨立群才能判穩定性。實際純正常與兩類短事件的分母在開標後核對，不足照報，不依缺口補抽。沒核准來源時記 `R_NF=NOT_RUN`，不能把舊 DEV 或合成改名補足。日後另登記 R 時須使用已凍結的 checkpoint、程式與校準。若調整過，另立版本與確認資料。

## F　新的合成確認及壓力測試

沿用 [tri-v1 原始配方](../tri_validation/RUN.md)與[產生器](https://github.com/kuo1234/time-series-research-discovery/blob/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_validation/driver/cohorts.py)，明傳下表 seed 及新批名。這是生成器內確認，與 R 分開判。這些編號為本計畫的預選值，須先查 lab 是否已有碰撞。

|批次|種子|規格|
|---|---:|---|
|SMOKE_NF|2026122400|四種背景各一對和第一條正常去尾 7 點，共 9 條。只驗流程|
|S10、S11、S12|2026122401、2026122402、2026122403|各 576 條。`_stress(seed,False)`，sin、square、chirp、ar，T＝1440、2880、5760，各 24 對，寬度 1、2、8、24、60、120，幅度 ±2、±4 倍乾淨背景標準差|
|CLOSE3|2026122404|沿用 `_close`，112 個共享 block，672 條。每塊 1 正常及 1、4、16、60、240 點五間隔，近距離取 1、4、16|
|Q4|2026122405|`_square(seed)`，半週期 144，96 個 block、272 對、544 條。分弱內推、外推與跨邊緣，單點無跨邊緣|

ID 原字串沿用 v1 的 family、T、i 或向量、重複、條件順序，將 `tri-v1` 換 `neural-v1`，批名換上表。配對由同一乾淨背景正常與注入分別編碼，絕不將另一側餵給模型。用新 seed 生成前先核對歷史，輸入 SHA、共享背景及 key 再對舊資料和所有角色。先前用過、碰撞或來源不符須在看到成績前另版登記。

## G　凍結、全批驗證與開標順序

1. 先跑人工測例和 SMOKE_NF。凍結計畫、完整程式、切分、訓練與校準清單、全部 seed 的權重、參數、環境、V2 身分、資格和實施範圍。在 PR #123 公布摘要、批次、排除原因與 UTC。另存完整 `isolation.json`。新資料不參與模型選擇。
2. 所有正式批次只讀凍結權重，完整輸出 N0–N7、V2 與已登記對照的原分、遮罩與峰。每條只產生兩視圖，N7 同步取層。預測程序拿不到真值。將完整輸入摘要、每層收據、權重和預測摘要綁入每批 `seal.json`，所有批次先完成，再在同 PR 一次公布所有 seal 的完整 SHA。
3. 仿照 [v2 的全批通行程序](../tri_v2/RUN.md)另起唯讀 CPU 驗證。逐條載入點分和 checkpoint，重播決策。正式融合預測統一使用已鎖定軟體環境、單執行緒 CPU FP32、batch 1 和 eval 模式，讓 checkpoint 重播與正式原分可逐位元比對。ViT 逐陣列及檔案驗收據。每批記返回碼和時間，所有已登記批次都一致才寫 `all_pass.json`。一批失敗不得讓其他批先讀真值。
4. 由另一程序核對公告與通行檔綁定的摘要，確認所有內容未變後才開標。要求 `max(verified_utc) ≤ all_pass_utc ≤ min(reveal_utc)`。登記後缺件或污染明記 `INCOMPLETE`，保留原封存和錯誤，不能刪掉失敗批次重報。傳輸損壞從原包重取並全批重驗。已開標資料不能確認修訂後的新模型。
5. 依[驗收表](EVALUATION.md)逐項出結果。完成任何階段均按 [ZIP 清單](RETURN.md)打包、上傳、重新下載、核對後在 PR 留言。
