# 原機工作單　先補查舊資料，再跑未見樣本

[三組設計](README.md) · [驗收與統計](EVALUATION.md) · [ZIP 回傳](RETURN.md) · [固定參數](protocol.json)

**執行分兩階段。** 第一階段只用 CPU 和上輪封存，不重新推論。第二階段才為新資料各編一次原圖和 V3，後續比較全用同一批點分在 CPU 完成。兩階段都由原機操作，試跑、補查及正式輸出分目錄保存。無需 VLM 或任何額外模型。

## 0　取回版本，保護舊檔

從完整 repo 的工作樹開始。先把 PR 留言中的本計畫 **40 位提交 SHA** 放進環境變數 `PLAN_SHA`。下列指令只取得計畫、舊實作與準備目錄。請用原機相容的 venv。不要在有舊評分的目錄就地改版。

```bash
set -euo pipefail
umask 077
cd "$(git rev-parse --show-toplevel)"
git fetch --no-tags origin refs/pull/123/head
git merge-base --is-ancestor "$PLAN_SHA" FETCH_HEAD
git fetch --no-tags origin refs/heads/exec/s12-ad-v1
V1=0d9dfefc7d237371aa87cf4ea12958254e0640fb
V12=79b3b63be6abc9dd116338b8b9d15f7c869315b8
ROOT=research/core_synthesis_2026_12_02
MP="$ROOT/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp"
WORK=$(mktemp -d "$HOME/tri-v1.XXXXXXXX")
mkdir -p "$WORK"/{plan,old-v1,old-v12,cpu,smoke,formal,delivery}
git archive "$PLAN_SHA" "$MP/tri_validation" | tar -xf - -C "$WORK/plan"
git archive "$V1" "$ROOT" | tar -xf - -C "$WORK/old-v1"
git archive "$V12" "$ROOT" | tar -xf - -C "$WORK/old-v12"
git worktree add --detach "$WORK/code" "$V12"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY="$HOME/vlm4ts_phase_r/venv/bin/python"
MODEL="$HOME/explore_2612/S12_PAPER11/upstream/model.pt"
EU="$HOME/vlm4ts_phase_r/VLM4TS/src/evaluation/evaluation_utils.py"
printf '%s\n' "$WORK" "$WORK/plan/$MP/tri_validation" "$WORK/code/$MP/ad_validation/driver"
```

若舊實作分支已清理，按完整提交取回，或用結果包 `code/` 的同版檔案配合相同依賴。保留完整目錄層級及 `stage4/harness/s4_nuisance.py`。`PLAN_SHA` 是文件版，`V12` 是舊程式，兩者不同。正式實作請另存新提交或完整程式清單摘要。舊程式的 `PLAN_SHA`、固定批名和輸出格式不會自動更新。

## 1　第一階段 CPU 補查，交付 ad_cpu_audit.zip

### 1.1　先核對輸入

|來源|必用內容|定位|
|---|---|---|
|[v1](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-ad-v1-0d9dfef)|S1、S2、S3、Q 的 `ad_v1_results.zip` 與同批 `local/*.npz`|同生成器舊樣本，DEV|
|[v1.2](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-ad-v12-79b3b63)|R_P11、R_EXT6 的同名結果包及同批點分|已曝光，EXT6 曾選法。合併摘要重列的 S 不再計入|

優先使用原機唯讀副本。兩個 `ad_v1_results.zip` 必須分開解壓。比對[上輪公告、原始 ZIP 與 seal](../ad_validation/review/AUDIT.md)、[六批清單](../ad_validation/review/evidence/coverage.csv)。逐批核對 `manifest.csv`、`seal.json`、`checks.json`、兩份 `predictions/*.csv.gz`、`tables/*.csv.gz`、NPZ 檔名與每路收據。若只有 ZIP，按舊包 README 由收據恢復本地側檔，保留原 seal。缺少逐點資料時先交能從舊表得到的項目，缺項列 `INCOMPLETE`，不要用模型重算來冒充封存。

CPU 補查以 `CUDA_VISIBLE_DEVICES=''` 的獨立程序進行。原腳本入口見 [v1.2 的 W2 說明](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/NOTES_W2.md)。重播先用對應封存版本。新增分析讀取唯讀輸入，另寫 `WORK/cpu`，不修改舊 seal、checks 或預測。若原機真值已不在，舊表可核對原結果，但不能猜出新標點的命中。

### 1.2　照順序完成六項補查

|步驟|原機要做的事|輸出與驗收|
|---|---|---|
|C1　重播|重現 A、A＋D、A＋B、A＋D000 原區間，F／Bi 三檔全跑。核對 A11＝A、B11＝B、D111＝D。核對 A 單向三檔歷史 ORIG|`checks.json`。釋出版比較要 P11 492/492、EXT6 42/42 逐條計數相符。與刊載 Table 1 的 A4 差距另保留，不能改標籤追分|
|C2　先修兩個判決問題|按精確寬度獨立配對，修正或暫停舊 `widths.capacity`。將數值條件與研究資格拆開，禁用舊 `cross_domain` 直接下結論|`width_check.csv`、`claim_status.csv`。回歸例見下。原三大類、實際覆蓋、標中、TP／FP／FN、F1 逐值不變|
|C3　警報與三路峰|六批分開，S1–S3 再按背景合併。上述四種區間均做同段換峰，補齊 A＋B 缺的 L、G、M₀ 及組合。檢查三路八格、四候選配對、單點競爭|`location_by_mask.csv`、`overlap.csv`、`capacity.csv`。上輪 `detect.FULL` 不含 A＋B，請從已存 NPZ 與原區間重取峰，不能把缺列當零|
|C4　誤報|按[去留規則](EVALUATION.md)重播三組的 raw、weak、guard、quota。A＋D 保留原樣作舊對比。三檔、方向、來源、T 與純正常分列|`risk_by_arm.csv`、`controls.csv`、`contrasts.csv`。原樣對同向 A 和 A＋D，變體對原版、母臂和同規則 A。特別列原 A 有碰到、融合後失去的短事件|
|C5　敏感度|保留 P11 完整版，分開做下列排除與索引對照，每次從剩餘序列重新合計並取最大|`sensitivity.csv`、`index.csv`。所有切法全列，不能用最好的子集代替原樣結果|
|C6　正常觸發|只用舊 S1–S3 正常側，按 T、偵測器、方向凍結 [cal95](EVALUATION.md) 所需的峰值門檻。不得把同一批的校準表現報作測試|`calibration.csv` 與 SHA-256。新批預測前固定。缺漏只阻擋 cal95，主方法照跑|

**兩個必做的回歸測例**

- 對[舊 A1 反例](../ad_validation/review/evidence/width_issue.csv)要求每寬度 `peak ≤ capacity ≤ covered ≤ events`。另造同一警報碰到寬 4 和 6 的兩件真事件。任一寬度單獨配對上限各為 1，整個 2–60 類別也只能為 1。事件先後互換後仍相同。逐事件欄位不再冒充容量。
- 模擬資料集數字都通過但已曝光、獨立群不足四個、完全沒有 R、真正合格但批名不是 R_P11 四種情況。前兩項不得宣稱獨立通過，第三項 R 為 `NOT_RUN`，第四項按血緣與數值規則判決。跨域必須同時檢查 S、R 及資料資格。

**C5 的固定切法**　每次只改一項。排除上輪 v1.2 記錄的 8 條近常數輸入（MSL_S-2、MSL_T-5、SMAP_A-1、SMAP_P-4、SMAP_R-1、SMAP_G-2、SMAP_G-3、SMAP_D-8），另做排除 `dev_overlap=1` 的 69 條。重複值按 `input_sha256` 分群，各群以 `(source,name,key)` UTF-8 字典序最小者為代表，再另列最大者敏感度。不得用同值假定標籤一樣。再分別移除 Yahoo A1–A4、NAB 五組、NASA MSL／SMAP 整個家族。全列保留數、來源、固定檔與最佳檔、FP／FN 及兩類短事件。原機保留細目，公開只交彙總。

另外用原分做 A＋D000 對 A＋D111、對稱零起算及 B 對照。沿用[舊相對時移定義](../ad_validation/README.md)，去頭尾各 32，在 −32…32 找 `corr(D111[t],D000[t+k])` 最大的最小 k。正為前者提前。固定將 D000 提前、延後 16 點，端點複製，先移再平滑，僅供機制比較。原方案不移動任何警報。全部補查均屬開發結果，若想據此改公式，先另立版本和新登記，不能暗改本輪。

## 2　第二階段　新資料事前登記

本輪使用新命名空間 `tri-v1`。[舊產生器](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/cohorts.py)只沿用抽樣順序與背景定義，請明傳新種子。正式資料派生前，核對原機曝光紀錄。任何既用過的種子或輸入碰撞須在看結果前另版登記，禁止抽到效果好才停。

|批名|種子|預期規格|用途|
|---|---|---|---|
|SMOKE|2026122200|四背景各一對，加第一條正常側截去末 7 點，另設多事件人造單元測例|只驗流程，不計分|
|S4、S5、S6|2026122201、2026122202、2026122203|每批 288 對、576 條|唯一新合成主樣本 S|
|CLOSE|2026122204|112 個共用背景區塊，每塊一條正常與五條注入，共 672 條|多事件與同段競爭|
|Q2|2026122205|96 個方波區塊，272 對、544 條|平台與邊緣壓力測試|
|R_NEW|依事前清單|未見獨立來源，保留所有合格正常樣本|獨立真實驗證。沒有清單時填 `NOT_RUN`|

### S4–S6　和上輪相同的單事件問題

沿用[前版 S 規格](../ad_validation/RUN.md)與 [cohort.py](../../../cohort.py)。背景依序為 sin、square、chirp、ar，T＝1440、2880、5760。各背景與 T 下 i＝0…23，`default_rng([seed,family_index,T,i])`，原樣呼叫 `_stress(seed,False)`。寬度依 `[1,2,8,24,60,120][i%6]`，每寬度各有 +2、+4、−2、−4 倍乾淨背景母體標準差的矩形注入。兩端距離至少 240 點，兩側獨立成圖、建庫、定門檻。SMOKE 用 `_stress(seed,True)`，截尾一條用獨立 key。

正常側用空真值評 FP。評估時另把注入位置投影回配對正常側，對「覆蓋」和「標中」各列兩側皆有、僅注入、僅正常、兩側皆無。可辨識原本就容易亮起的背景。投影不能回寫正常側真值。

### CLOSE　固定背景，只改間隔

1. T＝2880。對每個背景、下列寬度向量的零起算編號 p、重複 r＝0…3 建一個 block。寬度向量依序為 `[1,1]、[1,8]、[8,1]、[8,24]、[1,120]、[120,1]、[1,1,1,1]`。各自間隔 g 為 1、4、16、60、240 個完全正常點。
2. 每塊用 `default_rng([2026122204,family_index,2880,p,r])`，照 `_stress` 同順序抽相位、噪聲及建背景，跳過原注入起點。令 `span_max=sum(widths)+240×(len(widths)−1)`，抽 `a=int(rng.integers(240,2880−240−span_max+1))`。五個間隔共用乾淨背景 x、a 及幅度。各條從 x 重新複製，不累積前一條的注入。
3. 第一件起點為 a，下一件起點等於上一件半開右端加 g。事件 j 從 0 起算。r＝0、1、2、3 的幅度係數依序為 `+2、−2、4×(−1)^j、−4×(−1)^j`，全部乘 `std(x,ddof=0)`。事件段內加該值。強度與正負配置有耦合，只分格報告，不能用來單獨推論方向效應。
4. 每塊只存一條純正常序列。整批及近距離子集各自只納入這一條一次，逐 g 對照可共用，不把五份分表相加。每條注入側真事件數要等於向量長度，標籤不得跨越中間的正常點。記錄多件被一段圈住、完全漏掉、正確拆開及一件被多段重複計 TP。按 g、寬度向量、背景、強度和各臂比較。禁止套用舊版每對恰兩條或每條至多一事件的假設。

### Q2　保留上輪的反例

用 `_square(2026122205)`，沿用[前版 Q 規格](../ad_validation/RUN.md)的 T＝2880、半週期 144、六種寬度、兩個強度、兩個方向及四次重複。每個條件各自配正常與注入，原起點及噪聲跨內推、外推、跨邊緣條件共用。單點無跨邊緣格。用新 block ID 取代舊前綴。先讀強度 2 的正、負單點內推，再對照外推、長事件及強度 4。三組、原版及固定保護法都列出失敗格，不納入 S。

### R_NEW　獨立資格先於分數

- 先按[原 R 來源規格](../ad_validation/RUN.md)查歷史曝光表、上輪 P11、EXT6、O1、舊確認集、原機研究紀錄及已使用的資料衍生物。共同設備、相鄰切片、同一原檔或重採樣、同一系統換通道、同來源改名均不能冒充新獨立來源。專案另保留的資料不挪用。原本登記過的 R_P11、R_EXT6 不得改名送入 R_NEW。
- 先以版本、授權、設備／系統、時間與值摘要、重疊檢查和標籤語義審定血緣。每條至少 660 點、有限、非常數、順序與間距已知，無需真值挑片或補值。用完整合格序列。可獨立標註的同源通道歸同一群，僅有系統層級標籤的代理通道另列探索。純正常必須有完整標註支持，未標註不可當成正常。
- 預測前記錄所有候選、納排原因、不可分享事項及 `lineage_group`。獨立性未知或資格不符放探索表。不可先以異常率、寬度、模型表現選群。若正常或事件類別不足，開標後明列缺口，不能再補抽有利資料。
- 尚無合格 R 時照交其他批次。日後追加 R 須先登記新清單，以完全相同的凍結實作、方法、閾值及統計另行封存。若用新結果選過方法，必須另版規劃確認。

### 共用識別方式

合成 ID 是規定 UTF-8 字串的 SHA-256 前 24 個十六進位字元，整數用十進位，不加前導零。S 的 pair 原字串為 `tri-v1/{batch}/{seed}/{family}/{T}/{i}`，Q2 的 block 原字串為 `tri-v1/Q2/{seed}/{w}/{h}/{s}/{r}`，附加 `/{condition}` 為 pair 原字串。各自從 pair 原字串附加 `/0` 或 `/1` 得正常或注入 key 的雜湊輸入。CLOSE 的 block 原字串為 `tri-v1/CLOSE/{seed}/{family}/{p}/{r}`，附加 `/normal` 或 `/gap/{g}` 得序列 key 的雜湊輸入，pair 留空。SMOKE 截尾條另加 `/tail`。保存 little-endian float64 值摘要。跨批核對 key、舊清單、重複輸入及快取版本，禁止用檔名代替內容摘要。

## 3　原機實作與封存順序

請以新工作樹中的 v1.2 驅動程式為起點，先完成下列更動。這是待實作的工作清單，直接執行舊版 CLI 會產生上輪方法。

|入口|必改內容|
|---|---|
|`cohorts.py / real.py`|明傳新種子、區分 pair 與 block、CLOSE 多件、R 血緣、資格和純正常。不要寫死舊批次名或 492／42 筆|
|`scores.py / predict.py / seal.py`|更新計畫與程式摘要、不同批數及新路徑，固定兩圖一次取完 29 路分數，主方法和次要預測先封存，記錄非有限值與資源使用|
|`detect.py`|A 共用一套原段，A＋B 加入完整換峰。各臂各自做去留規則，新增校準表輸入。預測只收匿名 key、值或點分、T、凍結設定。不可讀真實來源、注入條件、配對另一側或標籤|
|`evaluate.py / stats.py`|真值在重播後才接入。多事件、每寬度容量與候選限定配對、區間和定位分表。補全同向與跨方向配對、雙層重抽和資格判決，主臂改為原樣雙向 A＋B|
|`export.py`|掃描原始碼與輸出，實作[公開白名單及分包核對](RETURN.md)。原版匯出器不得原樣用於新的 R|

1. **預檢。** 核對權重 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba` 與作者評估器 `1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae`。沿用 FP32、batch 16、關閉 TF32、推論模式，記錄 CUDA、GPU、Python、Torch、NumPy、SciPy、pandas、字型及繪圖後端。禁止 `python -O` 關掉斷言。記錄所有實際指令，不將特定機器私人路徑放入公開版。
2. **試跑。** CPU 測例涵蓋全空、全常數、同高峰取最早、左閉右開、截尾外推、近常數、重複 TP、真假值隔離、配對與多段多事件、零名額、救援點在段外或剛好相距 4／5 點、嚴格檔恆等、正常校準平手、相同檔重播與損壞檔拒收。再跑 SMOKE 兩圖、完整封存到解包。若啟用並行，核對單程序、並行與中途中斷續跑的同輸入輸出一致。
3. **登記。** 先固定計畫 SHA、實作提交、完整相依檔摘要、`protocol.json`、環境、校準表、預測清單與 R 資格，記錄 UTC。舊版相依檔、外部作者評估器及未追蹤新增檔都需入清單。若程式未公開提交，交付乾淨可重播的原始碼及指令。
4. **預測。** 依批次一次完成並寫入新目錄。每條只編碼兩個視圖，保存未平滑分數、所有母段、所有處理的去留、各定位器的候選點與同分資訊。每批完成後寫不可變的 `seal.json` 和外部摘要。同設定同輸入才可在封存前按收據續跑。不能先開 S4 看表現再決定其他批次。
5. **公布再評分。** 一起登記的正式批次全部完成預測後，先在 PR #123 留下版本、資料資格、每批筆數、清單及 seal SHA-256，才啟動新的 CPU 程序。以公告摘要驗 seal，逐一比對所有 NPZ、陣列、區間、峰及去留決策。全部一致才載入標籤評分。保存驗證、開標與結束 UTC。這道隔離不能把舊資料變成未見資料。
6. **核對與回傳。** 由逐條計數回推每來源每檔表，核對單向 A 與釋出版評估器的區間和三檔 TP／FP／FN。雙向 A 以同一評估器輸入 Bi(A) 且關掉內建平滑。換峰不得改變區間或計數。依[驗收文件](EVALUATION.md)輸出判決及缺口，再按[打包單](RETURN.md)上傳。
7. **失敗處置。** 封存後不得覆寫。漏檔、評分不一致、錯版本、預測讀入真值或意外曝光時標受影響部分 `INCOMPLETE`，保留舊版及問題清單，能獨立完成的批次繼續。純傳輸問題只從原檔重打包。開標後若改方法、挑候選或改閾值，需另編版號及確認資料。單純修報表另列舊值、新值、影響範圍及不變欄位。
