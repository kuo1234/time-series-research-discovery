# 原機工作單

[驗證規格](README.md) · [打包與上傳](RETURN.md) · [VLM 後續實驗](VLM.md)

交給原機執行的人員或代理。**請先完成本輪驅動程式，再凍結版本、跑預測及評估，最後一定要打包上傳 ZIP。** 這次交付是實驗規格與執行清單。現有腳本可用來重播前輪，尚無本輪一鍵入口。下列指令只做原機準備及舊版核對，正式流程的介面與驗收列在下方。全部模型、CPU 計算與統計留在原機。

## 1　先取得完整程式

從 repo 工作樹開始，將 `PLAN_SHA` 設為 PR 留言中的計畫提交完整 SHA，保留 LF 與目錄結構。上次遺漏的 `stage4/harness/s4_nuisance.py` 也要保留。下列路徑可依原機調整。建立全新工作目錄，不覆蓋上次 `full/local`。

```bash
set -euo pipefail
umask 077
: "${PLAN_SHA:?請先設定本計畫提交 SHA}"
git fetch --no-tags origin refs/pull/123/head
git cat-file -e "$PLAN_SHA^{commit}"
git merge-base --is-ancestor "$PLAN_SHA" FETCH_HEAD
work=$(mktemp -d "$HOME/ad-validation.XXXXXXXX")
mkdir "$work/code"
root=research/core_synthesis_2026_12_02
git -C "$(git rev-parse --show-toplevel)" archive "$PLAN_SHA" "$root" | tar -xf - -C "$work/code"
cd "$work/code/$root/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/vlm4ts_phase_r/venv/bin/python"
model="$HOME/explore_2612/S12_PAPER11/upstream/model.pt"
eu="$HOME/vlm4ts_phase_r/VLM4TS/src/evaluation/evaluation_utils.py"
"$py" check.py
sha256sum "$model" "$eu"
printf '%s\n' "$work"
```

核對權重 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba` 和作者評估器 `1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae`。下載來源與相容環境見[上輪原機說明](../RUN.md)。沿用 GPU FP32、batch 16、關閉 TF32、推論模式。記錄 CUDA、裝置、驅動、Torch、NumPy、SciPy、pandas、Matplotlib、字型及繪圖後端。勿用 `python -O`。

**回歸只用舊包。** 按[前輪重播第一節](../review/RUN.md)核對 `mp_full.zip` 和 `mp_full_points.zip`。若原機有同版、同摘要的重播紀錄可沿用。把新驅動程式套用到舊點分，A、D、A＋D、雙向基準、三路峰及同段交集應與[舊計分](../review/synthetic/fusion/detectors.csv)和[舊標點](../review/synthetic/fusion/markers.csv)在共同欄位相符。舊 NPZ 沒有 A00 等新欄位，不必重編舊圖。新增欄位在流程測試核對。

## 2　事先固定輸入

### S　同一生成器三次獨立重複

遵守 [cohort.stress](../../../cohort.py) 的 RNG、背景、噪聲、起點與標籤定義。將 seed 明確傳入本輪的產生器副本或隔離行程，不能共用會互相覆寫的全域值。舊 [lab.cases](../lab.py) 內建種子固定，請勿直接把 `--mode full` 的輸出用作新資料。

|批次|固定種子|樣本與用途|
|---|---:|---|
|SMOKE|2026122100|每背景 T＝1440、i＝0 的一對，另將該批第一條正常序列去掉末 7 點、使用獨立 key 作尾端流程測試。只驗流程|
|S1|2026122101|全量正常／注入配對|
|S2|2026122102|相同設計、不同背景實例|
|S3|2026122103|相同設計、不同背景實例|
|Q|2026122104|另行產生方波控制資料|

- S 的背景順序 `sin, square, chirp, ar`，T 為 1440、2880、5760，i＝0…23。每個種子、背景、T、i 使用 `default_rng([seed, family_index, T, i])`。寬度為 `[1,2,8,24,60,120][i%6]`。每寬度各有 +2、+4、−2、−4 倍背景母體標準差。正常側與注入側只差一次矩形注入，距兩端各至少 240 點。
- 每個正式 S 批均應符合上次設計的 288 對、576 條、每個背景 72 對、每個寬度 48 對。每條兩種圖。完整種子分開保存。不可先看第一批結果再改其餘批。
- 用 `ad-v1/{cohort}/{seed}/{family}/{T}/{i}` 的 UTF-8 SHA-256 前 24 個十六進位字元作 pair，在原字串加 `/0`、`/1` 再取摘要作序列 key。輸入為 little-endian float64，保存值摘要。比對舊清單、各批重複和完整配對，出現衝突或重複先記錄並處理，不讓檔名重用快取。
- 評估時將注入位置投影至正常側，分開看兩側都覆蓋、注入才覆蓋、正常才覆蓋、都沒有，峰值標中也重做。正常側始終用空真值算 FP，不能把此位置當正常側的事件。

### Q　方波失分機制

單獨驗證弱注入是否只在跳變邊緣失分。選可配平的平台，**刻意與 S 不同**。每條 T＝2880，無噪方波半週期固定 144 點，每格為 +1 或 −1，噪聲為獨立 `N(0,0.16²)`。凍結下列構造，不從結果挑對模型有利的相位。

1. 寬度 `w ∈ {1,2,8,24,60,120}`，強度 `h ∈ {2,4}`，注入符號 `s ∈ {−1,+1}`，重複 `r=0…3`。每個 `(w,h,s,r)` 用 `default_rng([2026122104,w,h,int(s>0),r])`，依序抽起點 `a = rng.integers(720,2160)` 和長 T 的噪聲。相同格的條件共用起點、噪聲和配對群代碼。
2. 用 `u(t;c,v)=v·(−1)^floor((t−c)/144)` 表示從 c 起一段平台值為 v。外推條件用 `c=a−floor((144−w)/2), v=s`，內推只改 `v=−s`。兩者事件皆在同一平台內。實作用整數奇偶性決定正負，避免負次方的型別問題。跨邊緣用 `c=a+floor(w/2)`，r 偶數用 `v=s`、奇數用 `v=−s`。寬度 1 無法在事件內跨邊緣，該格預設不建立。
3. 每個條件的乾淨背景為 u 加噪聲，複製一條在 `[a,a+w)` 加 `s·h·std(clean,ddof=0)`。逐條獨立正規化、成圖與建記憶。Q 的 key 在取摘要前加寬度、強度、符號、重複編號、條件及側別。另存跨條件共用的 block ID。位置和條件只給評分程序。
4. 按寬度、強度、方向及是否跨邊緣報覆蓋、標點、正常 FP 與事件外陽性點。優先查 2σ 平台外推的 A 對 A＋D、A＋D000、B。對照 4σ 及內推，跨邊緣只比較共同寬度。這些條件相依，不作獨立來源重抽，不計入 S 主結論。

### R　有新來源時的真實資料

在任何新結果出現前，先提交或保存帶時間的 `real_manifest.csv` 與摘要。若尚無來源，填 `NOT_RUN` 及原因，正常完成 S、Q。若當前只找到少數合格來源，全部按原計畫報告，證據不足時不補抽。

- 對照[歷史曝光登記](https://github.com/kuo1234/time-series-research-discovery/blob/11da71334ec8e7d114c20072dcb80db771d3c7e8/research/core_synthesis_2026_12_02/stage4/data_manifests/exposure_registry_v1.csv)、[既有確認紀錄](https://github.com/kuo1234/time-series-research-discovery/blob/11da71334ec8e7d114c20072dcb80db771d3c7e8/research/core_synthesis_2026_12_02/stage4/STAGE4_REPORT.md)、[舊六來源](../../../external.csv)與 lab 的使用紀錄。舊 PAPER11、UCR、TSB-AD-U 已用資料、INCART、MCM、前六來源與其衍生版本都不能自動視作新來源。專案另有保留用途的資料勿挪作本輪。
- 先固定來源版本、合法取得及可分享範圍、來源群、原始設備或系統、時間範圍、取樣順序、單變量通道和標註語義。用全部預先合格的序列，若多通道共用系統級標籤，事先依通道名稱排序選第一個合格通道，另列為系統代理，不納入逐通道確認主表。若同一設備有多條獨立標註通道，合計到同一來源群，另列通道計數。
- 只用時間與值欄預檢。整條長度至少 660、有限且非常數、順序與取樣間距明確、無需看標籤補值或挑片段。檢查來源血緣、完整值 SHA、重疊片段、共用 train 前綴及重採樣。無法排除重複或曝光者列探索表並記原因。不要先看事件密度、事件寬度或模型分數。
- 保留全正常樣本。標籤揭曉後才檢查單點、2–60、有無正常序列。若支援不足，照報缺口。無法分享逐點結果的來源以受限方式交付，公開表只用獲准分享的彙總。

## 3　原機需要補的流程

請以新目錄的驅動程式呼叫舊函式，保留舊程式和舊 seal。先將新增程式、設定、資料清單及各自 SHA-256 一併固定，連同本計畫提交 SHA 記入 `config.json`。若原機無法推程式，回傳包附無私密設定的程式副本。以下是實作順序，不是現有 CLI 的新旗標。

|階段|可沿用的程式|本輪要補的地方|
|---|---|---|
|預檢|[check.py](../check.py)、[舊重播](../review/verify.py)|Q 內推、外推、跨邊緣的幾何斷言，配對與 seed 隔離，反向與零變異單元測試|
|預測|[lab.predict](../lab.py)、[encode](../../encode.py)|替換只支援 smoke/full 的批次與固定筆數。全圖和 V3 皆 fp32，按序列使用獨立暫存，未完整寫入不視為成功|
|點分|[signals](../signals.py)、[multiscale.run](../../multiscale.py)、[原圖對照](../review/counterpart.py)|保留上輪 25 路，原圖另存 A00、A01、A10、A11。在清理原圖 token **之前**從同一 P、M、3×3 重建四種回投。`full_zero` 可核對 A00，`full_MS` 核對 A11|
|同向對照|[transfer.sources](../review/transfer.py)、[explore.signals](../review/explore.py)|補齊八種 D 地址與 A 的融合、A00 對照、時間平移、同段換峰和誤報變體。舊程式在 0.01 略過部分標點，本輪須三檔都保留|
|封存|[lab.receipt](../lab.py)|舊路徑清單、批次與資料 key 已固定，不能直接沿用舊數量斷言。加上完整預測段、候選峰、決策理由與輸出雜湊，評分另開程序|
|評估|[原版檢查](../evaluate.py)、[事件計數](../../../review/points.py)、[時移](../review/lag.py)、[診斷](../review/detail.py)|舊 `detail.py` 內含前輪種子與順序，本輪讀各自生成清單。新增統計單位、長度分層、配對得失、退步案例及[決策表](README.md)|
|輸出|[交付格式](RETURN.md)|產生新回傳目錄、逐檔摘要及 ZIP。分開 S1、S2、S3、Q、R，另附跨批總表|

### 先封存，再揭曉

1. **試跑。** 確認 A 原版可逐條對上作者 `compute_detection_intervals` 與 `window_wise_metrics`。對已平滑融合分數自行作相同 q 閾值，不能傳回自帶 EWMA 的函式再平滑。用人工例子核對空真值、全空預測、貼齊端點、平手、單點、多段覆蓋同事件、單段覆蓋多事件、末端外推、常數與清空。若流程改動，先重做試跑並登記新版本。
2. **凍結。** 先記下實作版本、完整相依檔雜湊、設備、環境、所有方法與清單，固定所有輸出路徑。開標前保存程式碼差異與未追蹤的新檔。不要只記十支原腳本。合成真值可以由生成器構造，預測函式只接收 key、長度、值和固定設定，不接收事件起點、方向、寬度、來源分類或配對另一側。避免在預測記錄洩露這些欄位。
3. **預測及封存。** 同批所有方法共用同一版本點分。可先跑完每個種子的預測並封存，但 S、Q 全部預測固定前不看任何正式分數或標中結果。若 R 一起登記則一併先封存。每批記錄 UTC 開始與結束、成功與失敗、續跑項、程式版本、每個陣列和預測檔案摘要，為 `seal.json` 產生外部 SHA-256。先將各批摘要、版本和筆數貼在 PR #123 再執行評分，不必等回覆。這是流程隔離，無法保證產生者從未見過標籤。
4. **揭曉與重播。** 新程序從事前公布的摘要查驗，再讀取配對及真實標籤。用點分重建區間、各路峰與誤報去留，和封存結果逐一核對後才評分。逐條計數須能回推出來源、各檔、F1-max 及所有對比。S 的觸發比例只以正常側作分母。合成的正常側和注入側不得共同建庫。核對 `peak ≤ covered ≤ events`、每個事件的 gain−lost 等於兩法標中差，三位元聯集與各路邊際總數一致。
5. **遇到問題。** 封存前中斷可在完全相同設定下逐件驗摘要續跑。封存後不能改寫原資料。單純傳輸錯誤可從原檔重打包。看過結果後才改程式或方法，保存舊失敗版本、說明變更與影響，改動版另編號並更換新的確認資料。缺檔、漏跑來源、計數不符或混用快取時先列 `INCOMPLETE`，不可選擇性排除或補零。
6. **回傳。** 評估完成後執行[ZIP 打包與複查](RETURN.md)。保留原機的點分、清單、程式和封存紀錄直到審查完成。若需節省空間，可在每條必要點分和索引對照寫入並核對後清理該條暫存 token。
