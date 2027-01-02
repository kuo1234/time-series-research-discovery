# 原機實作與執行手冊

[規約](PLAN.md) · [驗收和回傳](RETURN.md)。以下由原機操作。雲端未執行原型，先跑本機測試與 smoke，不直接上全量。所有輸出用新目錄，禁止覆蓋 NIGHT14 私有收據。

## 1　盤點及分工

|工作|已提供|還需原機處理|
|---|---|---|
|R|[排名與回退](rank15.py)、[盲封及重播](seal15.py)|快取對齊、候選庫事後上限、分箱、長段損失與等額換入換出|
|B|[特徵匯出](stage15.py)、[跨欄及備援](boxes15.py)、[框外查閱計分](outside15.py)|VP2 摘要與對應、查詢污染和額外 h 消融、前第三框成本配平、密集全中與撤框分層|
|G|[新合成 FP32 實驗](gpu15.py)，含可見性及逐個決策重播|保留結果分族彙總、成對判定、舊私有 JSONL 檢查、污染對照及有條件的缺件補算|
|開標與回傳|[計分接頭](score15.py)、[配對摘要](summary15.py)、[測試](test15.py)、[封包工具](pack15.py)|核現場套件相容性、獨立計分抽查、補齊所有驗收表、匿名化、擴充公開驗證器的科學核帳與發行|

先確認指定快取。原型包附 `night13_plan/{rank13,shared12,branches13,seal13,cf13}.py` 與 `night14_plan/{gpu14,deps14}.py`，請維持相鄰目錄。不需舊原始碼全套即可做 CPU 預測與合成程式載入。原 ZIP 無模型、renderer、GPU 環境、私有資料或官方計分器。**完整開標請用原機原有整套目錄及版本**，勿以剛下載的公開 NIGHT14 ZIP 覆蓋原機夜間工作目錄。

- 必要的 NIGHT11 `manifest.json` SHA-256 為 `7c6400768f33ebe15a8c9c1abfb0ecdea1315bd2f0607657f55749bf98003ef5`。396 份 `blind/<32hex>.npz` 含等長 d、w2、c、c2、deep、fine、local、ink、R6、R7 與整數 boxes。絕不在預測端交付 links、真值、官方 w 或身份對照。
- R 需要 NIGHT14 原機 `cpu/sealed.json` SHA-256 `766e53933cdb39ce0bf453fb01c66d55aa2b92c72939bf245852d6768de83b5b` 和 `cpu/pred/*.npz`。不使用排名彙總代填。若遺失，按 [NIGHT14 重播](../night14/REPLAY.md) 從盲圖另建封存，先逐條核 J14、M2 與 P1 後另釘新輸入。新時間戳不應強行要求等於舊 SHA，也不可刪掉摘要檢查冒充原版。
- B 跨欄需 VP2 原機 `out/REAL_maps.json`、`private/REAL/maps/u*.npz` 內的 s60、embed、dual。從歷史已核對收據取得整份 maps 清單的 SHA-256。若只有現場檔，先核 VP2 歷史輸入、GPU 產物與建置摘要，另簽現場版本，記清缺口。NIGHT11 的 local 並非完整向量。受信任匯出端使用 NIGHT11 links、NIGHT10U links 的原有摘要，按 VP2 key 配對，核 DUAL 回投後的 ink 和所有時間起點。只給盲端兩個欄位。30 重複使用相同輸入。CLEAN16 沒有在此 REAL 索引內，無法用 PEAK 回退證明跨欄可降低正常誤報。
- 原機 Python 3.11+、NumPy、SciPy、pandas。GPU 另需 NIGHT14 的 CUDA、PyTorch、OpenCLIP、eng.py、同目錄 frame.npy 及本地權重。正式計分沿用先前的 night09、night10u、night11、night12、night13、night13_plan、night14、night14_plan、scorecache02、vit_parallel2 及 vit_parallel4 私有資料與程式。先讀 [原機記錄](../night14/manifest.json)，確認 `night14/book.json` 的 SHA-256 為 `5f5f11b6b09dc9761b63291a77340d0fb81f0b495bb1dc0bd441abd2a1d89537`。私有包內需有 meta、opened、labels、原生套件和原 D0 逐窗收據。

## 2　預先檢查

以原機整合目錄 `autofocus_v1` 為起點。可將原型包另外解壓，改 PLAN 路徑。環境變數在不同終端各設一次，WORK 指向同一個原先不存在的專用根目錄。預測端只掛載必要檔，shell 範例描述路徑，隔離權限由實際執行端管理。

```bash
set -euo pipefail
umask 077
export ROOT="$PWD" PLAN="$PWD/night15_plan"
export WORK="$HOME/night15_private_v1"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir "$WORK"
cd "$PLAN"
python3 -B -m unittest -v test15 > "$WORK/test.log" 2>&1
python3 -B seal15.py rank "$ROOT/night11" "$WORK/smoke_r" --cpu "$ROOT/night14/cpu"
python3 -B seal15.py boxes "$ROOT/night11" "$WORK/smoke_b0"
```

測試涵蓋長度下界與補集、兩種讀出、六欄移位、置換中央不改檢索、無對照、保留順位、檔端跨框及無增量等。原機另測錯鍵、變更一個位元、第一檔末尾重疊、左右意見衝突、完全相同側翼、零範數、只有一個框、無框、密集長短混合、完整 D0 回歸。任一失敗記下修改前後程式與新封存時間。每個版本先以人工樣本分別核首框、首窗、標點及跨欄索引。

## 3　CPU 平行程序

R 可以直接啟動。程式先輸出 FREEZE，完成正序與相反檔序逐位核對後才輸出 SEALED。此處的反序是改變資料處理順序，不是翻轉時間序列。保留標準輸出中的雜湊與原始紀錄。

```bash
cd "$PLAN"
python3 -B seal15.py rank "$ROOT/night11" "$WORK/rank" --cpu "$ROOT/night14/cpu" | tee "$WORK/rank.log"
```

B 先在有對照權限的可信程序匯出。下列 MAPS_PIN 為原機核定值。匯出目錄需支援硬連結。將 BANK 印出的 SHA 傳至獨立預測環境，正式全量前確認首四個有向量鍵的 smoke 無誤。

```bash
cd "$PLAN"
python3 -B stage15.py "$ROOT" "${MAPS_PIN:?VP2 manifest digest}" "$WORK/bank" | tee "$WORK/stage.log"
BANK_PIN=$(awk '$1=="BANK"{print $2}' "$WORK/stage.log")
python3 -B seal15.py boxes "$ROOT/night11" "$WORK/smoke_b" --bank "$WORK/bank" --bank-pin "$BANK_PIN"
python3 -B seal15.py boxes "$ROOT/night11" "$WORK/boxes" --bank "$WORK/bank" --bank-pin "$BANK_PIN" | tee "$WORK/boxes.log"
```

若無 VP2，僅跑下列基準取代上段，註明 B1、B3、B2 跨欄臂 NOT_RUN。部分缺失時輸出全檔回退帳與共同可用子集，缺件狀態列 PARTIAL。不能只保留成功換框的小組當主要分母。

```bash
cd "$PLAN"
python3 -B seal15.py boxes "$ROOT/night11" "$WORK/boxes" | tee "$WORK/boxes.log"
```

## 4　GPU 同步開工

使用全新結果路徑。ENGINE 與 WEIGHTS 取自原機，沒有網路下載。執行先確認現場 GPU 配額、裝置與驅動版本。兩個面板分開記帳。先驗 smoke 和開發，再鎖定保留組輸入種子、程式和判定，才執行最後一行。

```bash
cd "$PLAN"
python3 -B gpu15.py "${ENGINE:?eng.py}" "${WEIGHTS:?local weights}" "$WORK/g_smoke" smoke
python3 -B gpu15.py "$ENGINE" "$WEIGHTS" "$WORK/g_dev" dev
python3 -B gpu15.py "$ENGINE" "$WEIGHTS" "$WORK/g_holdout" holdout
```

每次輸出私有逐案 JSON，含六參考、錯配及可見性，重播通過後才有 sealed.json。實際前向張數按 `種子數 × 2 極性 × 2 背景 × 11 族 × 96 張 × 2 次序` 核對。多加的重畫、換欄、重試都列額外成本。精度對照不能假裝與 VP2 逐位元相同。人工稽核請先看有幾案通過兩側有效性，再看中央距離；整批不啟動不能算拒錯成功。其餘 G2 由原機按計畫補齊。

## 5　隔離開標與摘要

先凍結所有要比較的主臂、消融與補臂並公告摘要。R 和 B 可先開標，尚未完成的 G 必須預先記下版本及時間，後續任何改動獨立列探索。依公告核對兩個 SEALED 雜湊，不得從未經核實的新目錄臨時取代。下段從 **原機 night14** 啟動，只讀舊資料，輸出全部指向 WORK。沿用原機 `night10/run.sh` 的環境和共享 CPU 管控。

```bash
cd "$ROOT/night14"
R_PIN=${R_PIN:?announced rank seal}
B_PIN=${B_PIN:?announced boxes seal}
lab15() { bash "$ROOT/night10/run.sh" "$PLAN/$1" "${@:2}"; }
lab15 score15.py priority "$WORK/boxes" "$B_PIN" "$WORK/private_b"
lab15 score15.py alarm "$WORK/rank" "$R_PIN" "$WORK/private_a"
lab15 score15.py native "$WORK/rank" "$R_PIN" "$WORK/private_r"
lab15 summary15.py priority "$B_PIN" "$WORK/priority_ci.csv" "$WORK/private_b"
lab15 summary15.py alarm "$R_PIN" "$WORK/alarm_ci.csv" "$WORK/private_a"
lab15 summary15.py native "$R_PIN" "$WORK/native_ci.csv" "$WORK/private_r"
```

前三個 job 可由不同終端並行。可按 `--parts 4 --shard 0` 至 `--shard 3` 各用不同輸出目錄，摘要最後一次傳入全部四個目錄。整批核對及讀取舊收據會在各工重做。正式原生有 13 條完整曲線，先驗官方套件的快取鍵包含相同階段、程式、y、w、曲線、精度及環境。若舊主機的快取無法寫入，隔離建立新的同版原生快取。不要更動舊收據或把快算塞入正式結果。

`summary15.py` 只產生部分 U350 來源配對摘要。正常、完整短長得失、框外追加、GPU 關卡、事件明細、成本、個別來源與逐刪表、公開驗證器都需要原機另外處理。評分端才可讀取身份、標籤及官方 w。結果出現缺檔、快取不合或跨程序無法對齊，交失敗與影響範圍，不將缺項填零。
