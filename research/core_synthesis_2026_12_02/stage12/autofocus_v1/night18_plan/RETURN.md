# NIGHT18 驗收與回傳

## 面板、三個主比較與門檻

全 870 檔，其中 Full822 主評估＝U350 官方 Eva 子集＋New472。另列 New248、Stock10、UCR152、WSD86、YAHOO224、Tuning48 與 All870。後兩者只描述。所有方法使用相同原生評估窗、NONE 曲線、分母與計分版本，逐檔平均 VUS-PR、AP、Standard-F1。原論文警報 F1 另按來源合併相交邊 E、空框 FP、漏件 FN，算 2E/(2E+FP+FN)，再等權宏平均，零值依舊版。另附總量、一對一和逐點結果。

|Full822 名稱|預先固定的差值|必要反證|
|---|---|---|
|R18|R18−J14 原生 VUS-PR 檔均|對 SHIFT、R_TAPER、R_FLOOR、R17，逐來源及混合檔|
|B18|R18_BAND−J14 同指標|對 WRONG，查長段增益有無排擠短件|
|C18|W2_M1−W0_M0 原框與 PEAK 外精確單點數檔均|對 W1_M1、W2_M0、隨機與錯移，核對每檔實付|

- 依 NIGHT17 `stats17.py` 改比較鍵。23 個原來源按原次序，PCG64(16) 多項重抽 10,000 次，每次整來源成對共用權重。檔均用來源差總和除同次檔數，來源宏 F1 用各來源 F1 差等權。線性百分位雙側 95% CI，中心化雙側 p=(1+次數)/10001，三主比較 Holm。另報絕對分數區間、去 YAHOO、逐一去來源、去最大兩個正貢獻、來源等權、檔均、最差 5% 檔及長短組。單一來源不作推論。
- **排名**各臂中報到 .69/.70 須按未四捨五入檔均，分開列 U350 和 Full822。若絕對分數下界未過只稱點估達標。稱開發穩定須對 J14 差下界>0、Holm<.05、逐一去來源最小差>0、New248 及混合組不退、勝過對應錯移。達標不代表警報更佳。舊庫上限不能約束新曲線。
- **警報**兩方向各自在固定 .1 和等點對 M2 驗。每件長段接觸、原分峰、平滑峰、逐件覆蓋點數不得退，另驗舊短件及密集雙中零毛失、無新增正常點或空框。只有兩方向作者宏 F1 配對差下界都正、正常點嚴格減且空框不增、一對一不退，才提議再驗。等框等點、.01/.001 為敏感度。這是篩查，另封確認才主張正式全面改善。跨新舊框用固定原框檢查其內的點和覆蓋，另列重切框的相交邊。
- **定位**主差下界>0、Holm<.05、去最大來源仍正、原額一致、既有單點、2–60、長件、舊逐框長件邊和整群全中零毛失，正常標點下降、重複不增才通過。H18 另付名額，不併入 C18。任何舊件毛失先列明，平均淨增不能抵銷。G 只報合成，不切換真實系統。
- 錯清單、漏標、洩漏、封存不符或預算錯誤標 INVALID。少收據 INCOMPLETE，未執行 NOT_RUN，無機會 NA。若三線都退，交付失敗與上限即可，不在同批調閾值。

## 原機製作 `night18_results_v1.zip` 及 `.zip.sha256`

一個同名頂層目錄，逐成員內部 `SHA256SUMS` 排除自身，附可離線執行的 `verify_public.py`、執行命令與驗證日誌。解壓前核對外部摘要、重名／越界路徑與 CRC。PR #128 留結果連結、commit、摘要及停止項。請勿將私有快取誤包。

|檔案|最少內容及可檢查條件|
|---|---|
|README.md、manifest.json、protocol.md、deviations.md、code/、tests.txt、decision.md|S0/S1/S2 時間和摘要、版本、環境、舊快取重用、各臂收據數、CPU/GPU 成本、命令、實作差異與各主張的判決|
|regression.csv、native.csv、ranking.csv、rank_change.csv|舊 24×870=20,880、新 6×870=5,220，共 26,100 筆唯一收據的核對數。逐臂分面板、指標、漏件、改分、回退、交換上限及轉移。原機每來源至少抽一檔每臂無快取複驗，原生差≤1e−9，彙總差≤1e−10，整數和舊座標完全一致|
|cluster.csv、paired.csv、sensitivity.csv、oracle.csv|comparison,group,n,total，主比較各 23 列，23 組 n 合計 822。另附各臂絕對分數統計、警報宏比較 n 每來源 1、來源壓力、檔案類型、重圖、庫與保護層|
|alarm.csv、components.csv、trim.csv、peak_cross.csv|分方向與政策、權重、邊數、長件縮短、空框、正常點、原分和平滑峰、配對流失。原邊際 Bi 4,295 框與 2,122 空，CAP240 9,192 與 6,083 空|
|outside.csv、capacity.csv、dense.csv、flow.csv|K、窗池、枚數、正常/重複/新增、可見與精確毛增失、上限與見證核對數。Full822 原 20,550 枚=19,080+510+960，目標 20,254=19,277+306+671|
|h18_summary.json、intersections.csv、h18_funnel.csv、h18_ceiling.csv|共用摘要、實際機會和全零列。全體原 Bi 單點平滑獨有 107、原分獨有 121、共有 42、D0 345。2–60 依序 48、328、310、901。不可用欄名猜誰命中|
|synthetic.csv、gpu_receipt.json|母波、操作、反例、格與點的獨立消融、處理成本或未執行原因|

各表含面板、臂、基準、分母、缺失與狀態。提供匿名來源彙總，無需公開逐檔序列、真值、點分、圖、題單、座標、私有鍵、逐事件表、路徑及權重。公開驗證至少重算上述守恆、CI 與 Holm，逐件安全只由原機獨立檢查。

### 原機打包範例

原機先產生只含可公開成員的全新結果目錄和無網路依賴的驗收器，檢查完成後在父目錄執行。封存用 ZIP，請勿覆蓋前批資產。

```bash
set -euo pipefail
dir=night18_results_v1
test -d "$dir"
test ! -e "$dir.zip"
test ! -e "$dir.zip.sha256"
test -z "$(find "$dir" -type l -print -quit)"
(
  cd "$dir"
  find . -type f ! -path ./SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
  sha256sum -c SHA256SUMS
  python3 -IB verify_public.py
)
zip -X -q -r "$dir.zip" "$dir"
sha256sum "$dir.zip" > "$dir.zip.sha256"
sha256sum -c "$dir.zip.sha256"
tmp=$(mktemp -d)
unzip -q "$dir.zip" -d "$tmp"
(cd "$tmp/$dir" && sha256sum -c SHA256SUMS && python3 -IB verify_public.py)
```
