# REL2 原機 CPU｜從答卷拆出機制

## T0　固定輸入與驗收

以下在 relation_v2 執行，所有輸出另存新目錄。PIN 變數由原機封存日誌填入，不要在評分時對待驗檔重新生成期望摘要。盲程序只給必要的唯讀輸入，評分程序才可存取真值。舊檔早已曝光，這是重播隔離。

```bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
P="$WORK/private"
mkdir -p "$P" "$WORK/public"
python -B -m unittest discover -s code -p 'test_plan.py' -v
```

- [REL1 H 執行 6df32e79](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vlm-rel1-6df32e79)、[DEV 執行 88016d52](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vlm-rel1-dev-88016d52) 的兩個 ZIP 同名，分開保存。核對外部 SHA-256 和內部 SHA256SUMS。公開表能做集合核對，位置重播需私有檔。LOCAL2 規則參考 [predict.py](https://github.com/kuo1234/time-series-research-discovery/blob/09d67298/research/core_synthesis_2026_12_02/stage12/vlm_local2/predict.py) 中 candidates 與 parent。
- 私有 DEV1 需要 predictions.json、queues.json、freeze.json、Bi/CAP240 的 .pred 和 .json 索引、索引所指 NPZ。若只剩 queue.json 與 .answers，可在副本用原 REL1 views.collect 恢復並驗原 .pred 指紋。只有合併票時，仍可重播 2×2×2，不能推斷各視圖分歧原因。缺私有位置時只交公開核對，標示 SKIP，不重問。
- 原始 d、平滑 H、警報 mask、母框、P0 分五項重建。H 比原摘要，DEV1 需再與獨立入口 score_u 的原始輸出對照。新資料先用主系統封存，再用 prepare.verify 比對。不得靠常數表示未更動。盲選時不讀來源、事件表、15 件清單或診斷結果。每檔留零名額列。
- 原機加做反例測試。調換檔案或方向、漏一個格、時間偏移一點、重複收據、換序映射錯一格、末端截斷、位置碰 P0、只保長件數但換掉事件、保事件卻換掉母框，驗收須攔下。再把真值改名或隔離，重算盲選座標應完全相同。

## C1　舊 DEV 的完整消融

```bash
nice -n 19 python -B code/prepare.py DEV1 "$DEV1_PRIVATE" "$P/dev1.pred"
# 記錄印出的 DEV1_PIN，再切換至評分程序。
nice -n 19 python -B code/audit.py "$P/dev1.pred" "$DEV1_PIN" \
  "$DEV1_LABEL_DIR" "$DEV1_LABEL_DIR/labels.json" "$DEV1_LABEL_PIN" "$P/dev1.score"
```

原 labels.json 以匿名鍵對應 file 與 sha256，檔案為同長一維 0/1 NPY。可在隔離的評分目錄按原相對路徑還原。用 [REL1 判定程式](../relation_v1/code/protocol.py) 對回全部舊臂。Bi 與 CAP240 各 4 檔、16 點，池各 25／31 框。舊 V4 應各只增 F03/E873，正常 12→10、9→8，重複 4→5、7→7。若前版指紋不符，先留錯誤報告。

|位元 BGP|框 B|格 G|點 P|問題|
|---|---|---|---|---|
|000|原前 K|原分|最高點|HEIGHT_GRID|
|001|原前 K|原分|MICRO|單獨定位能否有效|
|010|原前 K|關係|最高點|只換格能否有效|
|011|原前 K|關係|MICRO|新格需不需要改點|
|100|接受優先|原分|最高點|只換框有沒有收益|
|101|接受優先|原分|MICRO|換框後靠原格定位是否足夠|
|110|接受優先|關係|最高點|關係選格有沒有加值|
|111|接受優先|關係|MICRO|舊 true 臂復現 V4|

對 true、plain、sham 各跑八格。B 按有共識且任一格為 NEW 或 FIX 優先，再按原序補足，不依 G、P 結果排序。G 僅比 NEW > FIX > 其他，平手回原格。P 只在所選格換點，無有效一致座標回原分最高。無合法 sham 的檔另列，三臂歸因限全池都合法的相同檔。共同對照列不可當成獨立樣本。

[effects.py](code/effects.py) 逐檔對每一指標輸出每個因素的四個條件差及平均，例如 P 為 001−000、011−010、101−100、111−110。另算以 000 為起點的七項分解，BP 為 101−100−001+000，BGP 為 111−110−101−011+100+010+001−000。七項總和須等於 111−000，不能再加平均主效應。報逐件轉換、正常、重複及長件代價。識別的是既有答卷下**讀出決策**的作用，不能將共用同一張圖的 B、G 當成獨立提問。

額外反證用 CENTER、NEAR、DIVERSE、固定雜湊次序 HASH、只換末框 last、同級不提前 tie_off。對 E873 列原前四與換入第 8 框的格號、原分偏移、兩張解碼、入選/被擠出及所得。以 101 對 100 查改點、111 對 101 查格、101 對 001 查框。另由原機重算每種 REFUSE 對同檔同實際額度 PREFIX。拒答不等於少付推論費。

## C2　U350 差集與同額重播

```bash
nice -n 19 python -B code/prepare.py H "$LOCAL2" "$BASE" \
  "$REL1_H/private/cpu/roster.csv" "$P/h.pred"
# 所有盲臂已寫入，登記 H_PIN。以下在評分端執行。
nice -n 19 python -B code/audit.py "$P/h.pred" "$H_PIN" "$TRUTH" \
  "$BASE/out/roster.csv" 079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58 "$P/h.score"
```

LOCAL2 需 public/pred_seal.json、private/鍵.json.gz。BASE 需 out/pred_seal.json、out/roster.csv、private/鍵.npz 的 M2_NONE。TRUTH 為原機對應鍵.npy。舊 roster 僅給出 split=u 鍵，必要時先在另一程序去掉來源欄。核對 350 檔名單與原 H 的匿名鍵映射。各方向原 HEIGHT 與 ADD1 額度為 463／498，同格 SEC_MAX 與 MICRO 為 368／396。

**先核對程式的集合關係。** LOCAL2 對每個可追加母框取一個 ADD1 位置。只有該候選的 MICRO、同格最高、中心、鏡像四點均在框內且都避開 P0 時，才保留 EXTRA 組。設全部可追加框為 F、共同框為 C。逐框驗 C 包含於 F，且 C 上的 EXTRA_MICRO 就是 ADD1 的同一座標。任一失敗先查版本。

每檔每方向以事件集合記 H=HEIGHT、A=ADD1、S=EXTRA_SEC_MAX、M=EXTRA_MICRO，皆含相同 P0。以下只取單點。核對 A∖H 有 35 件、M∖S 有 20 件、交集 20，兩方向 ID 全同。令 D=(A∖H)∖(M∖S)。對 D 中的每件出兩方向各一列。

1. **已中** D∩M 同時也被 S 命中。單點只有一個座標，母框互斥。這種情況在原分對照上就能中，不能重算一次補救。
2. **真漏** D∖M 應全在 F∖C。逐一重建原五點格。由原始 evidence、舊格和分數查最高、中心、鏡像是否越界或碰 P0。可同時有多個原因。另查缺視圖、去重、負參考、答卷未一致等上游原因，但已由 ADD1 命中的點不應無故標成從未被詢問。證據不全記 unknown。
3. **保護代價**查同框 H 原位置、P0、A 位置、所有同框長件邊及各方案是否仍命中。將新增單點與犧牲的原短件、長件及將正常改為重複分列。去掉 S17、S19、S22，逐源各移除一次，再三者同時移除。不要把兩方向加總。

在 F 每框給一點，額度與 HEIGHT 相同。LIFT_SEC_MAX 為 C 用 S、其餘用 H。LIFT_MICRO 為 C 用 M、其餘用 H。OUT_ONLY 為 C 用 H、其餘用 A。原 ADD1 為兩者都開。先沿 H → LIFT_SEC_MAX → LIFT_MICRO → ADD1 比較「原分參考位置變更」「同格改點」「放回 C 外位置」。再用 H、LIFT_MICRO、OUT_ONLY、ADD1 做二因子交叉，量化重複抵銷。同列 LIFT_CENTER、LIFT_MIRROR。C 內同格結果受歷史篩選，SEC_MAX 對 HEIGHT 涉及不同位置規則。

## C3　不看標籤保長，開標後量上限

[blind.cover](code/blind.py) 對每個要從 h 改到 x 的追加點，檢查所有長 61、含 h 的合法區間。長度 n 下，其起點是閉區間 [max(0,h−60), min(h,n−61)]。對保留的同母框 P0 與擬議 x 也算起點區間，兩者聯集完整蓋住 h 的起點區間才允許改動，否則留 h。n<61 無保長限制。此法沿用 LOCAL2 cert 的區間觀念，改為保護追加點並計入同框 P0。

**理由**是任一長度至少 61 且包含 h 的原事件內，都有一個含 h 的連續 61 點子段。保住所有這些子段就能保住該母框對長事件的命中。不可把其他母框的點拿來代保。此規則保守，不能保證 2–60 或原單點不退，也不適用任意換框。比較 LIFT_MICRO、OUT_ONLY、ADD1 各自有無 L61。列嘗試、真正移動、被擋、擋對的長件損失、誤擋的短件收益。

[audit.exact](code/audit.py) 在開標端另算固定 F、每框一點的上限。位置限該母框公開規約的歷史臂座標聯集，不允許任選整個母框。先強制 H 逐框長件，再鎖原 20 件，嚴格版本另鎖 H 所有原短件。必保事件先匹配，再以增廣路加目標，餘框補 H。目標分 D 全體及真漏兩版。真漏版另鎖 D 中已由 M 命中的事件，防止以舊換新。各比實際真值保長與額外 L61 限制。報不可行並交衝突邊，不能偷偷放寬鎖。**實際命中、盲規則可用座標上限、知道真值的可行上限**三者分開。

原機用另一實作按事件相連的框拆成連通分量，小分量完整枚舉，大分量可用整數規劃。每框一點，命中變數等於覆蓋選項的 OR，強制每條 H 長件邊、每個鎖定事件，最大化相異目標數。重播最優解再檢查每一個鎖。若上限低於目標，先列出同框名額衝突與 L61 的保守代價。若可行但盲選失敗，再針對決策改進。禁止按開標結果逐件挑臂。

## C4　REAL3 既有答卷

以 REL1 H 工作區的 h.json、h_audit.json、歷史五階段 queue.jsonl 與 answers.jsonl 回查。舊 73 點組與新池 178 點組分開。固定已有可配對格，比較最高、中心、歷史雙視圖 MICRO、鏡像及 L61。未問格只計供給。依檔列框外、框內未排、只有粗格、無第二格、格內無合法點、已問未一致、格內偏離、重複或名額不足。以原來的相同母框限制重建保長上限 13／23／28，補匿名相交邊與見證。這條需接舊 MULTI1 工具，缺原檔時不以新圖填補。
