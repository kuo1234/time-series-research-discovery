# 同框名額與統一讀出｜CAPACITY01、READOUT01.1 候選證據複核

[PR #131 分工][task] · [固定提交 b170cbcf][commit] · [兩份封存及 SHA-256][release] · [候選證據索引](EVIDENCE.md) · [獨立標準庫核對程式](check_controls.py)

> **後續狀態**　文末 §7 已釐清 §1 的文字錯置。CAPACITY01 的同保問題見[原機 CPU 補查計畫](CONTROLS_CPU_PLAN.md)。

> **CAPACITY02 後續**　[同保與勘誤收據複核](CAPACITY02_REVIEW.md)補齊 §3 的原機見證結果及 §7 的四列全精度收據。保留以下歷史審查，公開與原機可驗範圍分列於新附記。

## 1　先處理的阻塞項

**READOUT01.1 的 U350、均 KEEP、逐刪一來源最低差有面板錯置的跡象。** [README 第 22 行][rloo] 把 +1.434 個百分點列在 U350。[同版 summary.json][rs] 的 `pp.both_keep[3]` 在 U350 是 1.4695115158，在 U279 是 1.4338210396。前者四捨五入為 +1.470，後者才是 +1.434。這是兩處已封存記載的對照，沒有用其中一筆替另一筆補值。

請原機對照兩面板各自的來源刪除紀錄，確認是否只需勘誤文字。若要獨立重算新臂的逐刪值，可補每面板、每來源的有效檔數及同檔 KEEP 差值總和。該欄暫停引用，**不以本附記自行選定的數字改稿**。這個欄位沒有參與下列 14 個均值對比。另未發現本次所核對的面板分母、主數值或前次容量界限衝突。

**本輪只登記候選證據。** 兩項均屬已曝光資料的事後補查。U279 包含於 U350。保留 v3.8、主表、先前附記的原始界限及停止判定。本輪沒有執行封存內的程式，也未重跑模型、原生評分或抽樣。

## 2　證據邊界

|項目|可由公開資料獨立核對|仍依賴原機報告|
|---|---|---|
|CAPACITY01|E6 面板、短件分母、框與槽總量、空框、相交對數、實際命中與長件得失。以既有界限約束新報告，重算漏失各項和旁支差。可另查 L4 保長上下界相等的條件。|完整相交圖、逐框主峰座標、逐槽合法集合、逐檔最優解和補點。公開材料不足以獨立解出所有精確上限。|
|READOUT01.1|由兩面板各五個 VUS-PR 均值重建七個差。用 E1 舊臂逐檔官方分數核對歷史均值與歷史逐刪最低差。檢查兩個新臂的原生收據、版本及公開檔案間連結。|新臂逐檔分數、700 份逐筆計分、原圖塊及預測重播，還有重抽分布。原機報告的區間和新臂逐刪值無法由均值還原。|

以下三表由本次程序讀兩包產生。表 1、2 的上限欄來自 [CAPACITY01 彙總][ca]，差額在此重算。表 3 的點估計從均值重算，區間逐列取自 [READOUT01.1 彙總][rs]。表中差額都保留方向。這三張表中只有表 3 提供來源重抽區間。

<!-- CONTROLS-BEGIN -->

**表 1　短件漏失分解。U₁ 與 D−U₁ 僅供旁支比較。**

|面板|N|覆蓋|U_K|鎖主峰|L4 保長|D|五項差額|N−D|U₁|D−U₁|
|---|---|---|---|---|---|---|---|---|---|---|
|U350|13640|1907|712|610|465|449|11733 + 1195 + 102 + 145 + 16|13191|425|24|
|U279|13582|1851|657|567|435|419|11731 + 1194 + 90 + 132 + 16|13163|380|39|

**表 2　按種子族核對合法位移和保長。單位為相異短事件。**

|面板|對照|原位|精修|合法上限|保長上限|保長上限減精修|
|---|---|---|---|---|---|---|
|U350|A→C|380|416|425|425|9|
|U350|B→D|396|449|465|465|16|
|U279|A→C|351|387|396|396|9|
|U279|B→D|367|419|435|435|16|

**表 3　VUS-PR 差值，單位為百分點。最後一欄僅轉錄原機區間。**

|面板|對比|均值重算|原機 95% 區間|
|---|---|---|---|
|U350|original|+3.018153|[+0.885357, +5.629437]|
|U350|both_clip|+3.069733|[+0.964749, +5.671608]|
|U350|both_keep|+2.485804|[+0.507995, +5.055182]|
|U350|M_clip_effect|+0.532348|[-0.024955, +1.439190]|
|U350|T_clip_effect|-0.051580|[-0.146859, +0.013521]|
|U350|interaction|+0.583929|[+0.023242, +1.473112]|
|U350|affine_check|+0.000000|[+0.000000, +0.000000]|
|U279|original|+2.435368|[+0.783162, +4.480434]|
|U279|both_clip|+2.473882|[+0.834425, +4.518766]|
|U279|both_keep|+1.820073|[+0.493137, +3.286296]|
|U279|M_clip_effect|+0.615295|[+0.054138, +1.808363]|
|U279|T_clip_effect|-0.038514|[-0.146733, +0.029592]|
|U279|interaction|+0.653809|[+0.103328, +1.815769]|
|U279|affine_check|+0.000000|[+0.000000, +0.000000]|

<!-- CONTROLS-END -->

## 3　CAPACITY01　哪些限制最早排除了短事件

沿用 [E6][e6] 的 M2、Bi、α = 0.1、原母框、原逐框名額，短件為 1 至 60 點，零容差。A/C 共用 DONLY 種子，B/D 共用 L4 種子。A、B 是原位，C、D 鎖主峰並精修附加峰。以下用 $C_s$ 表示覆蓋，以免和方法 C 混淆。

### 3.1　先查舊界限與分母，再讀新值

[前次附記的表 A 至 H][old] 先於此次補查。逐一核對兩面板框級上限、兩族的移動與保長界限，以及各步差額。下列括號是先前可證的範圍，箭頭右側為此次**原機報告值**。不可將範圍視作信賴區間。

|限制|U350|U279|
|---|---|---|
|每框一點|[415, 440] → 425|[370, 395] → 380|
|原逐框名額任選|[607, 735] → 712|[557, 680] → 657|
|鎖主峰再任選|[471, 647] → 610|[440, 597] → 567|
|DONLY 合法位移 / 再保原長件|[425, 428] / [425, 426] → 425 / 425|[396, 399] / [396, 397] → 396 / 396|
|L4 合法位移 / 再保原長件|[465, 469] / 465 → 465 / 465|[435, 439] / 435 → 435 / 435|

- 從 E6 發行包的 `receipts/registry.csv` 對回 [原機列出的三個摘要][csrc]，涵蓋 `REAL_pred`、`REAL_opened`、`REAL_event`。另核對包內 `receipts/REAL_event.json` 的實檔摘要。登錄摘要相同只表示指向同次封存，沒有讀到私有預測和真值。
- 由 `roster.csv` 限定 REAL 面板，以 `alarm/alarms.csv.gz` 的 `tp11 + fp11` 核框數，`fp` 核純空框。依 U350、U279 順序，檔數為 350、279，母框 1,902、1,690，純空框 960、844。所有長度的相交對為 3,025、2,918，全體一對一為 925、833。槽數 5,551、5,116 與前次表 A 相符。相交對數不提供邊的兩端。
- 由 `alarm/events.csv.gz` 重算覆蓋、主峰及四臂命中，核對兩族各自 RAW 到 LOCK2 的原長件失去數均為零。這只針對這兩個 REAL 面板，不消除先前 CHECK2、SHIFT2 對 A→C 的長件損失。

### 3.2　分解與旁支

表 1 的五項依序為

$$
N-M_D=(N-C_s)+(C_s-U_K)+(U_K-U_{\rm lock})+
(U_{\rm lock}-U_{\rm keep,B})+(U_{\rm keep,B}-M_D).
$$

U350 有 1,907 件短事件被框觸及。依原機報告，沿用逐框名額，即使容許在框內任選位置，也只能同時命中 712 件。兩者差 1,195 件，已大於其後各項。鎖住主峰再少 102 件。固定 B 種子、合法位移及原長件保護後再少 145 件。最後由真值上限到實際 D 差 16 件。U279 同一順序為 1,194、90、132、16 件，框外漏失另見表 1 第一項。原機兩族的合法上限和保長上限均相等，因此這次合併項的件數差來自合法集合的限縮，沒有量到額外保長損失。這不代表所有合法選點都能保長。

**每框一點 $U_1$ 是旁支。** 它可移走主峰，卻不能用第二點。鎖主峰允許附加點，兩種可行集合一般沒有包含關係。D 減同批 $U_1$ 為 24、39 件，與原附記只用公開上界得出的「至少 9、24 件」相容。本次沒有使用 E2 的表 D.2 和 E6 的表 IV 相減，也沒有把旁支混進五項分解。D 能超過一點上限，不能由此估計第四層、增加一格或 LOCK2 各自的因果效果。

**計數差不指定事件名單。** 每步比較兩個可行集合的最佳件數，最優解可能更換命中的事件。限制的加入次序也影響分攤。不能把差額當成可獨立回收的幾批事件。若只改合法範圍內的讀出，在這兩個面板相對 D 的真值淨增空間各為 16 件。上限允許先看真值再選點，盲選規則沒有這項資訊。此處沒有提供保住每件既有短命中的完整選點見證，也沒有驗證減少正常峰、改善 VUS-PR 或提高警報框 F1。

### 3.3　匹配程式能證明什麼

1. **固定主峰。** [原機說明][csrc] 在每檔先限縮目標群。任選問題可把框展開為 $K_i$ 格。鎖峰問題應先計全檔主峰擊中的相異短件，從右側移除該集合，再從每個框扣一格，包含正常、長件、重複命中的主峰。框與事件各自互斥、零容差、框長足夠，才能從交集取點並用未用座標補滿。這些是原機建圖前提。
2. **合法位移。** 以原種子的時間順序劃分責任區，附加槽限於原 `[lo,hi)`，主峰須另外縮成單點。只有各槽回退合法、完全分離、順序不翻轉時，未配槽回退才不會碰撞。建議小窗、近命中或 `windows.feasible` 都不能代替這個圖。若幾何不成立，匹配只反映放寬問題。
3. **保留的是長件身分。** 對種子族 $f$，令 $H_f$ 為 RAW 已命中的長件，$S$ 為短件。先確認 $H_f$ 可飽和，右側只許 $S\cup H_f$。沿增廣路可讓已配事件改槽而不失配，故保長最優短件數為該圖最大匹配數減 $|H_f|$。若另要求保留當前已中短件，可先強制配滿這些事件和 $H_f$ 再增廣。這個推論依賴相同獨立槽條件，實際見證仍須原機重播。
4. **靜態審查。** [matching.py][ck] 的增廣順序、必要事件包含檢查和 SciPy 總基數比對符合上述構想。它會嘗試所有傳入的非必選事件，因此呼叫端若多傳未指定長件，回傳值可能混入額外長件。SciPy 比對總數本身也不檢查保護身分。公開核心沒有建圖呼叫端、補點及原機見證。多項檢查用 `assert`，其中還有配對動作，重播須保持 Python 斷言啟用。公開包沒有提供足以驗證該執行條件的完整紀錄。
5. **一個可額外核對的等式。** 用 E6 的 `local/near.csv.gz` 取 B 在全長度合法匹配中被選中的事件集合 $R$。公開逐事件紀錄逐檔滿足 $R\cap L=H_B$，其中 $L$ 為長件全集。若這是可實現的全體最大匹配，保長解至多可取 $|R|-|H_B|$ 件短件，這一組恰好達界。公開數據能複核此等式及 465、435 件，無法單靠它檢查原始位置或證明每個合法集合已完整列舉。不能把任意全體匹配中留下的短件都當成短件專用最大值。

這份封存回應的是前次附記 §5。後續[完整 CPU 規格](CAPACITY_CPU_PLAN.md)所列雙路建邊、等值最小割、同保舊短件方案與逐來源證明，沒有隨本包公開。故不將本次相容性檢查寫作完整原機驗收。

## 4　READOUT01.1　統一低分處理後，差距是否仍在

### 4.1　控制了什麼

[補查計畫][plan] 與[預測程式][pred] 使用 E1 原有 x30 圖塊圖。每尺度取 $q=(x-\operatorname{median}(x))/(\max(x-\operatorname{median}(x))+10^{-12})$。KEEP 保留負值，CLIP 取 $\max(q,0)$。此處 CLIP 指低分截斷。兩者都先在各尺度做轉換，再用從原曲線計算的同一組三次方聚焦權重融合。TTA 只有一個尺度。

以 $M_c,M_k,T_c,T_k,T_r$ 分別表示 M2 截斷、M2 保留、TTA 截斷、TTA 保留與 TTA 原分的面板均值。只取 `means` 第一欄 VUS-PR，第二欄 AP 不進入檢定。下列差均乘 100 轉為百分點。

|表 3 代號|從均值重算|能回答的問題|
|---|---|---|
|`original`|$M_c-T_r$|能否接回 E1 歷史對照？|
|`both_clip`|$M_c-T_c$|補查首要對比。兩邊都截斷時，配置差是否仍在？|
|`both_keep`|$M_k-T_k$|兩邊都保留低分時，配置差是否仍在？|
|`M_clip_effect`、`T_clip_effect`|$M_c-M_k$、$T_c-T_k$|各配置內只換截斷規則的差。|
|`interaction`|$(M_c-T_c)-(M_k-T_k)$|再以 $(M_c-M_k)-(T_c-T_k)$ 核對。兩配置對截斷的反應是否相同？|
|`affine_check`|$T_k-T_r$|單尺度正仿射轉換經逐檔 min–max 後的精度對照。|

**可支持的結論。** U350 同截斷與同保留分別為 +3.070、+2.486 個百分點，U279 為 +2.474、+1.820。兩個設定下均值差仍正向，歷史差距不能只用低分截斷規則不同來解釋。U350、U279 的交互作用分別為 +0.584、+0.654 個百分點。依原機區間，U350 兩個配置各自的截斷差區間都跨零，但配對差中之差的下界高於零。兩個個別區間不能代替交互作用檢定，也不能直接相減。這是已曝光資料的事後診斷，仍同時改變時間跨度、起點、可用參考及融合，不能推論單獨窗長的因果效應。

### 4.2　核對範圍與缺口

- **E1 錨點。** 本輪另讀 [E1 封存][e1] 的 `roster.csv`、`curves.sha256`、`scores_official.csv`，摘要與 `prep.py`、[score.py][score] 的釘選一致。依檔案鍵核對 350 筆，去歷史重疊得 279 筆，分別有 23、21 個來源。按原視窗與貼尾規則由檔長核出 U350 每配置預算 754,509 張。從原生 `AF`、`TTA` 逐檔分數重算歷史兩均值、差及歷史逐刪最低差。與 [表 II 的 E1 摘錄](tables/scale_controls.csv) 比對兩平均、歷史差和原區間的顯示精度。歷史逐刪最低差可重算，**缺少新臂逐檔分數，無法據此解決 §1 的 KEEP 爭議**。
- **原生收據。** [native.py][native] 將 `M_keep`、`T_clip` 各 350 檔送入 [TSB-AD 指定版本][tsb] 的 `generate_curve(y,z,w,'opt',250)[-1]`。本輪核對上游程式 SHA-256、[native_ok.json][nr] 與 [audit.json][ar] 的 700 筆計數、最大誤差約 $3.33\times10^{-16}$ 及 $10^{-9}$ 門檻，並比對腳本摘要、共同預測封存識別、可見時間次序和凍結清單中已公開檔案。這是原生 VUS-PR 的收據檢查，未重跑 700 筆、其他 `get_metrics` 項目或 AP。上游未附 `run.sh`、完整預測清單及逐筆收據，無法獨立核實所有執行時序。
- **統計範圍。** [計分程式][score] 以來源為整群，有放回重抽 10,000 次，seed 0。抽中來源的檔案差值總和除以抽中檔數，仍為檔等權。[原機核對程式][ra] 另按群加總交叉檢查。此處只核收據及表 3 的 14 個點估計，容差 $10^{-10}$ 個百分點。區間僅核欄位、次序及歷史對比與 E1 已刊精度的一致性，未從均值驗證重抽。兩面板不能視為獨立重現。
- **精度限制。** TTA 的 KEEP 在兩面板與原分平均相等，`max_affine=0` 是原機逐檔報告。均值相等本身不保證逐檔相等。`score.py` 對歷史 M2、TTA、權重與儲存精度下的尺度曲線做逐一比較。此次只核原始摘要與程式條件，沒有從圖塊重建曲線。

## 5　若日後准入，最少改哪些文字

以下是待審文字。先解決 §1，另經准入後才編輯主稿，保留舊表、原定主比較與停止判定。

|位置|建議最小修訂|
|---|---|
|§IV-B 單尺度對照之後|補一句「事後對照沿用既有取樣、圖塊與融合權重，分別在兩配置共同保留或截斷中位數以下的分數。」|
|§VI-A 表 II 後|補一句「兩邊均截斷時，M2 相對 TTA 的 VUS-PR 在 U350、U279 分別高 3.070、2.474 個百分點，均保留時分別高 2.486、1.820 個百分點。」旁註已曝光、面板重疊及事後設計。|
|§VII-A 第一段|把仍待切換截斷的句子改為「兩種共同讀出下均保留正向配置差。時間跨度、取樣位置、可用參考與融合仍同時改變，無法隔離單一窗長的效果。」|
|§VII-A 第二段（容量另行准入時）|保留原跨批限制，另註「E6 的同框補查在固定逐框名額下，區分主峰鎖定、合法位移與原長件保留的真值上限。上限與實際命中之差不代表盲選可取得的增益。」|

## 6　重現本輪核對

使用 Python 3.10 以上標準庫，從論文目錄執行。第一行只需 [b170cbcf 發行頁][release] 的兩份 ZIP 和兩份同名 `.sha256`。第二行是本輪另做的 E1、E6 及上游程式核對。`E1_DIR` 為 §4.2 三份原始檔的所在目錄。核對器以唯讀方式處理檔案，沒有執行封存中的程式，也不列印逐檔鍵。

```bash
python3 -I check_controls.py "$RELEASE_DIR" --check
python3 -I check_controls.py "$RELEASE_DIR" --check --e1 "$E1_DIR" \
  --e6 "$E6_ZIP" --basic-metrics "$TSB_AD_DIR/evaluation/basic_metrics.py"
```

程式核對外部摘要、ZIP 成員清單及內部 manifest，讀取前次附記的界限並逐表比對。省略 `--check` 時印出三張彙總表。輸出 `HOLD` 表示 §1 的已知文字衝突仍在，算術檢查成功不代表准入。其他核對不符則以 `BLOCK` 停止。本輪另以論文分支既有的 `check_capacity.py` 對 E6 重驗前次表 A 至 H，並核對兩包除 manifest 外的 18 份檔案。其內容均與固定提交的 Git 檔案物件相符。沒有將 ZIP 或逐列資料加入 Git。

[task]: https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8094874913
[commit]: https://github.com/kuo1234/time-series-research-discovery/commit/b170cbcf8887682b0274fdba8a09c78f3fb43781
[release]: https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-controls-b170cbcf
[e1]: https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-autofocus-eva350-c309fbe4
[e6]: https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-parallel2-12a9a3d6
[old]: https://github.com/kuo1234/time-series-research-discovery/blob/87abc589bafca3e4f10c35b14602e65328715a92/research/core_synthesis_2026_12_02/paper/stage12_vit/CAPACITY_AUDIT.md
[tsb]: https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/TSB_AD/evaluation/basic_metrics.py#L6-L20
[rloo]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/README.md#L22
[rs]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/summary.json
[ca]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/capacity01/aggregate.json
[csrc]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/capacity01/README.md#L12-L17
[ck]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/capacity01/matching.py
[plan]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/PLAN.md
[pred]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/predict.py
[score]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/score.py
[native]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/native.py
[nr]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/native_ok.json
[ar]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/audit.json
[ra]: https://github.com/kuo1234/time-series-research-discovery/blob/b170cbcf8887682b0274fdba8a09c78f3fb43781/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/audit.py

## 7　追加勘誤｜READOUT01.1 的逐刪最低差已釐清

[原審查留言](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8095190090) → [原機回覆](https://github.com/kuo1234/time-series-research-discovery/pull/131#issuecomment-8095273712) → [4bbdf209 勘誤表][correction]與[新版驗證器][correctcheck]。§1、§4.2、§6 保留當時可見的證據與限制。**U350 均 KEEP 應為 +1.470 個百分點。原文的 +1.434 屬於 U279。** 此處結清文字錯置，未改變主稿准入狀態。

**公開欄位核對。** 直接對照 [b170cbcf 固定摘要][rs] 與修訂表，按面板與讀出名稱取 `pp` 陣列的第 4 項（零起算索引 3）。這一項已用百分點表示。前 3 項為點估計和區間兩端，不能用來還原逐刪最低差。兩版 `summary.json` 指向同一 Git 物件 `4dd9239be7516e00bbbe6a590479bffe529b0223`。

|固定欄位|原摘要值（百分點）|勘誤表（三位小數）|對照|
|---|---:|---:|---|
|`U350.pp.both_keep[3]`|1.4695115157846088|+1.470|一致|
|`U350.pp.both_clip[3]`|2.1034668620438133|+2.103|一致|
|`U279.pp.both_keep[3]`|1.4338210395612867|+1.434|一致|
|`U279.pp.both_clip[3]`|1.8194611929902578|+1.819|一致|

**原機證據。** 據回覆，逐次剔除整個來源後，在保留檔分別算兩配置的 VUS-PR 均值再求差。兩面板、兩種讀出共 88 次，四個最低差與固定摘要的絕對差均小於 $10^{-11}$ 個百分點。原機另報交換勘誤表面板數值時驗證器會拒收。來源含單例群，逐刪明細不公開。本次只核對四個公開欄位與表值，沒有重算私有逐檔分數、逐刪或重抽，也未在雲端執行驗證器。

**引用方式。** 原 ZIP、摘要、14 個均值對比及原判定不變。§6 的 `check_controls.py` 仍釘選原包，讀到舊說明時預期會標記 `HOLD`。引用時須並列舊包與勘誤，無須替換原包。後續若要補收據，依[原機補查計畫](CONTROLS_CPU_PLAN.md)辦理。CAPACITY01 同保事件的選點證書另案驗收。

[correction]: https://github.com/kuo1234/time-series-research-discovery/blob/4bbdf20922210dba7db5bc8219139b00df07ba6b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/README.md#L28-L35
[correctcheck]: https://github.com/kuo1234/time-series-research-discovery/blob/4bbdf20922210dba7db5bc8219139b00df07ba6b/research/core_synthesis_2026_12_02/stage12/autofocus_v1/readout01/verify.py
