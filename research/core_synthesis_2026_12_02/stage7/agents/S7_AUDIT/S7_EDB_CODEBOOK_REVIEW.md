# EDB 修正後 codebook（V2）的格式層級審查（S7_EDB_CODEBOOK_REVIEW）

審查日期：2026-12-10。對象：`stage7/agents/S7_EDB/edb_s7_codebook_v1.json`（SHA-256 `e808abb2cc7f55afe831c5798c8172989c17a057909c4c342b59c40ba74b5d20`，我本機重算相符）、`edb_annotation_core.py`、`edb_s7_label_converter.py`、`test_edb_annotation_core.py`。

**資料來源限制（遵守情況）**
- 我只讀了：上述四個檔案（含 codebook 內的 34 個掃描樣式）；WFDB Programmer's Guide §4「Annotation Codes」（`wpg_36.htm`）；WFDB Applications Guide 的 `epicmp(1)`；PhysioNet 上 Long Term ST Database 的資料集頁（非 EDB）；`stage5/agents/S5_DATA/` 的既有程式（只讀程式碼，用來核對 `normalize_aux_style` 與舊 E1-G 稽核器，沒有開啟任何輸出）。
- **沒有**讀 EDB 的說明頁、統計、訊號或標註；沒有 ssh；沒有修改其他檔案；沒有 commit／push。
- 因此下面所有規則都只依賴：WFDB 通用文件、掃描樣式（格式層級）、以及程式碼本身的行為。

## 摘要

| 等級 | 項數 |
|---|---|
| 【嚴重】 | 1 |
| 【中】 | 6 |
| 【輕】 | 6 |

**結論：REVISE_BEFORE_COMMIT。** 架構（單一解析核心、轉換器與稽核共用、ST 依 epicmp 文法、NOTE／節律不當目標、fail-closed 門檻）是對的；擋住 commit 的是 T 波變化被當成單點標記（S-1）：它沒有被引用的文件支持、與 E1-G 的預登記語義矛盾，也會讓 VUS-PR 的標籤失真。其餘【中】項多是補規則或補測試，修起來不大。因為 codebook 只能修一次、每個 SHA 只能稽核一次，建議一次修完下列項目再 commit。

---

## 1. T 波變化（symbol `T`）：單點還是區間？

### S-1【嚴重】把 `T` 當單點標記沒有文件依據，且與預登記語義矛盾

**codebook 的論證與它的問題**
- codebook 的 `rules.t_change` 寫「WFDB_TCH_SYMBOL_IS_A_POINT_MARKER; AUX_IS_DESCRIPTIVE_AND_DOES_NOT_DEFINE_INTERVAL_BOUNDARIES」，`semantics.tch_point` 寫「LABEL_THE_ANNOTATION_SAMPLE_ONLY」。
- 但 WFDB 的**每一個**註釋在檔案中都只是一個取樣點；STCH（`s`）也是點標記，卻靠 aux 文法形成區間。WPG §4 的註腳對 `s`、`T`、`=`、`"` 用的是同一句話：「aux 欄位含描述 rhythm、ST segment、T-wave change、measurement 或註解性質的 ASCII 字串」。
- 區間語法來自 `epicmp(1)`，而 epicmp 只定義 **ST** 的 `(STns`／`STns)`／`ASTnsm`（它同時也是 ANSI/AAMI EC38 的標準）。它沒有說 TCH 沒有區間文法，只是沒有定義。所以「ST 有文法、T 沒有」這個不對稱，來自文件**沒有覆蓋** T，不是文件**排除**了 T。引用的來源（WPG §4、epicmp、LTSTDB）都不能支持「T 是單點」，也不能支持「T 是區間」。
- 結論：文件層級的證據是中性的，決定只能靠格式層級的證據（掃描樣式）。

**掃描樣式（格式層級）的證據偏向區間**
- `T` 的 15 個樣式分成三種角色，剛好與 ST 的三種角色平行：
  - 起點形：`<PUNCT> T +`、`<PUNCT> T + +`、`<PUNCT> T -`、`<PUNCT> T - -`（開括號形）；
  - 終點形：`T + <PUNCT>`、`T + + <PUNCT>`、`T - <PUNCT>`、`T - - <PUNCT>`（閉括號形）；
  - 極值／量測形：`<WORD> <NUM>`（與 ST 的 `AST0+250` → `<WORD> <NUM>` 同型）。
- 一個純單點標記不會同時有「`(` 開頭」與「`)` 結尾」兩種各自成對的形式；開／閉括號是 WFDB 對 waveform onset／offset（`WFON '('`、`WFOFF ')'`，WPG §4 表）與 rhythm aux 的既有慣例。這是格式層級的明確訊號。
- 注意：正規化會**吸收數字**（`(ST0+` → `<PUNCT> ST +`；`NUMBER_RE` 的 lookbehind 不處理緊跟字母的數字，`WORD_OR_PUNCT_RE` 又不輸出數字），所以掃描**看不出** T 的 aux 有沒有導程號（見 M-1）。

**對標籤的後果（若維持單點）**
1. **語義改變**：`PREREG_S5_P5.md` E1-G 與 `PREREG_S7_EDB.md` 的契約是「ST 與 T episode 區間、取 OR」。把 T 改成單點是**目標定義的改變**，不是正規表示式修正；A0 只允許修正「格式層級」的規則，這項改變沒有任何被引用的非 EDB 文件支持，也沒有在 A0 揭露。
2. **VUS-PR 的標籤失真**：一次 T episode（可能長達數千到數萬點）只剩起點、終點、極值各一個正類取樣點；中間全部算正常。偵測器對整段 T 異常給高分，會被計為偽陽性；VUS-PR 的區間緩衝（約 `sw` 點）只讓每個點延伸成約 2·`sw`+1，遠小於 episode。
3. **事件計數與正例比例失真**：每個 T episode 變成 2–3 個孤立事件；與 ST 的長區間混在同一個標籤中（一個 ST episode 與一個 T 單點在 VUS-PR 中權重相同）；正例點比例極小，使 VUS-PR 接近隨機基線，逐段分數噪音大，組合 − B0 的差值主要反映「分數峰值是否落在標記點附近」而非形態異常。
4. **與 E1-E 第 8 點的描述性輸出衝突**：「被分段邊界切開的事件數」「異常點比例」都以區間語義定義。

**建議規則（不依賴任何 EDB 文件）**
- 把 `T` 當作**區間**，用與 ST 同型的計數器配對；成不成對由**結構**決定，並且 fail-closed：
  - T-START：`^\(T(?P<n>[01])(?P<s>\+\+?|--?)$`（兩個符號必須相同；雙符號視為強度修飾，不影響區間）；
  - T-END：`^T(?P<n>[01])(?P<s>\+\+?|--?)\)$`；
  - 計數器鍵：`(T, n, 第一個符號)`（T 沒有通用標準，所以比 ST 更嚴格地要求符號相同）；
  - 配對語義與 ST 完全相同：半開區間 `[起點, 終點)`、巢狀用計數器、計數 < 0 或記錄結尾 > 0 即排除、`end ≤ start` 即歧義。
- **一個記錄的 T 標記若無法被配成平衡區間，整筆排除**（`UNPAIRED_T_*`／`AMBIGUOUS_AUX`），**不**退回單點。這個規則本身就是對「T 是不是區間」的資料無關檢定：如果 T 真是單點標記，它們不會形成平衡的 `(T…`／`T…)` 對，記錄會被大量排除，20% 門檻會讓 EDB 判 `LABEL_CONTRACT_BLOCKED`；這比默默使用一個目標不明的標籤好。
- 目標標籤 = ST 區間（n = 0）與 T 區間（n = 0）的聯集（與 E1-G 一致）。
- 風險要明寫在修正案中：本版把 T 納入區間後，T 的不可解析形態（見 §4）會造成記錄排除；因為 codebook 只能修一次，若超過 20% 就只能終止預登記。這是可以接受的 fail-closed 結果，但要讓主模型事先知道。
- 若主模型不想承擔 T 的風險，**唯一**不改語義的替代是「整個 T 類標記不入標籤、也不影響記錄有效性」（ST-only），但這會把主張從「ST／T 形態異常」縮成「ST 異常」，需要具名修正案並更新 §4 的主張範圍；我不建議事後這樣做，除非 T 結構檢定失敗。**不要**使用單點。

---

## 2. T 不讀取 aux 的導程號（Q2）

### M-1【中】`T` 一律路由到第 0 訊號，可能把導程 1 的 T 標到第 0 訊號

- 事實：`parse_record` 對 `T` 直接 `tch_points.append((0, sample))`（`edb_annotation_core.py` 的 `symbol == "T"` 分支），完全不看 aux。`point_labels_by_signal` 再把它寫入 `labels[0]`。
- 風險：如果 T 的 aux 與 ST 一樣帶 n（掃描無法排除，見 §1；`<WORD> <NUM>` 這個與 `ASTnsm` 同型的樣式暗示它有），n = 1 的 T 事件就會被標到第 0 訊號上，造成**錯標的正類**。ST 已依 epicmp 讀 n 並把 n = 1 路由到另一個遮罩，T 卻沒有。這個不對稱沒有理由。
- `chan` 不能代替 n：WPG §3.4 明說 `chan` 的語義未指定；codebook 自己也這樣引用。
- 建議：T 與 ST 一律讀 raw aux 的 n。n ∈ {0, 1} → 對應遮罩；n 省略 → `AMBIGUOUS_AUX`（與 ST 一致，保守）；n ≥ 2 → `AMBIGUOUS_AUX`。只用第 0 訊號遮罩評分。

---

## 3. NOTE（symbol `"`）一律當註解（Q3）

### M-2【中】可能把「以 NOTE 形式出現的 episode」默默當成正常

- 事實：WPG §4 說 NOTE 是「Comment annotation」，所以「依 symbol 一律當註解」在 WFDB 語義上沒有錯。但掃描中 NOTE 有 10 個樣式與 ST／T 的起訖形同型（`<PUNCT> ST +`、`ST + <PUNCT>`、`<PUNCT> T +`、`T + <PUNCT>` 等），而 WPG §4 的註腳說 STCH 與 TCH 是 WFDB 4.0 才引入的碼；在此之前 ST／T 變化只能用 NOTE 或 RHYTHM 等現有碼寫。這是 WFDB 通用的版本史，不是 EDB 資料庫說明；由此推論「某些註釋可能以 NOTE 保存 ST／T 標記」是合理的，雖然我不能由格式層級確認有沒有，也不能確認它們是不是 `s`／`T` 的影子（副本）。
- 在不看資料的前提下，兩種做法各有風險：把 NOTE 解釋成 episode（違反 WPG 語義，並可能把真正的註解讀成事件）；一律忽略（可能把真實 episode 標成正常，而且完全無聲）。
- **建議規則（無聲誤標最小化、fail-closed）**
  - 將 NOTE 的 12 個樣式分成兩類：
    - `NOTE_COMMENT`：`<WORD>`、`<WORD> <NUM>`（兩個）→ 忽略。
    - `NOTE_SHADOW_BOUNDARY`：其餘 10 個（形似起訖：`<PUNCT> ST +`、`<PUNCT> ST -`、`<PUNCT> T +`、`<PUNCT> T -`、`<PUNCT> T - -`、`ST + <PUNCT>`、`ST - <PUNCT>`、`T + <PUNCT>`、`T - - <PUNCT>`、`T - <PUNCT>`）。
  - 對每個 `NOTE_SHADOW_BOUNDARY` 註釋：若在**同一取樣點**存在一個 `s` 或 `T` 註釋，其 NUL 截斷後的 raw aux **完全相同**，視為影子（重複），忽略；否則整筆記錄排除，歸入 `AMBIGUOUS_NOTE_EPISODE`（算入歧義排除）。
  - 不把 NOTE 解釋成 episode；只是「不能確定它是不是遺漏的 episode」時排除。
- **彙總診斷（要放進規則裡才有用）**：稽核回報另外兩個**計數**：(a) 含有至少一個 NOTE 起訖形註釋、且全部為影子的記錄數；(b) 含有至少一個非影子 NOTE 起訖形註釋（即被排除者）的記錄數。你問的「NOTE 的 ST／T 樣式與同一取樣點 `s`／`T` 重合的比例」就是這兩個計數的比值。**但要注意**：codebook 只稽核一次，診斷只有在規則已經把「非影子」變成排除時才有意義；單純回報診斷而規則仍把 NOTE 當註解，就是看了之後也不能改，沒有保護作用。所以規則必須先寫進 codebook，診斷是附帶的。

### M-3【中】NOTE／節律的「新樣式」沒有被檢查，且 `NEW_STYLE` 的門檻語義與預登記不一致

- 事實：`parse_record` 在檢查 `signature` 之前就對 `symbol == '"'` 與 `'+'` 執行 `continue`（計數後略過），所以 NOTE／節律上出現**掃描外的新樣式**不會被偵測；codebook 的 `block_if_new_normalized_style: true` 與 `ambiguous_policy.unlisted_normalized_signature` 只在 `s`／`T`（channel 0）上被執行。舊稽核器（`edb_e1g_contract.has_new_normalized_style`）檢查 `TARGET_SYMBOLS = {'"', "s", "T"}` 全部，包含 NOTE；新核心是退步。
- 另外：E1-G 的預登記門檻是「**出現詞彙掃描以外的新樣式 → 整個 EDB 判 `LABEL_CONTRACT_BLOCKED`**」，新核心把它當成**記錄級**排除（`EDBRecordError("NEW_STYLE")`），若稽核腳本把它併入「歧義排除 ≤ 20%」，就弱化了門檻。
- 建議：(a) 對 symbol ∈ {`"`, `s`, `T`}（chan 0）一律做簽章比對；節律 `+` 也比對（掃描有 2 個）；`chan ≠ 0` 的 NOTE 不影響標籤，但仍做簽章比對並歸入新樣式；(b) 在 codebook 內寫明 `EDBRecordError.category` → 門檻的對應：`NEW_STYLE`（含 `AMBIGUOUS_CHANNEL`）→ **整體 BLOCKED**；`AMBIGUOUS_*`、`EXTREMUM_OUTSIDE_EPISODE` → 歧義排除計數；`UNPAIRED_*` → 未配對排除計數；(c) 加入一個以類別 → 門檻的函式與測試，稽核腳本呼叫它，不要自己判斷。

---

## 4. 每個掃描樣式的明確處理（Q4）

目前 codebook 以 4 個類別（`NOTE_COMMENT`、`RHYTHM_NON_TARGET`、`TCH_POINT`、`STCH_PARSE_WFDB_AUX`）把 34 個樣式分到 symbol，但**沒有逐樣式的處理**：15 個 `T` 樣式全部是 `TCH_POINT`，不管 aux 長什麼樣；`s` 樣式也只是交給同一個正規表示式。建議改為在 `allowed_signatures` 的 `class` 欄位逐樣式指定下列類別，並讓 `load_codebook_object` 驗證每個樣式的類別。

### 4.1 建議的逐樣式規則

**NOTE（`"`，12 個）**
| 樣式 | 類別 | 規則 |
|---|---|---|
| `<WORD>`、`<WORD> <NUM>` | `NOTE_COMMENT` | 忽略 |
| `<PUNCT> ST +`、`<PUNCT> ST -`、`ST + <PUNCT>`、`ST - <PUNCT>` | `NOTE_SHADOW_BOUNDARY` | 影子規則（§3 M-2） |
| `<PUNCT> T +`、`<PUNCT> T -`、`<PUNCT> T - -`、`T + <PUNCT>`、`T - <PUNCT>`、`T - - <PUNCT>` | `NOTE_SHADOW_BOUNDARY` | 同上 |

**節律（`+`，2 個）**：`<PUNCT> <WORD>`、`<PUNCT> T` → `RHYTHM_NON_TARGET`，一律忽略；加測試保證 `(T` 這種節律不會開啟 T episode。

**ST 變化（`s`，5 個）**
| 樣式 | 類別 | raw 規則 | 不符時 |
|---|---|---|---|
| `<PUNCT> ST +`、`<PUNCT> ST -` | `ST_START` | `^\(ST(?P<n>[01])(?P<s>[+-])$` | `AMBIGUOUS_AUX` |
| `ST + <PUNCT>`、`ST - <PUNCT>` | `ST_END` | `^ST(?P<n>[01])(?P<s>[+-])\)$` | `AMBIGUOUS_AUX` |
| `<WORD> <NUM>` | `ST_EXTREMUM` | `^AST(?P<n>[01])(?P<s>[+-])(?P<m>[0-9]+)$` | `AMBIGUOUS_AUX` |

**T 變化（`T`，15 個）**
| 樣式 | 類別 | raw 規則 | 理由 |
|---|---|---|---|
| `<PUNCT> T +`、`<PUNCT> T -` | `T_START` | `^\(T(?P<n>[01])(?P<s>[+-])$` | 與 ST 起點同型 |
| `<PUNCT> T + +`、`<PUNCT> T - -` | `T_START` | `^\(T(?P<n>[01])(?P<s>\+\+|--)$` | **雙符號**：見下 |
| `T + <PUNCT>`、`T - <PUNCT>` | `T_END` | `^T(?P<n>[01])(?P<s>[+-])\)$` | 與 ST 終點同型 |
| `T + + <PUNCT>`、`T - - <PUNCT>` | `T_END` | `^T(?P<n>[01])(?P<s>\+\+|--)\)$` | 雙符號 |
| `<WORD> <NUM>` | `T_INFO` | 不改變狀態；raw 符合 `^[A-Za-z]{1,4}[01]?[+-]?[0-9]+$` 才當資訊，否則 `AMBIGUOUS_AUX` | 無括號，無法形成邊界；形似量測／極值，不影響標籤 |
| `<PUNCT> T + <PUNCT>`、`<PUNCT> T - <PUNCT>` | `T_UNPARSEABLE_BOUNDARY` | 一律 `AMBIGUOUS_AUX`（整筆排除） | 含開閉括號的單一註釋（可能是「自成一對」或殘留字元），沒有任何非 EDB 文件說明它的意思 |
| `<PUNCT> T - <WORD>` | `T_UNPARSEABLE_BOUNDARY` | 同上 | 起點形後接字詞，無法確定字詞是否改變語義 |
| `T + <PUNCT> <PUNCT>`、`T - <PUNCT> <PUNCT>` | `T_UNPARSEABLE_BOUNDARY` | 同上 | 終點形後接多餘標點 |
| `T - <PUNCT> <WORD>` | `T_UNPARSEABLE_BOUNDARY` | 同上 | 終點形後接字詞 |

**你特別問的五個樣式**
- `T + + <PUNCT>`、`T - - <PUNCT>`：解析為 T_END，雙符號合法（兩個符號必須相同）。
- `T + <PUNCT> <PUNCT>`：不可解析，整筆排除。
- `<PUNCT> T - <WORD>`、`T - <PUNCT> <WORD>`：不可解析，整筆排除。
- `T`、`s` 下的 `<WORD> <NUM>`：`s` 是極值（ST_EXTREMUM，嚴格文法，且須落在已配對的區間內）；`T` 是 T_INFO，忽略。

### 4.2 雙重正負號（`T + +`、`T - -`）怎麼處理

- 通用文件（WPG、epicmp）只定義單一符號；沒有任何非 EDB 文件說明雙符號。最保守的解釋是「強度修飾」：方向 = 第一個符號，第二個符號必須相同；混合符號（`+-`、`-+`）不在掃描樣式中，若出現就是 `NEW_STYLE`。
- 雙符號**不改變區間邊界**；同一 episode 的起點與終點可以一個有雙符號、一個沒有，所以配對鍵用第一個符號，不用符號個數。
- 不要把雙符號解讀為「兩個事件」或「強度分級的標籤」。

### M-4【中】不可解析的 T 形態會讓記錄被排除，風險要事前揭露
- 6 個 `T_UNPARSEABLE_BOUNDARY` 樣式都出現在資料裡（掃描有它們）。它們出現的記錄會被整筆排除。若這些記錄夠多，20% 門檻會判 `LABEL_CONTRACT_BLOCKED`。
- 這不是規則的缺陷，是 fail-closed 的代價；因為 codebook 只能修一次，我不建議事先放寬（把它們當成 INFO 或單點會默默改變標籤）。請在修正案中明寫此風險與判讀（排除率主要由 T 不可解析形態造成時，是格式證據，不是演算法問題）。

---

## 5. ST 的導程號語義與不比較 `chan`（Q5）

- **n 的語義合理**：`epicmp(1)` 明確寫「n is '0' or '1', and denotes the affected signal」，並寫「When using the -S0 or -S1 options, n must be 0 or 1 respectively; other STCH annotations are ignored」。與 E1-B「儲存順序第 0 個訊號」相符：n = 0 ↔ 第 0 訊號。
- **不比較 `chan` 合理**：WPG §3.4 明說 chan 的語義未指定、不必等於訊號索引；以 aux 的 n 為準、不做 `chan` 相等檢查是正確的，也是最保守的選擇（掃描中 `chan` 全為 0，若強行相等會把所有 n = 1 的 episode 標成「不一致」）。
- 兩項建議：
  - **M-5【中】n = 1 的標記不應造成記錄排除。** epicmp 的 `-S0` 語義是「其他 STCH 註釋被忽略」。目前核心對 n = 1 的 ST（以及 T）一樣做配對檢查、`UNPAIRED_*`、`EXTREMUM_OUTSIDE_EPISODE` 都會整筆排除記錄，儘管評分只用第 0 訊號。建議：n = 1 的標記只用於描述性計數，**不**因 n = 1 的配對問題排除記錄；n 缺失或 n ≥ 2 仍排除（無法判斷是否影響第 0 訊號）。這同時能降低排除率、更貼近 epicmp 的 `-S0` 定義。
  - **L-3【輕】計數器鍵。** epicmp 的 `-S` 計數器只依 n（符號「not significant」）。codebook 用 `(ST, signal, direction)`；起訖符號不同的記錄（例如 `(ST0+` 與 `ST0-)`）會被判成未配對而排除，而 epicmp 會配成一個 episode。建議 ST 以 n 為鍵（符號只作診斷）；T 沒有標準，維持 `(n, 符號)`。

---

## 6. 曝光揭露：保管人先前讀過 EDB 的說明頁（Q6）

### M-6【中】必須在修正案中如實揭露為「文件曝光」，不能只寫「不是依據」

- A0 的條件是「只依據格式層級診斷、WFDB 通用標準與非 EDB 文件」。保管人若已讀過 `annotations.shtml`、`edb.txt` 與資料集頁，這是 A0 條件的**違反或灰色地帶**，無論它是否影響了規則。「聲稱這些內容不是本版的依據」無法驗證（包括我無法驗證，也不該驗證），而且 T 是單點、`s` 才是區間這個不對稱，與 EDB 自己的說明恰好最容易重合。
- 這是**文件曝光**（格式語義），不是**資料或績效曝光**：沒有 EDB 分數、沒有逐點標籤、沒有任何組合的 EDB 結果被看到，所以不會讓結果變成事後調整；它也不改變 `TRANSFER_` 前綴（`TRANSFER_` 已因血緣 UNKNOWN 而適用）。它影響的是「codebook 獨立於 EDB 說明」這個宣稱。
- 建議的揭露方式：
  1. 在修正案與 `EDB_EXPOSURE_LOG_V1.md` 新增一行：誰、何時、讀了哪三個文件（URL 或檔名）、讀的時序相對於哪一版規則（先於或後於草擬）、內容類型（註釋碼／語義，非資料）；
  2. 修正案要求保管人對**每條規則**標示它的非 EDB 依據（WPG、epicmp、LTSTDB、掃描樣式）；沒有非 EDB 依據的規則（例如目前的「T 是單點」）標為 `DOC_EXPOSURE_POSSIBLY_INFORMED`；
  3. 本審查推薦的規則**全部只用**通用文件與掃描樣式，不需要 EDB 說明就能說明理由；採用它們後，這個灰色地帶就不影響規則內容；
  4. 在 A0 的紀錄中以具名偏差（例如 `A0-D1`）記載這項違反，並由主模型（必要時 Owner）決定是否接受；若主模型想日後允許用 EDB 說明解決語義問題，應以明確修正案放寬 A0，而不是事後默認；
  5. 不要因為「保管人已讀過」就轉而請保管人把 EDB 說明對 T 的描述帶進決策：那會把 EDB 文件變成這個 SHA 的依據，與 A0 矛盾。
- 對 `TRANSFER_` 等級：無變化；在報告中加註「標籤契約的草擬者曾閱讀 EDB 說明文件」。

---

## 7. 解析核心與轉換器是否共用，以及測試涵蓋

### 共用
- 結構上共用：`edb_s7_label_converter.convert_record` 直接呼叫 `edb_annotation_core.parse_record` 與 `point_labels_by_signal`；`audit_record` 就是 `parse_record` 的別名；兩者都從同一個 `load_codebook()`（預設路徑相同）取得 codebook。**符合。**
- **L-5【輕】** 稽核腳本不在這次交付內。現有的保管區稽核 `run_edb_e1g_custody.py` 仍匯入舊的 `edb_e1g_contract.audit_record`。請確認新的稽核入口只呼叫 `edb_annotation_core.audit_record`，並在稽核收據中記錄 codebook、核心與轉換器三個檔案的 SHA-256；另外加一個測試保證舊模組不被匯入。

### M-7【中】測試沒有涵蓋每個類別與掃描樣式的**行為**
- 已涵蓋：34 個簽章的唯一性與 symbol 類別（`test_all_34_scanned_signatures_are_unique_and_symbol_classed`，以及每個樣式能合成一個正規化後相符的 raw 字串）；NOTE／節律不當目標（只測一個）；`T` 單點；T 新樣式；ST 文法；缺 n；n = 1 的配對；n 與 `chan` 不比較；巢狀與半開區間；未配對與歧義優先；稽核與轉換共用結果。
- 未涵蓋：
  - **每個 `s` 與 `T` 樣式實際通過 `parse_record`**（合成 raw 對每個樣式的結果；`raw_aux_for_style` 只用在正規化往返，沒有餵進解析器）；
  - 所有 T 樣式（含雙符號、不可解析形態、`T_INFO`）的行為；
  - NOTE 的影子規則與非影子排除、NOTE／節律的新樣式；
  - `AMBIGUOUS_CHANNEL`（s／T 在 chan ≠ 0）、`AMBIGUOUS_STRUCTURE`（sample 越界或型別錯誤）；
  - 極值：落在區間內、落在區間外、與起點或終點同一取樣點；
  - `end == start` 的非正區間；
  - `segment_mask`（跨 40,000 點邊界的切割、最後一段長度）；
  - 解析器對 n = 1 標記不污染第 0 訊號遮罩、T 的 n 路由（建議修正後）；
  - 門檻類別對應（M-3）。
- 建議：用表驅動測試對 34 個掃描樣式各產生一個合法與一個不合法的 raw 字串，斷言解析結果；加一個「沒有任何 `allowed_signatures` 條目會落到未指定行為」的完整性測試。

---

## 8. 其他【輕】項

- **L-1　NUL 處理不一致，且對應的測試是空測。** 解析用 `_raw_aux` 做 `split("\x00", 1)[0]`（截斷），但簽章用 `normalize_aux_style`，它只是 `replace("\x00", "")`（與舊掃描器一致，我已核對 `wfdb_st_episode_labels.normalize_aux_style`）。含 NUL 填充的 aux（如 `"(ST0+\x00\xff"`）會得到簽章 `<PUNCT> ST + <PUNCT>`（不在掃描清單 → `NEW_STYLE`），而 raw 解析卻認為是 `(ST0+`。`test_nul_padding_does_not_enter_raw_marker_parse` 只是在測試裡自己 `split` 後呼叫 `_stch_marker`，沒有經過 `parse_record`。請決定一個統一處理並用 `parse_record` 測試。
- **L-2　極值處理的優先序與邊界。** 計數器 ≤ 0 時的極值直接 `raise EDBRecordError("EXTREMUM_OUTSIDE_EPISODE")`，繞過了「歧義優先」的規則；而事後檢查使用嚴格不等式 `start < sample < end`，極值落在起點或終點取樣點會被排除。請統一為先收集類別、最後按優先序拋出，並寫明端點是否允許。
- **L-4　codebook JSON 與程式常數的單一來源。** 正規表示式在 Python 內寫死，`load_codebook_object` 只檢查 JSON 與常數相等；`status: "FROZEN"` 在稽核之前就寫入，但 E1-G 時的意義是「稽核通過才凍結」。請在檔內註明新的語義（SHA 預先 commit，之後只稽核一次；通過與否由收據決定），並讓所有規則（含 §4 的新類別）以 JSON 為單一來源。
- **L-6　raw aux 的空白容忍。** 目前 raw 解析不 `strip`；掃描正規化會 `strip`。末尾空白會讓簽章合法但 raw 文法失敗而被排除。請明寫允許（建議）或不允許，並測試。
- **（附）簽章與解析的通道**：`s`／`T` 在 chan ≠ 0 直接歸 `AMBIGUOUS_CHANNEL`，與掃描的範圍一致，沒有問題；請在 M-3 的對應表中把它歸為新樣式／整體 BLOCKED。
- **（附）無目標標記的記錄**：`target_marker_count == 0` 的記錄全部是正常段，會被「無正例的段排除」；請在彙總輸出中計數（E1-E 第 8 點已要求），並與 `E-5`（`PREREG_S7_EDB.md` v1 第 6 點）要求的「沒有任何目標標記的記錄比例」一致。

---

## 9. commit 前必須完成的修正（彙總）

| 編號 | 修正 | 等級 |
|---|---|---|
| S-1 | T 改為區間（與 ST 同型的計數器配對、`T_START`／`T_END`／雙符號規則）；不可配對即整筆排除，不退回單點 | 嚴重 |
| M-1 | T 讀 raw aux 的 n；n 缺失或 ≥ 2 → `AMBIGUOUS_AUX` | 中 |
| M-2 | NOTE 影子規則（10 個形似起訖的樣式）與兩個彙總計數 | 中 |
| M-3 | NOTE／節律新樣式檢查；`NEW_STYLE`／`AMBIGUOUS_CHANNEL` → 整體 BLOCKED 的類別對應函式與測試 | 中 |
| M-4 | 修正案明寫不可解析 T 形態的排除風險與判讀 | 中 |
| M-5 | n = 1 的標記不造成記錄排除（epicmp `-S0` 語義） | 中 |
| M-6 | 文件曝光的如實揭露（曝光紀錄、逐規則依據、具名偏差 `A0-D1`） | 中 |
| M-7 | 以 34 個樣式表驅動的行為測試與其他缺漏的測試 | 中 |
| L-1～L-6 | NUL、極值優先序、計數器鍵、單一來源、稽核入口與 SHA、空白容忍 | 輕 |

REVISE_BEFORE_COMMIT
