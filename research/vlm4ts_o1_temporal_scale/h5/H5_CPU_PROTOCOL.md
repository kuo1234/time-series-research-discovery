# H5 CPU kill-test protocol — preparation seal, no run authorization

2026-10-26。依 [正式審查6399809651](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6399809651)，本次只允許 R1–R4 文件修正、無標籤代數fixtures與最小CPU協定。**PREPARATION_ONLY / PRIVATE_SCORING_NOT_AUTHORIZED**；[方法規格](H5_METHOD_CANDIDATES.md)仍為researchable conditional、novelty unresolved，沒有新增方法品質結果。

## 1. 此次封存的實體與限制

`h5_cpu_contracts.py` 是無私有loader、無encoder、無labels、無network、無run入口的pure helpers；`test_h5_cpu_contracts.py`／`h5_mock_fixtures.json`只使用固定數值、maps、interval geometry與action indices，不含合成異常標籤。測試驗證契約，不是實作完整method／source-score parity／Torch整合。`H5_CPU_SEAL.json`固定方法文件、此protocol、helpers、tests、fixtures與既有P0/FC/H4來源hash；seal本身由獨立Git commit固定，無循環self-hash。

**此次不包含可執行私有pilot的runner。** 不能把pure helpers的GREEN當作真實harness已可執行。未來需在此協定上接上固定scorer／evaluator／ledger、通過下列source barriers後，把完整整合的runner另以immutable source seal綁定；先前seal不得回寫。只有final review與owner明確新授權之後才可產生外部grant、連線kuo、啟用live run。不得要求使用者批准一個尚未完成的可執行版本；任何宣稱可run之前必須完成／封存整合並清楚列出hash。

## 2. R1：coverage invariant 的代數與屏障

K10按原FC coarse-window maximum/stable tie/spacing≥4，先取8。理想不重疊28-point views是224/280=.8；因此remaining兩個slot都verify也常過floor。這只叫 `INITIAL_COVERAGE_INVARIANT_NONPROTECTIVE`，**不保障第9/10 proposal或事件**，不加強比率、不以H5 quality重選8+2。

未來在labels前以原P0 pixel→time mask分別保存initial U、S10 U、每回合acquired U、anchor-eligible U、admitted U的count/hash、intersection/union；不以28個理想點取代實際mask。q多看的時域不具新proposal權，event coverage STOP以anchor-eligible U為準（總事件分母），不是任意合併acquired U。fixtures的224/280只驗邏輯，不聲稱重驗實際A3投影。

## 3. R2：action trace、G3m與無動作停止

- 主方法、獨立G3、matched-count G3m均有各自paid state：初始8 anchors，回合9/10各買1 unique view。原K10已付費anchor才可發起verify；q不可再verify，禁止chain；同anchor至多一次。query/reference被拒也照計，未付費fine的map/peak/rank不出現在決策輸入。讀到全cache blob不等於全map可供selector使用：實際runner必須透過按policy分離的paid-view accessor，記每次可見輸入。
- B先封存無標籤action trace；只把round9/10的 `new|verify` **兩個字串**送G3m，不傳B target、gain、q direction或score。G3m每回合使用自己的paid origins、各自已付費peak、合法q/coverage檢查，以SHA-256 UTF-8 `20261025:<series>:G3m:<round>:<anchor>`排序，tie小index；new採下一K10順位。round9取得自己的資訊後才決定round10，禁止預查尚未付費q。G3m可能偶然選到B相同target，允許但不得被強迫。
- 無法匹配：該回合與序列 `NOT_COMPARABLE`，不得補new、換seed、借B target或填性能0；整批 `H5_IDENTIFICATION_BLOCKED`，保留trace、後續labels/quality NOT_ASSESSED。它是**trace-conditioned null**，不是獨立deployable policy或隨機化因果證明。
- 原G3保留，依自己預先SHA priority最多2次verify，geometry不合法時按原規格new；不繼承B trace。G3比較整體policy，G3m隔離同動作型態/次數的位置選擇，G4固定actual views/masks作admission placebo。三者分開，不將G3的收益全歸於d·e。
- B某條0次verify：該條 `H5_NO_ACTION_FOR_SERIES`；allocation為S10，但fine gate仍可能改變alerts，所以不能把結果歸功conditional acquisition。若五條合計verify=0或anchor J總數=0，整批 `H5_NO_ACTION`，labels不開。若沒有任何pair-VERIFIED成分或沒有fine新增區間，`H5_NO_INCREMENT`，不靠stable-only/OR救方法。不能根據結果調λ=1、.9、τ、8+2。

fixtures要求0/1/2 verify完整兩回合schedule（new/new、new/verify、verify/new、verify/verify）、fresh own state、新anchor paid後才可提供peak、不可匹配、no-chain、duplicate/budget/unsupported payload拒絕。零verify只證明查詢機制未使用；非零verify只證明有動作，**不是reliability成立**。

## 4. R3：官方P0 map-first 路徑及反例

來源：P0 `g2_p0_harness.py::score_windows/window_vectors`；上游 [model_utils.py@0be0fc5](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py)（本次透過GitHub公開來源讀取，SHA-256 `1a71411ce0a9ccfe67fb758161ed6060d4544cb5c62dc892134d80af1f25efc3`；Git blob應為 `1c2468d7da8c4ea33fc9da62b9f8bc4108f153e8`）。不複製或修改upstream。

唯一官方 `f_k`：few_shot＋harmonic aggregation後取得同階2D `L,M,P` → `(L+M+P)/3` → 原P0 finite處理與bilinear240×240（原參數）→ `aggregate_anomaly_map(map,.25)`逐欄取最高ceil(.25H)個row的平均 → 原pixel→time projection。H5非法branch/nonfinite仍fail closed，不能靠新增nan處理挽救結果。各branch自己的resize→row aggregate→project僅供rank/d gate，絕不將三個1D vector平均冒充官方f。

固定非線性反例：4×1 maps，L在row0為12、M在row1為12、P在row2為12，其餘0。先map平均後top1得到4；先各自top1再平均得到12。無事件、無label；測試應明確證明不等價。另用非identity bilinear代數fixture驗證融合2D map及resize後map一致；它不是Torch device/dtype parity的替代。

真實runner的labels前barrier須逐個所用view與同M12的未變P0核對：融合前同階branch shape/value、融合2D map、bilinear前/後2D map、官方1D vector、最後time mask和值。維持上游原dtype，不因mock使用float64就改live dtype；mask exact、finite exact，value maxabs≤1e−6。不通過即TECH_BLOCKED，不換aggregate/scorer。這些live parity本次NOT_RUN。

## 5. R4：q只驗證自己的anchor

角色強制：`new_anchor`可提出J；`verification_q`即使自身stable、分數最高或在多出的7點出現peak，都不得獨立提出alert。q的component只是anchor的verification evidence；沒有額外q-only臂。本角色資訊必須來自sealed action ledger，不能由component自行宣告。

已付費anchor J的stable規則為peak三branch rank≥.9且e≤.5。否則其明確綁定q的超閾值component peak須距anchor peak≤1點且q三branch rank≥.9；q不另要求e≤.5。多個q成分合格時先最小peak距離、再最早q peak；交集空拒絕。只有原J∩qJ的observed點可admit，取pair min，缺測保留。不同admitted成分重疊時pointwise max；沒有support就是NOT_OBSERVED，不填0。

fixtures必須包括（只對已建構的J驗admission）：q-only stable在anchor外全被拒；q在anchor內stable但沒有合法pair亦拒；合法pair只留下交集、相差1但無交集仍拒、branch gate失敗拒、q無edge條件、anchor stable與q角色不能混淆、missing保留、重疊admission score唯一且order invariant。超閾值J的建構與tau篩選屬未來runner責任，這次helper沒有tau輸入，不宣稱驗證低分區段不被建成J；必須在live source barrier補上。component宣告的peak須等於其區段實際最大值、tie取最早，否則拒絕。不得使用synthetic event labels。

## 6. 未來labels屏障前後的輸出

每series、每policy保存：source/cache/coarse observed hashes（歷史coarse parity UNKNOWN不可升級）、兩phase coarse threshold、各paid view raw min/median/max與J數；anchor stable/unverified、q J數與q-only admitted固定0、所有action選擇前eligible list/paid inputs、new/verify count、q驗證成功/失敗/空交集、拒絕／採納fine區間數、acquired/anchor-eligible/admitted U、G3m schedule/own target/NOT_COMPARABLE、cost與stage/timing。這是labels前threshold/trace診斷，不是用labels調門檻。ledger須分清units：paid verify actions是query次數，pair success/failure/empty是anchor-component次數；同一q可驗多個component，未評估的stable component不算failure。helper stats的verify_attempts與verify_success/failure不能相除宣稱query成功率。

所有5條且全部必要controls完成source、geometry、map parity、action、role與可比較性屏障後，才可一次開啟既定5條labels。分開報coarse-only、fine新增、canonical union的TP/FP/FN；報fine extension/bridge造成的interval計數改變，不把coarse TP+fine TP當union TP。原有n5、去TS5、G3m與G4、全部simple controls/固定alphas都報。方法screen與coverage STOP沿方法文件，不重選門檻；NAB Art/AdEx、A4、獨立confirm一律NOT_ASSESSED。

## 7. 未來固定執行界線（不是現在的grant）

僅TS2/4/5/13/23既有五cache；零encoder forward、零新cache/下載/模型訓練/API/新資料/NAB/A4。CPU4 threads，900s外層GNU timeout TERM、+10s KILL，內部stage deadline；單一fresh output，在任何私有讀取前以O_EXCL建立固定 `/home/p76141495/vlm4ts_phase_r/h5_cpu_kill_once.claim`，失敗/timeout/成功均永久保留，無自動repair/retry。兩次H4 claim原樣留存。現在不建立H5 claim、不生成authorized JSON。

未來外部grant必須同時包含owner明確授權證據、五序列allowlist、完整live source seal/protocol SHA、clean tracked HEAD、canonical remotely pushed相同commit；JSON本身不是授權。invalid grant/舊head/dirty source/既有claim/既有output都在private reads前拒絕；partial evidence包括labels_read、new_encodes、stage、error/traceback、elapsed與peak memory。runner本身需先完成這些negative-barrier tests；本次pure helpers未驗證live grant/claim watchdog。

研究GPU額度只是未來可能申請：加入G3m後query聯集上限51、加M12為63，每11條≤693新增fine encodes；單config A3仍47/25=1.88×。此修正取代舊671上限，沒有新增GPU授權。未讀A4/NAB候選的存取與乾淨性仍UNKNOWN，本次不查。

## 8. 判定與交付驗證

R1–R4的修正令「位置選擇」「動作次數」「admission」可分開被否定；不是新方法已成立。`H5_NO_ACTION`、matched null不可比、只與OR/門檻工程同樣好、或未勝G3m → `H5_LOW_NOVELTY_OR_NO_INCREMENT`／相應STOP，不增造下一個後處理變體。只有控制與機制均勝出才保留 `NOVELTY_UNRESOLVED` 候選資格，仍非確認。

準備測試結果、獨立複審與source seal見 [H5_PREPARATION_VERIFICATION.md](H5_PREPARATION_VERIFICATION.md)。PR21保持Draft，Issue20保持open，全部歷史S1/S2/H3/H4資料及claims不改。
