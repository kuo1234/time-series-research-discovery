# H5 complete guarded CPU runner — immutable pre-run protocol

2026-10-26。依 [正式實作任務6400386106](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6400386106)，完成既定H5 B與固定comparators、CPU adapter、authorization/claim及labels屏障。**IMPLEMENTATION_PREPARATION_ONLY / LIVE_PILOT_NOT_AUTHORIZED**。這不是新方法設計或額外實驗授權；未登入kuo、未讀cache/labels、未真實scoring/forward。原 `7a34c33` preparation檔案及 `H5_CPU_SEAL.json` 保持不變；其「runner未實作」描述是歷史狀態，由本protocol和新 `H5_RUNNER_SEAL.json` 的版本取代。方法公式以[既定設計](H5_METHOD_CANDIDATES.md)與[先前CPU契約](H5_CPU_PROTOCOL.md)為準，下列只明確化實作中的介面／成熟控制算子。

## 1. Source, data and run boundary

五條固定序列（依序）：A3Benchmark-TS2/TS4/TS5/TS13/TS23；T1680、nB237、nA25，w28/stride7，240px/patch16，M12、seed20261024，query/config≤10、總部署47 images=1.88×。已有237 token caches只供按policy已付費的view作matching；不得掃全237分數選query。既存cached研究端新增encode0，但部署coarse25/reference12/query10照算。無新資料、NAB/A4、GPU、encoder construction/forward、訓練、下載、VLM API。

上游VLM4TS `0be0fc57112debc488b646202884547465d4a0fa`；model_utils Git blob `1c2468d7da8c4ea33fc9da62b9f8bc4108f153e8`；Orion source ref `10b76ac4830af1750c67c85e002a0f36f4395807`，common/contextual blob固定沿H4。P0 SHA256 `8f66b96a61401f72873ece58b63a60d43d9d708db486e01f974b7dcbd54e0954`，FC `b236faa96e839bafee4a79a31f0066d801bcb37e199d13ae42e813aa735783c2`，H3 inventory `1b14dc2bc245b044d260d2cb88498be393922832e38001fb14567d309c5279f0`。五cache exactSHA由immutable H4 seal抄入新runner seal，核對inventory/bytes/hash/CPU tensor shape/dtype/finite/patch masks。當前coarse觀測hash保存；沒有historical coarsehash仍UNKNOWN，不升級。

所有舊source/history/seals/claim不修改。新protocol、完整runner/modules/tests/fixtures與pinnedsources納入 `H5_RUNNER_SEAL.json` exactSHA256，seal本身由本次pre-run Git commit固定，不能selfhash。新seal schema `o1-h5-cpu-runner-seal-v1`；canonical branch `research/vlm4ts-o1-temporal-scale`、URL `https://github.com/kuo1234/time-series-research-discovery.git`。提交後須核對remote HEAD與本機完全相同；將來result必另commit。

## 2. Authority and one-run claim

預設CLI拒絕，準備驗證只透過明列本機pytest；`run`須 `--execute-authorized` 和外部grant。Grant schema `o1-h5-run-authorization-v1`，authorized=true，非空authorization_id/owner_authorization_text，exact five `series_ids`，protocol_sha256/runner seal_sha256、expected_git_head_sha、remotely_pushed_commit_sha、固定remote_branch，以及watchdog `{term_seconds:900,kill_after_seconds:10}`。grant記owner意圖，不是把JSON變成授權；本次不生成live grant。

在任何private input或output mutation之前，驗證source committed bytes、全部seal hash、clean tracked HEAD/branch/canonicalremotehead、fixedroots。output必須全新、位於repo與inputroot之外，parent已存在；不可symlink重用。隨後在fixedroot `/home/p76141495/vlm4ts_phase_r` 以O_EXCL建立 `h5_cpu_kill_once.claim` **先於private reads**，再建立output。claim永久消耗，failure/STOP/timeout/success都不刪/不reset；兩次H4 claim原樣保留。建立output失敗仍算消耗。過去claim存在一律拒絕，不用另一output/grant繞過。

CPU4 threads、CUDA hidden、內部900s alarm/stage deadline；未來operator另以GNU timeout `--signal=TERM --kill-after=10s 900s` 啟動整個process，TERM900s/KILL≤910s。native-call timeout mock不能證明OS watchdog；grant不能代替實際外層命令。任何真實失敗只保存terminal partial，無automaticrepair/retry。

## 3. Geometry, common memory and paid-view visibility

先對五條逐個hash/coarsegeometry/FCselectorparity，再建所有固定配置及K10±1幾何聯集，排除其±3 index；所有arms共用從剩餘pool固定抽出的M12。不得先看fine再挑memory；pool<12整批TECH_BLOCKED。實際P0投影mask用pixel lattice與兩endpoint observed條件，missing不當normal。

B/G3/G3m各有獨立paid state與scorer access；初始8、兩回合各1新uniqueview、無q chain、原anchor最多verify一次。scorer callback只會在broker完成pay後被呼叫；在policy層讀取未付費view直接拒絕，即使宿主已載完整cache。G3m只接B兩回合types，從自己的paid origins/peaks依已封存SHA priority選target與direction，不共用B maps/targets；NOT_COMPARABLE不補值。

G1 S10/P5/uniform/random/greedy各付自己的10views；G2/G4/G5 replay只用B實際paid view，不額外取得query。BRANCH_ONLY使用固定S10，關閉conditional query而保留stablebranch admission。記每policy角色、查詢前可見origins、每次paid/scorer access、gains、selected types、querycount/部署cost、actualmask；記研究端重複matching與uniqueview，不能冒稱全部comparator只花單次部署成本。

## 4. Official scoring and no-label barriers

每次paid query：同M12、原few_shot/harmonic maps，按P0原dtype同階L/M/P先平均、原finite path、bilinear240，再每column row-top25%，最後原全域pixel→time。各branch向量只是rank/d diagnostic。直接對原P0 scorer獨立captured intermediate比較融合2D/bilinear後map、官方vector/time值/mask；不能以adapter自己與自己比較作source parity。mask exact、finite，maxabs≤1e−6。所有實際用過views都須通過，任何source/map/dtype/mask mismatch終止，不能改upstream。

Action decisions/admission固定主alpha .01、rank .9、edge .5、λ1、8+2。q只驗證所綁anchor、不得q-only出警；J由strict f>coarseτraw及實際peak建構，pair距離≤1、q rankgate、交集min、admitted重疊max，缺測NaN。coarsecontext不被覆蓋。80%幾何floor只叫nonprotective initialinvariant。

所有五條、所有必要比較source/geometry/cache/parity/action/role/controlcomplete/NC屏障通過，才判全局：verify總數0或anchor J總數0→H5_NO_ACTION；無pair-VERIFIED或無fine新增區間→H5_NO_INCREMENT；任一matchednull NC→H5_IDENTIFICATION_BLOCKED。這些labels前STOP均保留0/1/2分母，不開labels，不換τ/rank/λ/seed。單條0verify保留，而非drop；其conditionalacquisition不可歸功。

## 5. Fixed comparison/operator semantics

- B的post ranking是設計中的 `max(z_EWMcoarse,z_admitted_fineraw)`，**不是EWM(Bscore)**；raw描述phase為 `max(z_rawcoarse,z_admitted_fineraw)`。admission固定主alpha後不重新query；secondary .1/.001只套用同份frozen/admittedfine與相應coarsephaseτ，不看結果重選。輸出標明post_role=dual-channel/unsmoothed-fine，不誤稱對整條hybrid平滑。主post alerts為coarseEWM>τewma OR admittedfineraw>τraw；rawphase用coarseraw。
- G1配置使用原H4 B的identityreplacement：officialMEAN fine在其actualU取代coarse，外面coarse；raw/EWM全hybrid各報，不作A/B跨memory增益。GREEDY每步最大weightedmarginal timecoverage、spacing≥4、tie小index，須10或阻擋。
- G2的OR/GATE_OPEN在B實付views上關掉admission、rawfine threshold與coarsephase OR；q在這些gate-open消融中是有意取消角色限制的control，不能混入B主方法。
- REP/MAX matchedfine在B actualU做原S1 momentmatch(ddof0)，REP取代、MAX與coarse逐點max；fine std0時回coarse（原S1）；E7 span7、E16 floor(.01T)、RAW不平滑。CON原S1公式medianb/coarse正部mass、perview `(v−min(v))`（零sum則uniform）分配，ascending viewindex是legacy overwrite控制。SCAN固定windows1/7/29/61/241、center=True/min_periods1 rollingmean各自mean/std(pandas ddof1)標準化再max；沒有finite配置則TECH_BLOCKED。僅控制沿用這些成熟算子，不改B。所有alert thresholds仍按coarse同phase scalar，沒有oraclealpha。
- G3獨立固定SHA優先重查最多2；G3m matchedtypes各自paidstate；G4相同actualviews的scalar peak tuple permutation；BRANCH_ONLY=S10 stablegate且無requery。Hysteresis/hard/softNMS各獨立，使用原設計固定IoU/cutoff，不串接。

## 6. Labels, metrics, decisions and privacy

labels barrier後只載既定五條、callback逐條計數。完整report逐series、全部arms/兩phase×固定alphas、raw/post AP、fineU及其陽性分母、eventcounts/P/R/F1、FP、positive-timefraction、eventcoverage、maskcost、coarse/fine新增/union各自publicOrioncounts及bridge/intervalcountdelta。canonicalunion只算一次，channel TP不能相加；Orion非one-to-one，不能稱temporalbox驗收。

所有5條macroAP與pooledTP/FP/FN/F1、去TS5四條同報，B比G3/G3m/G4與所有simplecontrolenvelope的F1幅度≥.02、去TS5方向不得反轉；anchor-eligible事件覆蓋相對S10損失≤.05（不借q-onlygeometry填補）。其餘沿既定kill條件。NO_ACTION/NC或比較缺失不能報方法PASS；通過也僅exploratory increment screen、novelty unresolved，沒有統計確認。NAB Art/AdEx、A4/confirm一律NOT_ASSESSED，沒有GPU或未讀資料授權。

out只寫審查用metadata、aggregate/per-seriesderivedmetrics，不輸出逐點raw/fine/branch分數、tokens、rawlabels、timestamp、event/predictioncoordinates。in-memory arrays不在JSON序列化；manifest顯式摘要，含stage/hash/authID/counts/timing/peakmemory、prelabeltrace、pairquery/component units、q-only admitted0、NO_ACTION/NC/failure/traceback。真實terminalpartial保留claim與已完成記錄，不自動重跑。

## 7. Verification and chronology

本地mock/algebra與independentcode review見 [H5_RUNNER_VERIFICATION.md](H5_RUNNER_VERIFICATION.md)。本次避免重複呼叫僅能設定一次的Torch interop setter：runtime載入後只以getter驗證4 threads；[官方API限制](https://docs.pytorch.org/docs/2.14/generated/torch.set_num_interop_threads.html)。mock GREEN不證明實際Torch/Orion/cache可用、不證明nativewatchdog/remote授權交換或方法性能。只有本source seal通過review且owner另行明確授權後，才能一次執行。新run結果另commit，無unreviewedlivepatch。PR21保持Draft，Issue20 open；無H6或topic switch。
