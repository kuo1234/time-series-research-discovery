# PR27 independent review response

2026-10-25. Review: [5641475747](https://github.com/kuo1234/time-series-research-discovery/pull/27#pullrequestreview-5641475747); tasks: [Issue26 comment6393391528](https://github.com/kuo1234/time-series-research-discovery/issues/26#issuecomment-6393391528). Decision accepted: P0.6_CONDITIONAL_GO, Draft maintained, no method acceptance or merge. Existing P0.5/first simulation outcomes remain unchanged. #20/#22 are separate.

## Findings -> repair -> evidence

| Finding | Source/evidence | Repair | Test/verification | Remaining limitation |
|---|---|---|---|---|
| P0-A fixed times/background | old simulate.make_realization uses fixed t400 and periods32/64 | New immutable P06 generator: random position/duration/severity, independently drawn stream phase, periods24/48/96, noise/dwell/AR/amplitude variation; original four head bytes frozen | Random positions/durations/seeds, 896-point alignment, phase diversity, frequency replacement/noiseful omission; pre-run stream/source/config hashes | Known anomaly families remain; cross-generator artificial transfer is not real-data confirmation |
| P0-B supervised head vs untrained max | P0.5 full used labelled anomaly and normal-control examples | Keep all four equal-supervision frozen heads; full vs local+global increment required, not only vs max. Stage B pins seven-feature Logistic and matched pairing-destruction arms | Head SHA and column mapping checked before inference; no fit/train calls | New Logistic/pairing training is conditional, not silently run after transfer fails |
| P0-C normal-point FPR and localization | P0.5 control safety false; normal points on anomaly series also alert | Fixed independent normal-alarm budget alpha=.01; per-family AP/event recall/precision/normal FPR/localization; every control and anomaly-family normal FPR individually<=.03 for safety | Three-event counting, strict threshold ties, precision/null cases and localization checks; paired episode bootstrap | Offline future flanks are not causal delay; no universal alarm guarantee |
| P1-D flank contamination | Center exclusion does not imply normal flanks | Label-only post-score flank-overlap statistics at each scale; matched observed vs normal-counterfactual flank diagnostic preserving center | Center invariance and overlap tests; oracle diagnostic excluded from formal scores/gates | Oracle context unavailable at deployment; no causal mechanism claim solely from this diagnostic |
| P1-E calibration/artifact access | Prior same calibration scaled and thresholded; raw artifacts absent from Git | Independent scaling/alarm calibration; verify/copy explicit original artifacts; runner accepts model and EMPTY output path with hard cap | Hash mismatch before pickle, unavailable artifact failure, disjoint stream checks, source receipts, explicit environment | Hashes prove byte consistency, not all external access; trusted local originals required for frozen transfer |

## Original artifact acquisition and verification

Original directory on this host:

```text
C:/Users/kuo/.codex/worktrees/issue20-new-mechanism/time-series-research-discovery/research/issue20_integration_design/simulation_results/pointwise_final
```

This directory holds heads.pkl and scores_and_labels.json (~30MB) with original manifests and metrics-only repair receipt. It is not included in Git or exposed as a public download. Users on another host need a trusted byte-identical copy from the owner; missing originals => ARTIFACT_UNAVAILABLE, not automatic refitting. The tool never deserializes a pickle.

```powershell
python research/issue20_integration_design/verify_p05_artifacts.py --source 'C:/path/to/originals' --copy-to 'C:/tmp/p05-verified-empty'
```

The destination must be empty. Both model and score hashes are pinned; copied artifacts are reverified. Expected model SHA256: 68eb90baa63cf6473d761f070913c5fba92c97350292e9d30558ada040ef8483; score SHA256: 7055e95367525cf3d53eae549bbb723fd1875c53ae3a690ce8e29e5a35da4961. Only trusted hash-verified model bytes are loaded during transfer. Environment compatibility is reported; no dependency upgrade/install or substitute model is performed.

## Empty-directory runner and preflight

Read [P06_PROTOCOL.md](P06_PROTOCOL.md) before running. Both output directories below must be new or empty. Paths are explicit; no artifact discovery, overwrite or old-experiment rerun.

```powershell
python research/issue20_integration_design/run_p06.py --model 'C:/tmp/p05-verified-empty/heads.pkl' --out 'C:/tmp/p06-preflight-empty' --prepare-only
python research/issue20_integration_design/run_p06.py --model 'C:/tmp/p05-verified-empty/heads.pkl' --out 'C:/tmp/p06-transfer-empty'
```

Prepare-only: <=60 seconds, hash/generator/environment checks, no model deserialization or inference. Stage A: exactly one fully frozen transfer, <=600 seconds, <=4 CPU threads, incremental per-episode artifacts and original execution status. No new labelled training, Logistic fitting, memory update, real benchmark, GPU, TCN, VLM or visual branch.

## Execution scope and sequence

1. Commit/push P06 protocol, implementation and passing regression tests before scientific results.
2. Verify old original assets and perform prepare-only checks; fail explicitly on unavailable/mismatched assets.
3. One bounded frozen transfer under continuing authorized CPU research scope. Report its result first; no fitting to rescue failure.
4. Only TRANSFER_RETAINED, including individually satisfied safety, can justify a separately frozen Stage B. Logistic/pairing and any retraining have their own proposed budget, are not substitutes for frozen results.
5. Update this response and design with actual test/run evidence. Keep PR Draft and Issue26 open.

At this revision, the protocol is sealed and original assets verified; no P0.6 efficacy result has been read. The final execution/result status will be added after the bounded run, preserving any technical failures.

## 實際執行與驗證（審查修訂後）

封存協定4ee9e2e與實作5c04e04已推送並讀回remote SHA後執行。28項針對性tests通過。原件驗證、prepare-only與單次CPU frozen-transfer皆完成，後者125.38秒，四head與模型SHA不變。

**P0.6結果：TRANSFER_FAIL/REFRAME。** 區段macro AP full .59917 vs continuous max .46407（+.13510），同監督local+global .45705（full+.14212）。但spike AP比raw local低.16801，四control及含異常序列的正常點安全未全過。完整逐家族AP、固定預算event recall／point precision／normal FPR、定位與matched flank診斷見[P06_RESULT.md](P06_RESULT.md)。

獨立tester重算1,080組score metrics與12份float64 NPZ、model/source/protocol hashes及paired-episode bootstrap，全部一致；oracle-only共2,304對、每對center-preservation assertion通過，沒有進入formal gates。獨立收據見[verification](simulation_results/p06_transfer/independent_verification.json)。

**Stage B不啟動。** 同七維Logistic與pairing訓練已在協定列為條件階段，但本輪未滿足TRANSFER_RETAINED，故尚未完成這兩個新增監督對照，也不以新訓練替代失敗的frozen transfer。這是明確剩餘工作／停止邊界，不標成研究問題已全部解決。PR仍Draft、Issue26仍open。


## Review5641570645：只設計下一機制

接受P0.6為exploratory failure，未把文獻融合方向判死。新增[P07_DESIGN_DECISION.md](P07_DESIGN_DECISION.md)，並在P06_RESULT補原P0.5家族正例3/144/144/192/144/64（合691）的來源核對與binary weighting限制。提出局部突出度限制融合為單一待審候選，必須同時勝過相同L/F輸入的max、mean、hard gate；F明確為含local的原full head，不冒稱獨立interval branch。

既有score的零訓練診斷、raw-feature診斷與新split只列計畫，均未執行；未fit、forward、新score、test-label再分析或改動任何scientific source／舊result JSON。單一score以獨立normal calibration共享alpha=.01；normal support政策／bank更新另案，禁止用abstain掩蓋漏判與誤報。原Stage B保持停止，PR Draft、Issue26 open。這是設計交付，不宣稱新機制效果或已完成P0.7確認。


## Review5641643962：execution protocol草案與數值邊界

狀態仍為P07_DESIGN_CONDITIONAL_ACCEPT / EXECUTION_PROTOCOL_NOT_READY；新增[P07_EXECUTION_PROTOCOL.md](P07_EXECUTION_PROTOCOL.md)、[unit spec](P07_UNIT_TEST_SPEC.md)與guarded draft來源及manifest。

| Finding | 本次修訂 | 查核／剩餘限制 |
|---|---|---|
| P0-1 MAD floor可能放大離散F | 新版本P07_MAD_REJECT_V2：明確r_min、有限值／絕對z界線、全operators共享拒絕政策；不fallback或clip，一個episode不eligible就整份NOT_GO | 20個手製數值／99500fixture測試含常數F、ties、near-zeroMAD、極端數值與overflow audit；尚未觀察真實F是否退化；未實作all24 calibration runner |
| P0-2 稀疏spike非劣性 | 配對分層episode CI、AP／top1 NI門檻，跨界INCONCLUSIVE，不以平均過關當證明；同報95%與10個主要contrast之99.5%近似CI | 純CI endpoint fixture通過；沒有在scientific資料bootstrap，24episode與每stratum2個樣本仍可能低power |
| P0-3 完整生成規格 | period/noise/severity十二strata、confirm24／validation12、amp/AR/dwell／位置長度／streams與碰撞全指定，來源SHA及依賴核對 | 只列seed specs與99500開發fixture；validation／confirm construction仍拒絕，沒有新科學資料／分數 |
| P1 normal峰值與operator公平 | 固定事後分組與16-neighbor定義，全部方法同normalization／880mask／單threshold／總alpha | 只提交診斷計畫，未執行；不能以normal峰值分組挑超參數 |
| P1 support與文獻 | support另案、all-control安全不可省略；補NPSR官方code與CGAD DOI/官方metadata | 不訓練／重現競品，不宣稱雙分支首創或部署安全 |

獨立read-only審核核對全部8份draft source hashes與3個import-time依賴pin；20項fixture tests通過。這是草案可發布的檢查，不是P07科學執行核准。原P06 source/model/scores與歷史verdict均未改動；Stage B、GPU、新訓練／診斷／confirm均未執行。


## Review5643224096：IMPLEMENTATION_GO的runner交付

| Finding | 實作／證據 | 驗證與限制 |
|---|---|---|
| P0-A phased atomicity | prepare-only／normal-eligibility／execute-once分開；source/runtime/model/approval先驗；12validation正常資格後才24confirm正常資格，全部eligible才query；cache/context/threshold哈希、原子NPZ／journal／失敗收據；single-receipt execute claim | 三種mock全流程、query malformed／cache損壞／空目錄／重試阻擋、parent timeout＋worker watchdog回歸；沒有實際normal forward |
| P0-B statistics與gates | p07_statistics十contrasts共用10,000draw matrix，99.5% adjustedCI、NI端點與inconclusive、all5familyNI／6family正常點FPR／4control安全、point rank/midrank/ties | 純toy fixtures涵蓋zero gain／degenerateCI、sharedpaired resamples、hardgate must-beat、個別safety、stop優先；沒有用新confirm估計效果 |
| P0-C inputs/seals | 原HGB mean/std+signed-log與outerMAD分開；9arms同880mask，normalcache全驗後query；所有score/labels NPZ封存與第二次schema/hash pass後才metrics | Source identity13檔與runtime鎖定，byte-only model SHA通過；model未unpickle，沒有讀舊scores做分析 |
| P0-D sampling/claims | 原24/12strata生成spec不變，mockfake900000/910000IDs與實際350000/360000IDs完全分開；allmock檔案標MOCK_ONLY | 原generator public guard保持fixture-only；未生成科學split，不宣稱unseen-family/domain |
| P1 total budget | normal＋execute共用授權<=600秒／4threads，execute扣除normal parent耗時；內部worker也受watchdog；錯誤/timeout保留狀態 | mock/byte prepare使用60秒cap且完成，實際scientific600秒可行性仍未測；未製作有效science approval |

實作commits537ab5e／901873f與[最終V2收據](P07_RUNNER_PREFLIGHT.md)已交付。Root59項fixture/mock通過，獨立source檢查及preflight artifacts13個SHA／scope／runtime核對一致。Prepare-only只讀模型bytes做hash；normal-eligibility不是本輪的「無推論preflight」，它需要另行科學授權。本次未訓練、VLM、GPU、validation/confirm或新科學成績，Stage B未恢復。請按第四輪要求作一次runner驗收，再決定是否授權受限科學執行；PR仍Draft、Issue26 open。


## Review 5643522721: V3 integrity patches (2026-10-26)

Status: RUNNER_PREFLIGHT_CONDITIONAL_PASS / NORMAL_ELIGIBILITY_NEXT / CONFIRM_NOT_AUTHORIZED.

- Reconstruct the full 880-bit label mask from validated global half-open event spans and compare every bit over [72,952). Family, coordinate, overlap, count and length checks precede metrics. A one-position shift with the same event count is rejected with TECH_INCOMPLETE and no metrics.
- Check all 12 validation and 24 confirm generator specifications against the frozen phase/seed plan before backend construction or query. Reject unknown phases and non-36-row receipts. Period/severity tampering is tested independently for each phase after rewriting the receipt and its authorization hash.
- Targeted runner suite: **24 passed in 18.76s**. Independent final source review: no blocking findings. Historical V2 59-test result is retained; this round did not repeat the full suite or CLI mock runs.
- [V3 prepare receipt](preflight/p07_runner/v3/prepare_only/prepare_receipt.json): PREPARED_ONLY in 2.830s; all 13 source hashes match; model_unpickled=false, prediction_called=false, scientific_execution=false. V3 supersedes the V2 source identity for future handoff; earlier receipts remain historical evidence. Implementation commit: 1542e3d.

These are integrity checks, not an observed generator defect or efficacy result. Protocol, generator, statistics, frozen model and previous verdicts remain unchanged. Engineering work for this review is complete. A separate approval record is still required for the proposed single normal-eligibility-only run (cumulative <=600s, <=4 threads). This review is not an approval file; no real forward, validation query, confirm, training or GPU run occurred. PR remains Draft; Issue26 remains open.


## Review 5644118130: authorized normal-only result

Single run at frozen f3272d4: **NORMAL_ELIGIBILITY_COMPLETE**, 12+24 normal episodes eligible, query_calls=0, no metrics. Wall80.073978s, cumulative budget remaining519.926022s, four threads. See [raw evidence and result](normal_eligibility_once_v3/RESULT.md), including scales/ties/hashes and the missing per-call timing limitation. Stopped immediately after normal calibration; CONFIRM_NOT_AUTHORIZED. No method efficacy claim or historical verdict change.


## Review 5644201057: single confirm complete / STOP

Authorized execute-once completed24/24 episodes: SCIENTIFIC_EXECUTION_COMPLETE / **POINT_MECHANISM_STOP / METHOD_NOT_ACCEPTED / ALL_CONTROL_SAFETY=false**. 240family sets,1440primary+720aux records, shared10,000 paired stratified draws. Execute171.774478s; normal+execute251.848456s. Spike AP/top1NI, all three interval must-beats, utility and normal-pointFPR gate fail; unseen/drift controls fail. [Full report and sealed evidence](execute_once_v3/RESULT.md). No engineering errors, retry, tuning or Stage B. Single-use claim retained; no further execution authorized.
