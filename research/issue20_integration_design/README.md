# 連續逐點時頻融合：獨立研究入口

> **Latest review (2026-10-26): RUNNER_PREFLIGHT_CONDITIONAL_PASS / NORMAL_ELIGIBILITY_NEXT / CONFIRM_NOT_AUTHORIZED.** Both integrity patches, 24 runner tests and V3 byte-only prepare delivered: [Runner preflight](P07_RUNNER_PREFLIGHT.md). Real normal forward remains NOT_EXECUTED; historical P0.6 TRANSFER_FAIL/REFRAME and safety failures are retained.

研究追蹤：[Issue #26](https://github.com/kuo1234/time-series-research-discovery/issues/26)。這份交付從 main 建立，無需合併 O1 的 Draft PR #21；[#20](https://github.com/kuo1234/time-series-research-discovery/issues/20) 僅為研究背景，其既有 STOP 保留。

**目前：EXPLORATORY_POINTWISE_SIGNAL；ALL_CONTROL_SAFETY=false。** 同一人工生成器的新 test seeds 上，full head 的五個區段家族 macro AP .7023，簡單連續max .6176（差+.0847，paired-seed CI[+.0523,+.1221]）；point AP均1.0。Level與repeated退步，正常漂移／reference未見狀態誤報仍高。這不是實際benchmark有效性或新穎性證明。

## 建議閱讀順序

1. [設計計畫](DESIGN_PLAN.md)：方法取捨、文獻整合、P0.6跨生成機制與後續實測計畫。
2. [P0.5結果](POINTWISE_RESULT.md)：每家族與消融、所有安全失敗、scope與執行修補。
3. [P0.5固定協定](POINTWISE_PROTOCOL.md)：人工train／validation／test、正常負例監督與判準。
4. [文獻比較](LITERATURE_REVIEW.md)：NCAD、TFAD、CMP、PatchCore、Anlu等技術與直接重疊。
5. [首輪模擬結果](SIMULATION_RESULT.md)：被保留的SIMULATION_REFRAME、超時與等效快取修補。

## 範圍與重現

本PR只含這個研究目錄與針對性測試檔，P0.6另補原件驗證／runner及回歸測試。程式依賴numpy、scipy、scikit-learn；執行環境版本保存在兩輪simulation_results的environment.json。兩個實作互相以同目錄路徑載入，無需O1的harness、模型或benchmark。

從repo root驗證：

```powershell
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
python -m pytest tests/test_issue20_pointwise_fusion.py tests/test_issue20_integration_sim.py -q
```

原run_pointwise.py固定將輸出寫入本目錄的simulation_results/pointwise_final，並拒絕覆寫。Git中已附衍生結果，故在本checkout直接重跑會拒絕覆寫；不要刪除封存證據來重跑。重現時應將simulate.py、pointwise_fusion.py、run_pointwise.py與POINTWISE_PROTOCOL.md複製至**新的空白暫存目錄**，在其中執行run_pointwise.py；由runner自動限制4 threads與600秒，原始證據留在原位。這些是重現說明，不表示本次發布又重新跑過科學實驗。

逐點人工分數（約30 MB）與模型未納入Git；原執行檔案仍保留在先前工作目錄，獨立驗證已從該份分數重算指標。Git附完整逐seed衍生metrics、manifest與SHA，可檢查結果彙總，但僅checkout無法立即對原分數做完整再驗算，需取得原artifacts或另行重現。scoring來源SHA與後續evaluator修補SHA分開保存在receipt；歷史協定內短commit ID為原執行分支的本地識別碼，獨立PR採快照交付、以檔案SHA核對，不假裝它們都是本PR祖先。

首輪原始執行因超時未完成、P0.5原執行因control AP空值彙總失敗，兩者均保留原紀錄。P0.5只從凍結分數修補metrics，無重新訓練／預測。後續P0.6與真實資料、神經encoder或GPU實驗均尚未執行。

## P0.6：原模型凍結 transfer

請先讀[審查修正對照與原件取得程序](REVIEW_RESPONSE.md)、[封存協定](P06_PROTOCOL.md)。新的run_p06.py支援明確的model及空白輸出路徑，不需刪除原證據。原始模型未附於Git，需以verify_p05_artifacts.py核對可信原件；缺件會明確停止，不會重新訓練替代。先完成prepare-only，再執行一個有600秒上限的CPU transfer。Logistic／pairing的新增監督訓練為條件式下一階段，尚未執行。

P0.6已完成：[結果](P06_RESULT.md)為 **TRANSFER_FAIL/REFRAME**；原head保有區段增量，但尖峰與正常警報安全未過關。未做Stage B Logistic/pairing新增訓練，未重訓救分。P0.5的EXPLORATORY_POINTWISE_SIGNAL與ALL_CONTROL_SAFETY=false保留為歷史獨立結果。


第三輪交付：[P07_EXECUTION_PROTOCOL.md草案](P07_EXECUTION_PROTOCOL.md)、[數值／generator單元規格](P07_UNIT_TEST_SPEC.md)與[來源SHA清單](P07_DRAFT_SOURCE_MANIFEST.json)。20項手製／99500fixture邊界測試已通過；validation與confirm建構保持關閉，未載入模型或執行新科學診斷／實驗。完整preflight與runner尚未啟用，需另行審核與授權。


第四輪交付已完成可執行runner、統計aggregate與[runner/preflight收據](P07_RUNNER_PREFLIGHT.md)：59項純fixture/mock測試通過，byte-only prepare未反序列化模型，成功與兩種不合格mock流程均有收據。`normal-eligibility`是需要模型forward的科學階段，本輪沒有執行；validation／confirm未生成，沒有新訓練或P07效果結果。下一步只需一次runner驗收，再另行決定受限科學執行。
