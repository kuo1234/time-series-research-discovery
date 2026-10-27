# H5 complete runner implementation verification

2026-10-26。**COMPLETE_GUARDED_RUNNER_IMPLEMENTED / MOCK_VERIFICATION_PASS / PRIVATE_PILOT_NOT_RUN_OR_AUTHORIZED**。依[實作任務6400386106](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6400386106)完成單一B與既定comparators，未增加H5變體、未連線kuo、未讀私有cache/labels、未跑真實scoring/forward/GPU、新資料或live grant。`7a34c33`原準備seal的11項hash保持有效；其所有檔案與H4/P0/FC/H3歷史均未修改。

## Delivered code

| Source | Responsibility | Verified boundary |
|---|---|---|
| h5_policy.py | geometry/common M12、8+2 gains、獨立paid brokers、G3/G3m/G4/G5、strict J/admission、23個固定arms與label-free trace | 每policy先pay再scorer，whole237cache不可繞過paid-access API；q-only只可進明列gate-open controls，主方法不出警；MEAN先pixel合併再官方投影 |
| h5_scoring.py | source/cache pins、all-five FC-before-pool、CPU runtime/cache adapter、每paid view官方P0 map-first parity | 同階branch、融合bilinear前/後map、officialvector/time投影；native dtype，branch向量僅診斷。獨立執行P0並capture intermediates，不是adapter自己比自己 |
| h5_cpu_runner.py | immutable pushed-seal/grant、one-run claim、deadline/TERM、persistent stages/partial、全controls/parity/comparability/noaction屏障 | 每charge/scorer-call/parity record的順序及數量一致，exact七項P0checks/sourcehash；23-arm與6 phase-alpha masks、metadata、all-five完整後才可開labels |
| h5_evaluation.py | labels後raw/post及pre-admission/admitted fine-U AP、eventcounts、channel union、selected-verify診斷、baseline envelope、去TS5與coverage STOP | coverage gate使用anchor-eligible，不用q acquired支援填補；pair/stable retained分開，TP/FP不從兩channel相加；無rawarray輸出 |

完整named arms：COARSE、B、G3、G3m、G4、GATE_OPEN、BRANCH_ONLY、S10、P5、UNIFORM10、RANDOM10、GREEDY、OR、MAX_E16、REP_RAW、REP_E7、REP_E16、CON_E16、REP_SCAN、CON_SCAN、HYSTERESIS、HARD_NMS、SOFT_NMS。G3m是trace-conditioned null；global NO_ACTION/NO_INCREMENT/IDENTIFICATION_BLOCKED不開labels。主方法raw/post是dual-channel ranking，fine不平滑，並標明alpha=.01 admission-conditioned；pre-admission raw fine-U與admitted分母分開報。沒有新假設或threshold tuning。

## Fresh root verification

```text
/tmp/o1-h4-verify-venv/bin/python -m pytest -q \
  research/vlm4ts_o1_temporal_scale/h5 \
  research/vlm4ts_o1_temporal_scale/h4/test_h4_cpu_harness.py \
  research/vlm4ts_o1_temporal_scale/h4/test_h4_barriers.py
122 passed, 51 subtests passed in 10.94s
```

測試僅固定數值代數、既存來源函式、temporary mock files、fake Torch tensors、count-identity/public-evaluator doubles；未增造synthetic anomaly labels。整合用的coarse/fine vectors是unit fixture，沒有事件真值或模型性能含義。local `/tmp/o1-h4-verify-venv`：Python3.14.6、NumPy2.5.3、pytest9.1.1，無Torch，未安裝新依賴。沒有執行repo其他研究品質路徑：本次明確只授權unit mocks/fixtures，不以bare pytest觸發其他研究的資料／模型邏輯。

額外檢查：所有新Python檔compile、CLI無參數/無grant拒絕（未觸碰output）、固定source imports與doc links、git diff whitespace、原H5 preparation seal與歷史bytes。完整runner新seal所有filehash在提交前重新計算，seal本身由Git commit與未來grant exactdigest約束。沒有自填一個selfreferential commit SHA。

## What the tests actually prove

- 授權／source／remotehead：temp-only mock grant，owner text/watchdog/schema、source hash/dirtytracked/changedremote/oldhead拒絕；無auth在output/claim/private讀取前拒絕。沒有建立或測試live grant。
- 全cache存在也必須pay：獨立policy broker先charge才call scorer、拒絕unpaid reads、重複與超額、oracle/unsupported欄位；0/1/2 verify、G3m own peak、NOT_COMPARABLE不可替代、q不chain。
- 來源／score：mock caches/coarse與公開pinned P0，all-five FC先於任何pool，commonM12 fullpossibleunion；cache/source mismatch、Orion corruption先於input/inventory；native map-first與不同row峰值非線性反例；exact projectedmask、branchdiagnostic而非官方vector、sourceparity mismatch/TOCTOU拒絕。
- 實際engine→runner整合：五條固定代數records經真實 `run_series`、progress/metadata/control/parity validator後導出 `H5_NO_ACTION`；完整保存all-five 23arms及label-free summary，labels_read0。這不是H5私有結果。第9個paid view的注入失敗保存initial8+charged9、failed parity、claim與labels0；不是把失敗隱藏或退款。
- staged failure：geometry/cache/scorer parity／缺controls、noaction、無pair/無fine新增、matched-null NC、TERM都阻止labels並保留permanent claim/partial；另有全五條labels callback與mock evaluator的positive plumbing，用opaque/count doubles，不生成事件標籤。
- 評估：pooled F1由counts重算、全controls envelope/leaveTS5、anchor-eligible coverage而非q-only acquired、raw fine-U不丟掉rejected observed evidence、stable kept不能誤報成被context拒絕；fixed mask→canonical interval→publicOrion count interface，避免channel TP相加。

## Development RED history and independent review

各新增模組先因缺實作呈RED；整合過程另保留以下實質開發失敗，不作研究結果：intermediate capture前後維度錯；metadata filter誤刪labelcounts/M12/coarsehash；zero-action top-level status與guard不符；G5/gate-open少算q視角；G_verify未取anchor∩q；coverage錯用acquired U；admitted fine-U被誤叫raw；selected-verify診斷漏掉stable kept；interop重複setter風險；TERM與中途charge失敗trace遺失；sourceparity只信pass未驗完整checks；Orion source audit缺失；admission-conditioned control AP metadata不完整。均在mock/代數層以回歸測試修正，沒有私有run、調參或真實結果重試。

獨立read-only reviewer檢查fullrunner/control/scorer/evaluator，指出上述實質缺口並追蹤修正；其獨立觀察的較早focused suite為59 tests/35 subtests GREEN，另以真實policy fixture通過runner metadata/control validators（80 charged calls、41 globally unique views、86 progress events）。最終122/51是root的新執行，不能冒稱reviewer重跑這個最終count。reviewer沒有登入kuo、讀私有input或編輯檔案。最後source/control/parity修正與exactseal另以最終靜態核對收斂。

## Residual limits

完整source可供最後審查與另行授權，但**實際Torch/Orion/cache數值整合、CPU壁鐘／peak memory、native OS watchdog、live grant／remoteHEAD交換、私有NO_ACTION與品質均NOT_RUN**。fake Torch/NumPy parity不能代表GB10實際float32/device可用；未來任何一關失敗即terminal partial，不改碼再跑。外層KILL或無法中斷native call可能只留最後stage/claim，不能把它當重試許可。

沒有方法efficacy/novelty/confirm聲明。NAB Art/AdEx、A4、獨立confirm均NOT_ASSESSED。H4的兩次claim原樣保留；現在沒有H5 live claim或grant。PR21 Draft，Issue20 open；只有owner另行明確授權後才可單次五cache CPU kill-test，result必另commit。
