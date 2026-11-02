# P0.5 結果：連續特徵的逐點融合

2026-10-25。**EXPLORATORY_POINTWISE_SIGNAL；ALL_CONTROL_SAFETY=false。** 新人工種子的核心判準通過，完整版本有值得進一步驗證的整合收益；正常漂移／reference之外狀態仍未解決，尚不能宣稱已解決#20。

## 固定執行與技術修補

協定：[POINTWISE_PROTOCOL.md](POINTWISE_PROTOCOL.md)。實作先封存於be68f0b；四thread與自動600秒上限runner於17e62ed。16個train seeds各使用一類cycling anomaly＋四種正常control（共80條，71,680個有效點、691個正標籤），四個固定HGB消融head；6個validation seeds只診斷、不選模；12個test seeds與所有六異常家族／四正常control作成對評估。

訓練與全部1,620組預測在約254秒內完成，但原程序在報表彙總因normal control AP=None發生TECH_FAILED。原log/execution.json保留。修補commit605620c僅讓不存在的metric維持null、略過空值平均，並新增回歸測試；從封存分數做metrics-only評估，沒有重新訓練／預測。原scoring source與後續evaluator SHA分別記在pre_run_manifest與evaluation_repair；不能將修補後source冒充原執行來源。

分數SHA256：7055e95367525cf3d53eae549bbb723fd1875c53ae3a690ce8e29e5a35da4961。模型SHA256：68eb90baa63cf6473d761f070913c5fba92c97350292e9d30558ada040ef8483。

## Test point AP（每家族12 seeds平均）

| 家族 | raw local | 連續max(local＋global) | local-only head | local＋global head | local＋conditional head | full head |
|---|---:|---:|---:|---:|---:|---:|
| point | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| level48 | .1903 | .9993 | .1093 | .8462 | .8875 | .8964 |
| inversion48 | .1239 | .4035 | .0691 | .4423 | .4413 | .5092 |
| frequency64 | .0889 | .6231 | .0778 | .8767 | .8776 | .9394 |
| repeated3×24 | .1271 | .7457 | .0862 | .4643 | .5244 | .5375 |
| suppression32 | .0357 | .3166 | .1741 | .3987 | .5221 | .6292 |
| **五個interval家族macro** | — | **.6176** | — | **.6056** | **.6506** | **.7023** |

Full相對連續max的interval macro增加 **+.0847**，獨立2,000次paired-seed bootstrap 95% CI **[+.0523,+.1221]**。重抽seed，先在seed內平均五個家族，不以所有點當獨立樣本。這是固定人工生成器上的描述性不確定性，不是跨benchmark證據。

**保留不利結果：** full在level與repeated兩類明顯低於簡單max。不能將macro改善說成每種異常都改善。Full與raw local的point AP皆為1.0（差0，CI[0,0]），屬此人工測試的天花板；不能藉此證明一般尖峰定位無損。前一輪報的是經驗tail分數，這輪raw local沒有先量化，不能把跨輪AP差全部當作新分類器的因果收益。

## 固定判準與消融

| 判準 | 觀察 | 結果 |
|---|---|---|
| full−continuous max interval macro >=.03 | +.0847 | PASS |
| full−raw local spike AP >=−.02 | .0000 | PASS |
| clean/regime平均alarm <=.03 | .02590 | PASS |
| CONTEXT_VALUE：full−local+global learned head >=.02 | +.0967 | TRUE（限本人工設定） |
| full−local+conditional learned head | +.0517 | 正向增量 |
| ALL_CONTROL_SAFETY：四個control各自<=.03 | 未達成 | **FALSE** |

四control的full alarm fraction：clean **.03116**、regime **.02065**、unseen_regime **.32403**、drift **.57375**。即使核心平均門檻通過，clean單獨也超過.03，不能宣稱已知正常狀態全都合格，更不能宣稱整體安全。正常calibration與test仍存在序列相依／分布差，沒有普遍FPR理論保證。

本輪把drift與unseen_regime作為head訓練的正常負例。它們只是對reference bank未見，對head並非未見正常機制；即使如此，誤報仍高。新增正常監督資訊的收益不能歸於reference檢索本身。Full與簡化head使用相同訓練資料，故它們的差異比對未訓練max更能支持特徵的增量訊號。

Validation full interval macro約.7959、continuous max約.6168；validation clean/regime平均alarm約.00902。未依validation調整模型或threshold。完整validation、test與逐seed metrics見[metrics.json](simulation_results/pointwise_final/metrics.json)。

## 設計決策

1. **保留連續逐點判別作下一版候選。** 目前證據支持以多尺度參考差異作特徵，而非先把所有分支壓成相同尾排名、直接取最大值。
2. **Context維持可移除選項。** 這輪相同訓練資料下有增量，但前一輪非學習conditional未勝global；只有在不同生成器與真實資料重現增量，才納入最終方法。
3. **下一個瓶頸是正常分布改變與兩個退步家族。** 下一協定應先固定新generator、normal regime support／更新規則與對照，不以當前test labels調threshold。可比較SAND式正常pattern更新；需要防止異常被學入bank。
4. **暫不升級大encoder／視覺分支。** 先確認收益能跨period、noise、drift、異常位置／強度與家族轉移。整合論文需要勝過NCAD／TFAD與同資訊數值基線；本輪尚未完成這些比較。

## 獨立驗證與交付

獨立tester從完整封存score arrays重算全部test／validation metrics、事件命中與FPR，0 mismatch／最大數值差0。確認模型、分數與metrics hash、修補receipt，以及每seed／method門檻。11項pointwise測試通過，加上原7項simulation測試。先前Astra審查在完成第一輪結果驗證後遭遇用量限制，本階段採Luna tester與root檢查；不聲稱Astra審查了新模型。

[獨立驗證](simulation_results/pointwise_final/independent_verification.json)、[模型／分數manifest](simulation_results/pointwise_final/scores_manifest.json)、[技術修補](simulation_results/pointwise_final/evaluation_repair.json)。人工逐點分數與模型保留在同目錄但git忽略，供本機重算；只提交可審查的衍生metrics與hash。
