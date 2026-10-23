# Attempt-2結果：`P2_RECOVERY_STOP_UNPROMISING`

日期2026-10-24。依 [review 5631742619](https://github.com/kuo1234/time-series-research-discovery/pull/14#pullrequestreview-5631742619) 允許的pre-forward技術恢復例外，完成一次CPU strict-load驗證與一次固定pilot。**唯一terminal為 `P2_RECOVERY_STOP_UNPROMISING`**；不是loader再失敗，也不是原attempt-1升格成功。原attempt-1 `P2_PILOT_BLOCKED`、全部舊P1c/d狀態與marker完整保留。

## 完整性與loader

執行前封存commit `bccf6c5`，attempt-2 lock SHA=`76314674c30af7526b8f28520cab799adc6277870b76125f7af25dc4d649dcd2`，P2 design manifest仍=`55b60158cc646a9d9b69f23ddbf01dcd9bb4292f9948b299ba09c4972d04a0e4`。新lock綁定原attempt-1 artifacts及numeric.json SHA=`d6b918409ab0760ba99a5446edaeb5f22ffe925cca9b9851d220ae24cbb0e7a0`；AR/ARX直接重用，不重新fit，不挑新baseline。

同官方hash checkpoint先驗證350,837,078 bytes／`5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`，再CPU `torch.jit.load`提取state_dict，移除三個已記載metadata keys，strict載入同版OpenCLIP `ViT-B-16`。302 keys、149,620,737個finite floating values，missing/unexpected keys均空，destination float32。CPU preflight3.812s、0forward。來源與逐key證據在 [cpu_load_evidence.json](../experiments/swat_p2_attempt2/cpu_preflight/cpu_load_evidence.json)。

Registry `quick_gelu=True`，但installed factory的ViT-B-16原config缺該flag，`force_quick_gelu=False`只警告、不自動改activation；實際GELU與原attempt-1／pinned release在該installed version的default路徑一致。未切QuickGELU救結果。這不認證與OpenAI原始QuickGELU數值輸出等價。

stderr的`No pretrained weights loaded ... initialized randomly`是`create_model(pretrained=None)`在strict state載入**之前**的初始化警告；之後完整strict state載入並驗finite，不能據該警告推斷正式forward使用隨機權重。正式runner的loader evidence再次記錄302 keys與checkpoint SHA。

## case-control排名（24正＋24正常，非部署prevalence）

| 臂 | AUROC | AP | matched正case高於normal（/24） | normal case高於cal99%（/24） |
|---|---:|---:|---:|---:|
| I-full | .603299 | .567441 | 14 | 2 |
| J-joint | .613715 | .584827 | 14 | 2 |
| I-half | .672743 | .601935 | 16 | 2 |
| J-independent memory | .608507 | .578142 | 14 | 2 |
| AR（原partial結果重用） | .401042 | .532444 | 10 | 6 |
| ARX（原partial結果重用） | .428819 | .573466 | 11 | 7 |

| 臂 | 前半 AUROC/AP | 後半 AUROC/AP |
|---|---|---|
| I-full | .611111/.571804 | .590278/.610804 |
| J-joint | .520833/.565820 | .704861/.652024 |
| I-half | .562500/.555813 | .774306/.681970 |
| J-independent | .500000/.539431 | .704861/.652024 |
| AR | .500000/.582162 | .326389/.506217 |
| ARX | .527778/.638938 | .354167/.562713 |

完整48case score、24組positive/matched-normal delta、逐case above-cal99、event duration、新overlap／原IoU與各half表在 [metrics.json](../experiments/swat_p2_attempt2/results/metrics.json)。ID21取長事件中間只檢查狀態，不推onset或delay；FIT101/LIT101是否受每次attack影響／工況匹配仍未知。這些是50%平衡探索case，不報真實SWaT部署F1、precision、全天誤警率或純關係因果GT。

## 三項判定與封存STOP

1. **同pair品質非明顯退步：未通過封存的case-level條件。** Joint整體AUROC/AP雖略高I-full，逐event排序卻有4 gain（IDs32,26,21,25）／4 loss（17,20,8,30）。封存規則loss≥3即quality collapse，已觸發；不能事後只看平均AUROC宣布noninferior。I-half另比joint多2個paired wins（12,34），亦顯示joint收益沒有一致優於解析度對照。
2. **實測成本改善：本次計時條件通過。** Joint .5242s對I-full1.6976s，ratio .3088（約69.1%較低），allocated peak相同。此數字是單次固定順序、含warmup的per-arm pipeline計時，不是穩健加速估計；I-full先執行承擔更多初始CUDA／host overhead，I-half同樣200正式圖卻只需.9888s，說明次序／warmup／runtime波動的限制。未重跑timing以找更好數字。
3. **numeric支配：否，但strict增量STOP仍未過。** ARX AUROC/AP低於joint，未全面支配；joint對ARX有8 gain／5 loss。對I-full卻4 gain／4 loss，未達「修復≥2且loss少於gain」的封存規則，因此`zero_incremental_numeric_or_full_benefit=true`。這個嚴格條件與品質loss門檻共同導向STOP，不代表「numeric方法已證明全面更好」。

以上三者必須並列：不能把成本改善救成研究通過，也不能把嚴格STOP寫成CLIP本質上無法感知關係。此研究窗口級tuple-memory只衡量paired co-occurrence；LIT101的112px量化風險未因一次AUROC抹除。所有負例與差異保留，不改renderer、scorer、cases、cal或metric。

## 成本與執行帳

| 臂 | 正式＋warmup image-equivalents | forward calls | render /transfer /encode /pooling /cache /NN 秒 | arm端到端秒 | GPU peak allocated/reserved bytes |
|---|---:|---:|---|---:|---|
| I-full | 200+2=202 | 11 | .0155/.0280/.9069/.6345/.0125/.0167 | 1.6976 | 793,468,928 /889,192,448 |
| J-joint | 100+2=102 | 6 | .0066/.0107/.3387/.1049/.0128/.0318 | .5242 | 793,468,928 /889,192,448 |
| I-half | 200+2=202 | 11 | .0090/.0210/.6714/.2266/.0124/.0160 | .9888 | 793,468,928 /889,192,448 |

合計**506 image-equivalents／28 forwards**，first warmup兼196×768 finite token檢查，無額外forward。Joint shared／independent scorer重用features，NN計時合併在joint；不double-count encodes。ledger逐批在forward前記帳，[encode_ledger.json](../experiments/swat_p2_attempt2/results/encode_ledger.json)完整保留。各arm reference reconstruction約.00002s；arm時間為encode/render/pooling/cache的連續wall加其後NN，未含共用coldload。不要將子stage相加當完整processwall。

GPU stage含loader/render/score總7.550s、cold load1.598s；runner whole process7.908s；`time -v`包含interpreter啟動8.91s、exit0，maxRSS2,287,169,536 bytes。這次recovery授權沒有另設2GiB RAM hard cap；CPU strictload2,198,196,224 bytes及processpeak均透明列出，不回用先前data-only2GiB上限宣稱本次也符合。外部watchdog1200s未觸發；完整attempt-2目錄含archive／inputNPZ／featurecache約13,097,822 bytes，output約3,822,764 bytes。權重／data download0、VLM/API/LoRA/training0；原numeric wall2.178s本次重用不另算成再fit。

環境spark-3994／NVIDIA GB10、Python3.12.3、Torch2.13.0+cu130、CUDA13.0、OpenCLIP3.2.0、NumPy1.26.4、Pillow10.2.0，batch20／fp32／RGB[0,1]不採額外normalization。完整 [run.json](../experiments/swat_p2_attempt2/results/run.json) / [vision.json](../experiments/swat_p2_attempt2/results/vision.json) / stderr保存版本、loader與stage帳。No-network數值依offline環境與程式路徑／無fetch，未做封包監測，不能推斷host其他服務完全無流量。

## 驗證、限制與停止

執行前17項synthetic loader/renderer/scorer/numeric/metric/STOP測試通過；獨立review核對loader與vision diff只含loader/evidence、prior numeric SHA吻合。遠端執行前後lock、numeric與checkpoint SHA一致，runner在寫結果前重驗封存inputs。舊attempt-1/P1c/d原件、seal、marker與P2設計hash不變；raw／pair arrays／checkpoint／features／signal圖不進Git，只發布允許的aggregate結果與score/metadata。

**停止：不執行第三次重跑、調圖或新模型。** 這次固定case-control pilot未滿足封存品質／增量規則，應將目前joint tuple-memory切片暫停，交owner審核是否只保留成本工程觀察。任何後續完整SWaT或獨立資料集研究須另立問題與協定，不把本次結果變成確認性方法貢獻。PR #14維持Draft、不合併；PR #11 G0與Issue #9歷史不動。
