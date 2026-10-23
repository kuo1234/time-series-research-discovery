# Attempt-2：一次前向推論前技術恢復

日期2026-10-24，依owner [review 5631742619](https://github.com/kuo1234/time-series-research-discovery/pull/14#pullrequestreview-5631742619) 授權。原attempt-1 `P2_PILOT_BLOCKED`、marker、lock、partial numeric全部不改。這是pre-forward technical recovery exception，不是看到視覺分數後重調研究。

唯一loader路徑：驗證350,837,078-byte／SHA `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f` → `torch.jit.load(map_location='cpu')` → state_dict → 只移除OpenCLIP 3.2.0已記載的input_resolution/context_length/vocab_size metadata → 同版`create_model('ViT-B-16',pretrained=None,vision_cfg={'output_tokens':True})` → strict=True，逐key shape／finite驗證。沒有weights_only=False、global patch、換依賴／權重、下載或轉換檔進Git。

CPU strict-load preflight已在獨立attempt-2目錄執行一次，0forward，成功證據在 `experiments/swat_p2_attempt2/cpu_preflight/`。Registry URL包含相同官方SHA；實際visual MLP activation為GELU，維持原架構default，不設force_quick_gelu。OpenAI metadata的quick_gelu=True與實際config不一致是已知兼容性警告；installed factory只警告、不自動改config。因此本研究是**原pinned release／installed default GELU path**，不宣稱與原始OpenAI QuickGELU模型數值等價。CPU證據保存factory/model來源hash、key數與dtype；strict缺key／unexpected key均0、float32 destination。

新runner與vision module使用獨立檔名；視覺科學邏輯與attempt-1逐字相同，唯一實質替換為上述loader與其evidence欄位。run module重用原numeric.json的SHA驗證內容，不重新fit或挑baseline，保持AR/ARX .401042/.428819 AUROC與 .532444/.573466 AP是已存在部分基線。

attempt-2仍使用P2 manifest `55b60158cc646a9d9b69f23ddbf01dcd9bb4292f9948b299ba09c4972d04a0e4`、48cases、原pair/scaler/R32/Q20／renderer／scorer／metrics／STOP，batch20，fp32、RGB/255、同GELU。planned506 encodes（500正式＋6warmup，firstwarmup兼196×768 tokencheck）、absolute800、外部1200s watchdog，0VLM/API/training/new downloads。新exclusive marker與execution lock不覆寫舊run；GPU結果一旦存在，不得以negative再要求第三次blind retry。

成功完成後分別報quality、cost、numeric增量與strict STOP；terminal只選 `P2_RECOVERY_BLOCKED` / `P2_RECOVERY_EXECUTED_RESULT_REVIEW` / `P2_RECOVERY_STOP_UNPROMISING`。本檔先於任何case score封存，結果另檔，不回填或改科學設定。
