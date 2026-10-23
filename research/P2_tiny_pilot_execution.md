# P2 唯一Tiny Pilot執行：checkpoint loader受阻

交付日2026-10-24。依 [owner review 5631529311](https://github.com/kuo1234/time-series-research-discovery/pull/14#pullrequestreview-5631529311) 與user授權使用`ssh kuo`，已實作、封存並啟動一次固定48-case runner。

**唯一terminal：`P2_PILOT_BLOCKED`**。這次停止於checkpoint載入，尚未進入第一個CLIP forward。沒有視覺排名／品質／加速／numeric dominance結論，不能把本次解讀為 `STOP_UNPROMISING` 或模型陰性結果。沒有刪marker、替換模型、重跑或放寬batch。

## 來源與執行封存

P2原manifest為`55b60158cc646a9d9b69f23ddbf01dcd9bb4292f9948b299ba09c4972d04a0e4`，原pair/scaler/splits/R32/Q20/48 cases完整不變。Local export前重驗P1c/d來源、memmap與舊artifact snapshot及P2全部封存input hashes；只匯出FIT101/LIT101與timestamp，未傳額外通道或逐點labels；封存manifest本身含既有case labels與event IDs。兩個pair arrays分別495000×2、449919×2，NPZ為5,264,722 bytes；含程式／manifest的傳輸包3,862,428 bytes，屬授權local→remote傳輸，不是新資料／模型下載。

執行前commit **`b7760ad`**，execution lock SHA-256 **`a3573e2b25dd666894efa462b4497688c467931a149b363b26f05bc9a86b1955`**，綁定runner、三個數值／視覺／metric modules、外部watchdog、設計、manifest與NPZ。鎖檔及NPZ在遠端解包後核對一致；run使用exclusive one-shot marker。新程式在 [`swat_p2_run.py`](../tools/swat_p2_run.py)，來源／輸入簽章在 [execution_lock.json](../experiments/swat_p2_run/execution_lock.json) / [input_export.json](../experiments/swat_p2_run/input_export.json)。

遠端隔離目錄：`/home/p76141495/codex-research/swat-p2-950bfed-20261024`。使用既有venv，不安裝／升級依賴、不改其他專案。Host spark-3994，NVIDIA GB10，Torch `2.13.0+cu130`、OpenCLIP `3.2.0`，CUDA preflight為可用、啟動前GPU utilization 0%。

既有cache `/home/p76141495/.cache/clip/ViT-B-16.pt` 為350,837,078 bytes，SHA-256 **`5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`**，啟動前與失敗後均一致；來源為既有OpenAI checkpoint，模型fetch=0、download bytes=0。官方source checkout亦核對`8ab8c16414eb2c1a861dfc3e76f458180035a879`，`src/`無本地改動。

## 實際順序與錯誤

1. hash驗證／exclusive marker成功；數值AR/ARX按同一48case完成正常fit、cal與case scoring。全部正負cases都從Attack_v0固定位置讀值，Normal_v1只供fit/cal。
2. 視覺runner核對checkpoint hash及CUDA；呼叫 `open_clip.create_model_and_transforms('ViT-B-16', pretrained=<固定local pt>, vision_cfg={'output_tokens':True})`。
3. checkpoint為TorchScript archive，OpenCLIP針對local path的generic load以`torch.load(weights_only=True)`讀取，Torch拒絕此組合：

```text
RuntimeError: Cannot use ``weights_only=True`` with TorchScript archives passed to ``torch.load``.
```

4. runner保存`failure.json`並退出1；one-shot marker保留，`output/private_features/`為空，沒有encode ledger／features／visual scores。模型尚未轉移到`.to(cuda)`，更沒有196-token shape check或warmup。實際**CLIP encodes=0、forward invocations=0**；計畫506／absolute800額度未消耗encoder操作，但一次性attempt已停止。

完整traceback與`/usr/bin/time -v`在 [execution.stderr.log](../experiments/swat_p2_run/results/execution.stderr.log)，failure和marker在 [results/](../experiments/swat_p2_run/results/)。缺少visual scores時，封存STOP不計算，不能用numeric已完成部分替代三臂比較。這是local-path loader/API compatibility問題，**沒有證據顯示checkpoint bytes損毀或GPU不可用**。

SSH外層回顯exit-code的字串曾受PowerShell escaping影響，因此不使用外層回顯判斷成功；以完整remote traceback、failure.json及`time -v Exit status:1`為準。執行本體確實只啟動一次。

## 已完成的部分numeric結果（不可擴張成完整pilot）

| 臂 | AUROC | AP（50% case-control prevalence） |
|---|---:|---:|
| AR | .401042 | .532444 |
| ARX | .428819 | .573466 |

只用normal fit選lag，ARX選ℓ=8。Case224點中前9點warm context，後215 residual RMS；沒有把lag0視為預報。Numeric total2.178s（含設計矩陣建立），lag selection .102s、final fit1.043s、scoring .005s；子stage不含所有總開銷，不能相加冒充total。48case完整score／cal scores、parameter/score hash與MSE在 [numeric.json](../experiments/swat_p2_run/results/numeric.json)，未丟棄弱或負結果。

這些數字僅描述部分基線，**不回答joint與I-full品質是否相近、joint是否省20%時間、是否被numeric全面支配**。三項判定均 `NOT_EVALUATED_INCOMPLETE_VISUAL_ARMS`，沒有部署precision/F1或純關係真值主張。

## 成本、限制與驗證

外部watchdog `timeout --signal=TERM --kill-after=5s 1200s` 約束整個process（包括numeric及cold load），比只約束GPU stage更保守；另有Python alarm，但不把它當native CUDA阻塞時的硬性保障。實際`time -v` wall **6.55s**，max RSS **1,664,229,376 bytes（1,587.13MiB）**，exit1，未觸發timeout。GPU allocated/reserved peak與成功GPU wall **未量測，保持null／NOT MEASURED，不能填0冒充遙測**。失敗目錄含輸入壓縮包／NPZ／程式／log共9,236,291 bytes（du口徑），output僅numeric.json7756 bytes與空feature目錄。

0 model fetch／evaluation network requests／VLM tokens／neural training／LoRA／signal圖；只有既有GPU／環境的read-only preflight與上述一次loader嘗試。Raw XLSX、pair NPZ、checkpoint與feature cache都不進Git。本輪輸出signature、failure與numeric aggregate，官方SWaT parity／再散布資格仍UNVERIFIED。

14項synthetic correctness／STOP boundary tests在執行前通過，沒有以real case scores做額外測試。獨立review在封存前指出並修正負case來源、外部timeout、ARX-vs-AR/事件duration報告欄位與STOP boundary測試；test coverage不等於實際loader兼容性。正式實際失敗保留，不因單元測試成功而改成PASS。

## 下一步的最小修復提案（未執行）

若owner核准修復這個**pre-forward loader阻擋**，可只針對既有hash-verified同款TorchScript checkpoint採相容loader（例如明文指定經審核的TorchScript讀取路徑），先封存新版runner及與本次attempt的lineage，再申請使用原48cases／506encode proposal。不得換checkpoint、renderer、scorer或數值參數；已保存numeric結果亦不事後挑最佳值。本輪沒有變更loader、刪marker或執行第二次attempt，也不把可能的修法稱已驗證可用。

PR #14維持Draft、不合併；P1c/d、舊P2 case-index、PR #11 `G0_PROTOCOL_INVALID`及Issue #9歷史保持原樣。
