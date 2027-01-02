# 重播順序

公開檢查在乾淨資料夾執行，先對照發布的外部 SHA-256，解壓至新目錄，核 `SHA256SUMS`，再執行包內驗收器。原機命令依 manifest 所列提交與私有收據重播。以下名稱皆為代稱；舊輸出唯讀，重播使用獨立空目錄，先驗父帳與來源版本。

```sh
sha256sum -c night22_results_v1.zip.sha256
unzip night22_results_v1.zip -d clean
(cd clean/night22_results_v1 && sha256sum -c SHA256SUMS)
python3 -IB clean/night22_results_v1/verify_public.py night22_results_v1.zip
```

## 原機

歷史與 CPU 工單沿 VP4 的 `run20.sh`，由原工作目錄指定工位及程式；下列 `cpu n` 代表該包裝。所有 CPU 工作關 CUDA，單工單執行緒；前向使用原 `gpu21.sh` 和裝置鎖。大寫代稱取自前序輸出 SHA-256。以下是步驟說明，不可在已封目錄重派。

```text
python3 -IB check.py prior
python3 -B -m unittest discover -v -p 'test_*.py'
cpu n preflight22.py n
cpu 1 freeze22.py INITIAL_COMMIT
cpu n joint22.py S0 n
cpu n history22.py n
cpu n grid22.py n
cpu n read22.py R22 n
cpu n payment22.py n
cpu n receive22.py probe PROBE n
gpu local22.py windows
cpu n window22.py WINDOWS n
cpu n receive22.py bank BANK n
cpu n read22.py S22 n ACCEPTED
cpu n seals22.py seal n
cpu n seals22.py open n S1
cpu 1 native22.py prepare S2
cpu 1 native22.py peers S2 WORK COUNT_A COUNT_B
cpu 1 native22.py local S2 WORK
cpu n native22.py ledger S2 WORK n
cpu n location22.py solve S2 n
cpu n location22.py verify S2 n LOCATION
cpu n alarm22.py S2 n
cpu n diagnose22.py S2 n
cpu 1 evidence22.py MODE S2 RETURN_TAG DIRECT_RECEIPT
cpu 1 assemble22.py S2 DRAFT
cpu 1 release22.py review DRAFT REVIEW TEST_RECEIPT
cpu 1 release22.py approve REVIEW REVIEW_DIGEST PUBLIC
python3 -IB pack_return.py night22 PUBLIC DIST
cpu 1 release22.py tamper DIST/night22_results_v1.zip
```

原機先核每檔影像輸入。公開副本用 `public22.py probe` 和 `public22.py bank`，原機以 `receive22.py` 驗收。`peer_maps22.py` 獨立執行原型。`fixture22.py → fixture_gate22.py → synthetic22.py → fixture_read22.py → fixture_score22.py` 建合成證據。`replica_controls22.py → controlcheck22.py` 封同批軸線及調整集控制。`direct22.py`、`return22.py` 做單向內網直傳；`evidence22.py` 的 MODE 分 maps、fixture、controls。副本不接觸私有名冊及真值。測試及故障收據與修正均留原機；曾獨立補核初次 LC1 和探針的收據讀權限，私有裁切曾因顯存不足在產出前停止，再以同配置重試。

S0 後的裝置補充由 `device22` 鎖定。RTX 3070 使用既有公開副本；原機保留 GB10 私有補畫、回繫、驗收與打包。`hold1_json` 與 `resume1_json` 記錄傳送程序的暫停和唯一一次恢復。擷取持續執行，完成收據先於恢復。額外的排程摘要第一次等候輸入結束時中斷，改用定長檔。傳送端等候回應逾時後在兩端獨立確認摘要一致，記入 `schedule_transfer2_confirm`。此記錄不改變實驗工單。
