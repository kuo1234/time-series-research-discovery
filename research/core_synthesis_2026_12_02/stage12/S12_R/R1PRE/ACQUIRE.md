# v1 §2.3｜離線驗收與取得界線

**未執行任何網路取得。** 依 [v1](../../PREREG_S12_R1_MGH.md) §2.3，Owner 審查期間只准執行 `python3 -B test_acquire.py -v`。測試在暫存目錄自行生成 994 人假名冊與 WFDB/MAT 小樣，替換網路入口。命令列的核可旗標是防誤操作措施，不能代替實際授權。

## 待核可後的兩次分開執行

1. 研究端用 `acquire.py fetch-index <新目錄> --owner-approved`，固定 PhysioNet `challenge-2018/1.0.0/` 根目錄的 `SHA256SUMS.txt`、`RECORDS`，不會繼續取得訊號。已有兩檔可用 `index <目錄>` 離線解析。保留兩檔與 `expected.csv`、三者的 SHA、版本、執行者與時間，按授權提交推送，從遠端回讀鎖定 `expected.csv` 的 SHA。名冊的 `arousal` 欄只是官方 `training/<id>/<id>-arousal.mat` **預期雜湊**。不取更新壓縮包。若 `RECORDS` 僅列 `training/` 目錄，994 人從校驗清單抽出；若有逐筆名冊則要求完全一致。檔名、欄位或筆數不合即停查。
2. 完成前一步推送後，才可用 `acquire.py signals <上一步目錄> --owner-approved --expected-sha <遠端鎖定值> --out <工作目錄>`。再核清單、記錄與預期表，逐人僅允許 `training/trDD-DDDD/同ID.hea` 與 `.mat`；禁止重導、任意網址、其他路徑與大小寫任意的 `arousal`。以固定大小的區塊寫入個人暫存目錄並核 SHA；**每次只讀一人的 `val` 到記憶體**，不把整庫存到本機。正常結束或 Python 例外都由暫存管理器移除原檔。若斷電或 SIGKILL，先核對、清理這個工作目錄下未結束的暫存目錄與孤立輸出，保留失敗紀錄再復跑。

## 產物及限制

* 僅支援 SciPy `loadmat` 可讀的 `val[通道,時間]`、單檔 WFDB 16-bit、200 Hz、表頭唯一 `C3-M2`，按 gain(baseline)/unit 解碼，未指定 baseline 時取 ADC zero。保留表頭所列物理單位，不重採樣。以 `min(T,900000)` 先截斷；截斷內 `−32768`、非有限、缺通道或 T<600 依草案記錄排除，其他異常停止。尚未用真檔驗證格式。不得遇到未知格式就改導程或直接略過。
* `audit/<opaque>.json` 保留來源 ID、表頭及訊號 SHA、切點、轉換參數與結果。`inputs/<opaque>.npz` 僅有 `x,train_end`；成功後 `input_hashes.json` 為不透明 ID 到 NPZ SHA 的映射。每次續跑對照原名冊與已存 NPZ SHA。ID 為固定版本與來源 ID 的 SHA 前 24 位，僅供穩定索引，沒有匿名保證。原始對照表保存在取得端。
* 本工具只涵蓋清單與抽取。`input_hashes.json` **不是開跑許可**。未完成 1,120 DEV 與 559 子集之身分、訊號及血緣審查前不得計分。確認缺失、來源、分組、執行版本與分片後，交付各片訊號及 `{opaque:opaque}` JSON，取得端紀錄不交給計分程序。標註僅由主模型在鎖定提交推送後另行取得；本工具沒有下載標註的功能。
