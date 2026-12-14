# P4-A5（1ea4495）

依 boniolp/MSAD 8141b94eb3d2b1811f81ffcf7bc8aa5dcbd6c204 的 ConvNet 與訓練程式重寫，未載入權重。上游首窗會重疊且整序列標準化；依 A5 改為右對齊非重疊窗，首段只用有效點做 z-normalization 後左補零，常數窗為零，四捨五入至 7 位。通道與三種子先平均 softmax。標籤、窗內 argmax、Avg3 同分照固定候選順序；票數相同照上游 Counter.most_common 取最早出現者。

採 reproducibility_guide/train_deep_models.sh 的 ConvNet-128 batch 256（非 CLI 預設 64），推論 128。Adam 1e-5、(.9,.98)、eps 1e-9。fit 原始窗數計 balanced CE，缺類權重 1。每 epoch 抽與 fit 窗數同量，組→序列→通道窗各均勻有放回。依上游 domain 以 family 分層，跨族組歸首族，組內不拆；各族 ceil(70%) 組訓練，其餘早停，固定 RNG [20261208,fold] 共用。驗證亂序後各批 top-1 等權，最佳 checkpoint；epoch index >3 才更新 patience 20，依原碼任何嚴格提升即重置，min_delta .001；100 epochs 或上游 70000 秒上限。

kuo 工作目錄下以 `code/stage7/agents/S7_P4_MSAD/run_msad.py` 執行；先在 synthetic/ 加 --synthetic（每 fit 一輪，五折三種子兩候選池，假 P2），再回工作目錄正式執行。CPU nice 15，訓練 6 threads，評估最多 5 workers。PT 自原始資料重算。per_series.csv、results.json 先輸出 MSAD/OE，inotify 等 P2_COMPLETE 後核對 OOF 收據再加入 P2+PT；跨 P2/P4 比較由決策端接手。MSAD+PT-Vote 等代表七候選池。oracle 只作描述。已曝光 DEV 獨立比較家族，未跨階段校正，不參加 EDB。

## GPU 全量重跑（取代上述 CPU 執行）

原 CPU PID 4081542 於 fold 1、第一種子 20261208 中途停止。切窗已在訓練迴圈外，沒有 DataLoader；6 執行緒合成 batch 256 熱身後，索引約 0.6 ms，ConvNet 訓練前後向及更新約 1 s、驗證前向約 0.28 s。主要成本是卷積訓練。停止後未讀原 run 的模型或評估輸出；在原目錄下獨立 gpu/ 從頭重算 PT、切窗與所有模型。

每次 fit 預載訓練與驗證張量，整個 epoch 的抽樣索引一次送上 GPU。兩候選池各五折三種子全部在 kuo 同一張 cuda:0 上訓練與推論；GPU 與 CPU 浮點差異只影響這個基準本身。保留原配方與早停。GPU 子程序依共用鎖占 slot 9、上限 0.05，啟動另留 0.10 給下游，守衛不足等待；每 epoch 檢查總比例與可用 RAM。訓練完釋放，官方評估仍用 CPU。
