# CONF2 執行偏差／工程紀錄

- 2026-12-04：遠端交付目錄原先沒有 `PREREG_CONFIRM.md`，會使 prereg SHA gate 無法解析。正式執行前將 commit `367ca68` 中 SHA-256 為 `e126d04a7ddf4643ecd9879d850b31645f3d9d08c9183f3e6a295b34557143fe` 的原文複製至 S2H 交付目錄；內容未修改。
- 2026-12-04：為使正式執行可稽核，在啟動前加入 FROZEN manifest 輸出，固定 prereg SHA、九個 base IDs、bootstrap seed 與 S2B/S2C source hashes，並保存 render-gate manifest/hash。這是 provenance／序列化補強；候選、seed/base 清單、統計方法與判準均未改。
- 正式 run 完成：5,103 forwards、243 個 batch 全部 finish，outer-LOBO 與 bootstrap 完成；沒有執行錯誤，也沒有研究定義偏差。
