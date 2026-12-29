# REL6　單雙列辨讀、歷史 JSON 配對與合法候選

上一輪數字與診斷見 REVIEW.md。本輪依 PLAN.md、COMMON.md 和 RETURN.md 執行，若與舊建議不同以本輪預封規約為準。先用 [export_lc1.py](export_lc1.py) 互驗共同候選。

[PR #129](https://github.com/kuo1234/time-series-research-discovery/pull/129) · [兩包複審](REVIEW.md) · [平行實驗規約](PLAN.md) · [共同候選](COMMON.md) · [工單與推論上限](jobs.csv) · [驗收與回傳](RETURN.md)

**請原機執行。** 先鎖定版本、名冊、預算及停線。三組可並行，無須等待 ViT 排名結果。

1. CPU 以 LC1 檢查完整池到固定兩槽、固定換出點的損失。沒有跨線快取先做歷史 K＋E、答卷和長件壓力面板對帳。
2. GPU 新合成題 R0–R3，分離同圖干擾、輸出欄數和高度，再做無提示曲線反事實。A、C 不得合併過關。
3. 歷史 H 先做原答卷重播，另以同圖同提示 OFF、ON、OFF_REPEAT 重新推論。選配 REL5 T0 同圖兩臂。原 H、REL5 停線結論保留。

只有共同池可達且技術、反事實都通過才開新聯合真題。結果以 vlm_rel6_review_v1.zip 和外部 .sha256 交本 PR。原機保留私有資料與程式。

- [schema6.py](schema6.py) 固定欄位、舊 H 結構、排程、物理位置及配對檢查。[history6.py](history6.py) 歷史答卷成對稽核。
- [legal.py](legal.py) 與 #128 同版的共用幾何。測例見 test_legal.py、test_schema6.py、test_history.py。
- [check.py](check.py) 與 [上次輸出](verified.txt) 重現上次三包公開彙總的核對。[pack_return.py](pack_return.py) 供新回傳封包使用。
