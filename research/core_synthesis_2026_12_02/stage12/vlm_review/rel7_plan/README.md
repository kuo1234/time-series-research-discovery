# VLM REL7｜先判斷舊點能不能換

1. [REL6 審查與推導](REVIEW.md)　維持 O／CTX。分清 Schema、純視覺實得與未執行的聯合推論。
2. [平行實驗計畫](PLAN.md) · [工單](jobs.csv)　原機先做 CPU 回歸與容量，並行 GPU 合成與讀碼。通過前置門檻才送真題。
3. [接口、封存與交付清單](RETURN.md) · [回傳打包工具](pack_return.py)　即使停線，仍請回傳匿名 ZIP 與 SHA-256。

程式需要 Python 3.10 以上，只用標準庫。獨立核對使用 [REL6 原封包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vlm-rel6-c5487e29)。以下命令從本目錄執行。

```bash
sha256sum -c SHA256SUMS
python3 -IB audit6.py /path/to/vlm_rel6_review_v1.zip > /tmp/rel6-verified.txt
diff -u verified.txt /tmp/rel6-verified.txt
python3 -B -m unittest -v
python3 -B gate7.py
```

[audit6.py](audit6.py) 只驗公開數字。[legal.py](legal.py) 沿用原 LC1 幾何。[gate7.py](gate7.py) 和 [synthetic7.py](synthetic7.py) 是盲交換與隔離合成驗收原型。未附私有資料、求解器、渲染器或模型服務。所有新實驗均由原機處理。審查中的舊版連結可在 [PR #129](https://github.com/kuo1234/time-series-research-discovery/pull/129) 分支開啟。
