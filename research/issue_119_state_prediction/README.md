# #119　比較 B0–B5 時序異常分數

[研究設計與彙總討論](https://github.com/kuo1234/time-series-research-discovery/issues/119)

用同一組特徵和固定擬合前綴，比較全域、滾動、群內統計、當前觀測選庫（B3）、上一步預測選庫加轉移驚訝度（B4）與停留時間（B5）。[model.py](model.py) 含只改選庫、只加轉移項、純轉移表與打亂訓練順序等對照。

## CPU 重跑

在此分支的乾淨 checkout 根目錄使用 Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、pandas 2.2.3、scikit-learn 1.8.0，保留 assert。只跑單元測試時不需要資料集。

```bash
D=research/issue_119_state_prediction
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s "$D" -p test_state.py -v
```

已有相同輸入時可跳過下載。第一輪輸出到 out119，第二輪的選用參數用來核對第一輪的預測雜湊與結果表。請把原始資料、逐筆輸出及雜湊保留在本機。

```bash
mkdir -p raw
curl -fLsS --retry 2 https://www.thedatum.org/datasets/TSB-AD-U.zip -o raw/TSB-AD-U.zip
python "$D/daycsv.py"
nice -n 10 bash "$D/replay.sh" out119
nice -n 10 bash "$D/replay.sh" repeat119 out119
```

腳本先產生分數，再核對雜湊並讀取標籤。模型不取用工件 ID 或故障欄位。合成情境與既有動作向量的事後交換各自獨立，不當作實體設備故障。按測試集算的等誤報門檻只用於診斷。跨平台浮點或封裝差異可能影響逐位元組比對。

- [TSB-AD-U](https://github.com/TheDatumOrg/TSB-AD/tree/main/Datasets) 僅依已曝光 P5 DEV 名單評估。
- Martín-Fraile, J. V., Basurto, N., Sierra-García, J. E., & Herrero, Á. (2026). [DAYPSCI v1](https://doi.org/10.71486/2drf-1g53), Universidad de Burgos. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。下載器只讀公開壓縮檔的事件 CSV 並核對 CRC。若伺服器不支援 HTTP Range，可將 v1 的事件 CSV 放入 raw/day/。
