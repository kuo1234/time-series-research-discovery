# NIGHT26｜全量 870 檔的排名瓶頸與候選供給

**請原機依此版預封後執行。** 以 TSB-AD-U **All870 原生 NONE、rank 1 原窗、opt 250 的檔均 VUS-PR 嚴格大於 0.710000** 為第一目標。同時驗 AP、Standard-F1、單點與長事件逐件保護，分開評估排名、實際警報和精確位置。本版無新研究成績。所有舊面板都已曝光，只能作開發研究。部署、VLM 和論文維持原狀。

## 從哪裡開始

|順序|原機工作|讀這份文件|原型|
|---|---|---|---|
|0|回歸 AE、凍結輸入、舊排名、警報與 O，決定哪些收據可沿用|[執行與排名](PLAN.md) 第 1 節、[依賴表](jobs.csv)|[visual26.py](visual26.py)|
|並行 H26、C26|隔離端分解 135 個長檔、六種事件長度與 4 種可修復錯誤|[反事實規約](DIAGNOSTICS.md)|[long26.py](long26.py)、[eval26.py](eval26.py)|
|並行 R26|只用同檔既有影像曲線，挑戰 W_RX 和 0.71|[執行與排名](PLAN.md) 第 2–4 節|[visual26.py](visual26.py)|
|並行 D26|等名額去重、第二峰、原點保護、框外機會|[定位與影像](LOCATION.md) 第 1–3 節|[regions26.py](regions26.py)|
|並行 G26S，通過才 G26F|小規模合成把關，再重畫固定的少量區域，測試候選缺口|[定位與影像](LOCATION.md) 第 4–5 節|[zoom26.py](zoom26.py)|
|E26、E26G、Z26|統計重抽、六榜六格、失敗歸因、匿名交付及回下載|[驗收及回傳](RETURN.md)|[eval26.py](eval26.py)、[pack26.py](pack26.py)|

先交 **P26/B26** 的基準與可用性，再交 CPU 結論。GPU 有衝突可排隊，未過啟動條件則停止該線，照交失敗表。不得等看過 C26 的答案才改 R26、挑 GPU 檔案或重選候選。原機可按資源拆批，工單代號、公式、樣本與摘要須一致。**完成後請打包 night26_results_v1.zip 及 night26_results_v1.zip.sha256，另發不可覆寫的 Pre-release，回下載雙驗後在 PR #128 貼連結。**

## 這輪起點已更新

- 依 [AE 原機回報](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8214660328) 與 [預封規約](https://github.com/kuo1234/time-series-research-discovery/blob/568945c593aeb652f0497a6b6c9651539de98707/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night25/wide_support.md)，W_RX 已有原生 0.705250／0.596285／0.636575，Full822 0.704580，U350 0.715680。前一份審查的推算已得到原機重播。只以 W_RX 為本輪主對照，J14 為歷史基線。W_RX 相對 HALF_SET 與 W_SHIFT 的來源區間仍跨零。相對 J14 的 250 與全相異差中差有 +0.030584，其中首段 +0.029300。對 W_SPLIT 在 250 優勢 +0.027541，全相異反低 0.005025，必須檢查同分。
- [主包](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8212961302) All_longfile 135 檔的 J14／HALF_SET 為 0.350158／0.418275。它與只有長事件的 345 檔是不同分組。Full822 的 Length50000 只有 125 檔。原機須先重建這兩份名冊，再報 W_RX 實測子群。禁止把 HALF_SET 子群值直接當成 W_RX。
- W_RX 在先早 floor 1% 對 J14 的單點 +71／−10、其他短件 +10／−0、長件 +4／−0，仍有 12 件長覆蓋下降，重切警報四格任一毛失 461 檔。[AD](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8214028598) 只換榜也會掉長件。此輪不再調峰交換、整框降分或為取樣人工製造大同分群。
- [AE 容量補查](https://github.com/kuo1234/time-series-research-discovery/blob/568945c593aeb652f0497a6b6c9651539de98707/research/core_synthesis_2026_12_02/stage12/autofocus_v1/night25/ae_capacity.md) 顯示保原單點及長件時，1% 前榜在全軸可新增 4,278 件，四榜聯集只可新增 219 件。即使選擇完美，去重仍受候選池限制。要把未產生候選、名額不足、選錯和警報退化分開。

## 原機接線

建議 Python 3.12、NumPy 1.26.4，隔離評估沿 TSB_AD 1.5 與舊原生模組摘要。以下命令在解壓後的 night26_plan 內執行。單元檢查只用手寫陣列及臨時封包。雲端沒有跑 NIGHT26 資料實驗。原機負責全部研究計算、私有載入與序列製圖、權重及模型、S0–S2、評分器、平行排程、統計與匿名驗收器。

```bash
sha256sum -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -B -m unittest -v test_contract26 test_pack26
```

下列為接線示例，陣列由原機私有讀取器按清單傳入。不得在盲端讀入 eval26 或 long26。

```python
import visual26 as v
import regions26 as d
import zoom26 as g

w_rx, supported = v.route(half_set, rx, xa960)
for name, scores in v.rankings(w_rx, xa960, rx, rms, morph):
    seal_blind(name, scores)            # 原機保存原軸、精度及摘要
for name, scores in v.summit_controls(w_rx, res, half_wide, xa960).items():
    seal_blind(name, scores)
tracks = (j14, rx, rms, morph)
for code in ("floor", "ceil", "late_floor", "late_ceil", "half", "double"):
    for name, (points, payments) in d.candidates(tracks, w_rx, code):
        seal_list(code, name, points, payments)
u = d.pool(tracks)
centers = g.anchors(w_rx, rx, rms, morph, u, bi_parent_mask)
```

S2 通過後在隔離程序按下例計算。完整網格、負對照和輸出欄位依各規約。score_fn 是固定同一真值、原窗及正規化的原機評估回呼。排序變動必須重新評分，不能只用更換點數估計 VUS-PR。

```python
from long26 import bands
from eval26 import factorial, by_length, capacity
rows, counts = bands(w_rx, labels)
for band in (None, *range(6)):
    values, contributions = factorial(w_rx, labels, score_fn, band=band)
    write_cf(band, values, contributions)
joint_values, band_phi = by_length(w_rx, labels, score_fn)
write_band_game(joint_values, band_phi)  # 64 列，第 i 位對應由短至長的第 i 箱
for level in ("AE", "all", "coverage"):
    write_capacity(level, capacity(labels, j14_floor_mask, u, level))
```

每份正式收據必須含原分與實際送入評估器之分數摘要、版本、窗、名冊、盲端規約及回退原因。封包程式只驗交付結構和部分守恆，不能替代原機科學核對。分支資料夾及同版計畫 ZIP 只包含規約與參考函式，沒有原始序列、私有偵測器或個案答案。
