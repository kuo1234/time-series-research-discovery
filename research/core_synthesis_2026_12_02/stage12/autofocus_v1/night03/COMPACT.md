# Night03 compact 對照計畫

1. 在有 PyTorch、NumPy 的 Python 3.10+ 環境執行 `python -IB test_compact.py`。CPU 假模型測兩種 token 排列、遮罩邊界、重複查詢與跨批計數、空查詢，以及正常與例外路徑的 hook 清理。無須權重或 GPU。
2. 實測沿用 `../night02/run.py` 已載入的 `ViT-B-16-plus-240`（FP32、`eval()`、`net.visual.output_tokens = True`，CUDA matmul 與 cuDNN 的 `allow_tf32` 都設為 `False`）。直接傳入原本的 `paper`、`images` 和 `ask`，不重畫、不另載模型。先跑 compact，再於同一個 `net` 建立 `stream.Features`，逐筆比較 `PIX/L4/L8/L12` 的最大絕對差及兩個計數。PIX 應完全一致；記錄各層差異，勿只比平均值。

```python
import compact

fast = compact.Features(net, paper)
try:
    rows = fast.response(images, ask)
finally:
    fast.close()
```

每批最多 10 個查詢，只做一次 `encode_image`。`views` 累計各批相異原圖數，`masked` 累計遮罩數，`ask=[]` 不做前向。L4/L8 去 CLS、L12 直接取 patch tokens；沿用原本的正規化、目標欄及 top-3 平均，不跑末層重播、context、OFF 或 EDGE。

compact 只在前向期間註冊自己的 hook，離開即移除，`close()` 可重複呼叫。不要並行共用同一個模型。原版 stream 的 hook 會常駐，若先建立 stream，後續 compact 前向也會觸發那些 hook，影響計時和記憶體；compact 不會替別人移除 hook。
