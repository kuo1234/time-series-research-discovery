"""S9-FPS draft: fixed (content-free) positional subspace for PCW-style token geometry.

草稿，尚未在真實資料上執行。只依賴 numpy；GPU 編碼與計分沿用
stage4/harness/s4_vit4ts.py 的 encode()／fit_zca()／score_memory_geometry()。

想法（見 ../../PREREG_S9_FPS_DRAFT.md）：
PCW 的「每位置置中」用的是每條序列自己的位置平均 token。序列裡事件越多，
這個平均就越被事件內容汙染。這裡改用「無內容」渲染（只有座標框的空白圖、各高度的
水平線）估計 CLIP P token 的位置成分，序列無關、不看任何資料，再投影移除。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

W, SIDE = 240, 15          # 與 s4_vit4ts.py 相同
POSITIONS = SIDE * SIDE    # 225 個 P token
DEFAULT_HEIGHTS = tuple(np.round(np.linspace(0.05, 0.95, 19), 2))
VAR_TARGET = 0.90          # 事前固定：選 s 的累積變異門檻（只用無內容影像）
S_SENSITIVITY = (4, 8, 16, 32)  # 只報告，不參與選擇


def render_content_free(marker_size: float = 0.1,
                        heights=DEFAULT_HEIGHTS,
                        include_blank: bool = True) -> tuple[np.ndarray, list[str]]:
    """以與 render_views 相同的繪圖參數渲染無內容視圖。

    回傳 (N, 3, W, W) float32 與每張圖的標籤。水平線 z=h 直接繪製，不經
    preprocess（常數序列的 min-max 正規化未定義）。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = (["blank"] if include_blank else []) + [f"h={h:.2f}" for h in heights]
    views = np.empty((len(labels), 3, W, W), dtype=np.float32)
    fig = plt.figure(figsize=(W / 100, W / 100), dpi=100)
    ax = plt.gca()
    try:
        for i, lab in enumerate(labels):
            ax.clear()
            if lab != "blank":
                h = float(lab[2:])
                ax.plot(np.arange(W, dtype=np.float64), np.full(W, h),
                        linestyle="-", linewidth=1, marker="*",
                        markersize=float(marker_size), color="black")
            ax.set_xlim((0, W - 1))
            ax.set_ylim((0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            fig.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
            ax.margins(0, 0)
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
            views[i] = np.moveaxis(rgba[..., :3], -1, 0).astype(np.float32) / 255.0
    finally:
        plt.close(fig)
    return views, labels


def positional_template(cf_tokens: np.ndarray) -> np.ndarray:
    """無內容影像的每位置平均 token（225×D），再減去跨位置平均。

    減去跨位置平均後只剩「隨位置而變」的部分；全域偏移交給後續 ZCA 處理。
    """
    cf = np.asarray(cf_tokens, dtype=np.float64)
    if cf.ndim != 3 or cf.shape[1] != POSITIONS:
        raise ValueError(f"expected (N, {POSITIONS}, D), got {cf.shape}")
    per_pos = cf.mean(axis=0)
    return per_pos - per_pos.mean(axis=0, keepdims=True)


def positional_basis(cf_tokens: np.ndarray, var_target: float = VAR_TARGET,
                     s: int | None = None) -> tuple[np.ndarray, dict]:
    """位置子空間：只對「跨圖共享的位置模板」做 SVD。

    v1 草稿把每張圖去均值後的 token 全部堆疊再做 SVD；那個 XᵀX 對每張圖
    內部的 patch 位置打亂不變，估到的是 token 變異方向，不是位置成分
    （Astra 審查 #113 第 3 點）。這裡改為：先跨圖平均出 225×D 的位置模板
    （位置綁定），只對模板做 SVD；各線高的殘差另外報告、不進基底。
    """
    cf = np.asarray(cf_tokens, dtype=np.float64)
    template = positional_template(cf)                    # (225, D)
    if not np.isfinite(template).all() or not np.any(np.ptp(template, axis=0)):
        raise ValueError("zero or invalid shared template energy")
    _, sing, vt = np.linalg.svd(template, full_matrices=False)
    energy = sing ** 2
    cum = np.cumsum(energy) / energy.sum()
    if s is None:
        s = int(np.searchsorted(cum, var_target) + 1)
    basis = vt[:s].T                                      # (D, s)，正交
    resid = cf - cf.mean(axis=1, keepdims=True) - template[None]
    resid_rows = resid.reshape(-1, cf.shape[-1])
    resid_total = float((resid_rows ** 2).sum())
    resid_in_basis = float(((resid_rows @ basis) ** 2).sum())
    stats = {
        "s": s,
        "var_target": var_target,
        "rule": "probe rule on shared template energy; not a positional-signal share",
        "template_energy_removed": float(cum[s - 1]),
        "template_cum_first32": cum[:32].round(4).tolist(),
        "height_residual_energy_removed": resid_in_basis / resid_total if resid_total > 0 else float("nan"),
        "template_to_residual_energy": float((template ** 2).sum() * cf.shape[0]) / resid_total
        if resid_total > 0 else float("nan"),
        "n_images": int(cf.shape[0]),
    }
    return basis, stats


def random_basis(dim: int, s: int, seed: int = 202712130902) -> np.ndarray:
    """同秩隨機正交基底，排除「只是降掉 s 維」的解釋。"""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dim, s)))
    return q[:, :s]


def project_out(tokens: np.ndarray, basis: np.ndarray, path: Path | None = None,
                batch_views: int = 16) -> np.ndarray:
    """對每個 token 套用 (I - B Bᵀ)；可串流寫入 memmap。"""
    n, positions, dim = tokens.shape
    B = np.asarray(basis, dtype=np.float64)
    if B.shape[0] != dim:
        raise ValueError("basis dimension mismatch")
    out = (np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=tokens.shape)
           if path is not None else np.empty(tokens.shape, dtype=np.float32))
    for i in range(0, n, batch_views):
        j = min(n, i + batch_views)
        blk = np.asarray(tokens[i:j], dtype=np.float64).reshape(-1, dim)
        blk = blk - (blk @ B) @ B.T
        out[i:j] = blk.reshape(j - i, positions, dim).astype(np.float32)
    if isinstance(out, np.memmap):
        out.flush()
    return out


def subtract_template(tokens: np.ndarray, template: np.ndarray,
                      path: Path | None = None, batch_views: int = 16) -> np.ndarray:
    """FT 臂：減去固定的無內容位置模板（PCW 每位置置中的序列無關版本）。"""
    n, positions, dim = tokens.shape
    t = np.asarray(template, dtype=np.float32)
    out = (np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=tokens.shape)
           if path is not None else np.empty(tokens.shape, dtype=np.float32))
    for i in range(0, n, batch_views):
        j = min(n, i + batch_views)
        out[i:j] = np.asarray(tokens[i:j], dtype=np.float32) - t[None]
    if isinstance(out, np.memmap):
        out.flush()
    return out


def contamination_diagnostics(tokens: np.ndarray, template: np.ndarray,
                              basis: np.ndarray) -> dict:
    """只報告的機制診斷（不參與任何判定）。

    - pos_share_in_basis：序列自己的位置平均有多少落在固定子空間內。
    - template_cos：序列位置平均與無內容模板的平均餘弦。
    事件多的序列若 pos_share_in_basis 偏低，表示其位置平均含較多非位置成分，
    支持「PCW 的位置平均被事件汙染」的機制假說。
    """
    tok = np.asarray(tokens, dtype=np.float64)
    pm = tok.mean(axis=0)
    pm = pm - pm.mean(axis=0, keepdims=True)
    proj = (pm @ basis) @ basis.T
    total = float((pm ** 2).sum())
    share = float((proj ** 2).sum() / total) if total > 0 else float("nan")
    num = (pm * template).sum(axis=1)
    den = np.linalg.norm(pm, axis=1) * np.linalg.norm(template, axis=1)
    cos = float(np.nanmean(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)))
    return {"pos_share_in_basis": share, "template_cos": cos}


ARMS = {
    # 名稱: (前處理步驟, 說明)；全部之後接 fit_zca(shrinkage=0.1) 與 x30 讀出。
    # 2×2「逐位置置中 × 固定投影」＋同秩隨機投影對照（Astra 審查 #113 第 2 點）
    "ZCA_only_x30": ("none", "不置中、不投影，只做 ZCA"),
    "B0_PCW_x30": ("center_positions", "現行 PCW：每序列每位置置中"),
    "FP_x30": ("project_out", "固定位置子空間投影"),
    "FPPC_x30": ("project_out+center_positions", "投影後再每序列置中"),
    "FPRAND_x30": ("project_out(random_basis)", "同秩隨機投影對照"),
    "FT_x30": ("subtract_template", "減固定模板，只報告"),
}
