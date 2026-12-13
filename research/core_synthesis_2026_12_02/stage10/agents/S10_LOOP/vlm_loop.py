"""S10-LOOP draft: VLM verdicts feed back into the Stage-1 normal memory.

草稿，尚未在真實資料上執行。只依賴 numpy；VLM 呼叫沿用 stage8 的 vLLM
(Qwen4-35B-A3B-FP8) 服務與 renderer，只改成「逐候選二選一＋token 機率」。

閉環（見 ../../PREREG_S10_LOOP_DRAFT.md）：
  Stage 1 分數 → 前段候選 → VLM 給 p(異常) →
  (主) 淨化：把 VLM 高信心判為異常的視窗移出參考庫 refs，且不讓它們參與
       PCW 的逐位置平均與 ZCA 擬合 → 全序列重算 Stage 1；
  (次) 強化：VLM 高信心判為正常、且通過新穎性閘門的視窗在 refs 中加權複製 →
       全序列重算；
  只在「VLM 沒看過的後段」評估。
Stage 1 的 refs 本來就是該序列的全部（或均勻抽樣）視窗，所以候選早已在記憶裡；
回饋能改的是「誰算參考」與「PCW 統計從誰估」。永遠不建立「異常記憶」
（2608.17775 顯示 defect memory 會失效）；淨化只是把它移出正常參考。
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

ANSWER_TOKENS = {"A": "anomalous", "B": "normal"}
SYSTEM_PROMPT_POINTWISE = (
    "You are checking one candidate interval of a univariate time series. "
    "You see the first part of the series with the candidate marked, a close-up "
    "of the candidate, and a close-up of the most similar earlier, "
    "non-overlapping window. "
    "Answer with a single letter: A if the candidate interval is anomalous, "
    "B if it is normal behaviour for this series."
)


def build_pointwise_request(model: str, user_content: list, max_tokens: int = 1,
                            top_logprobs: int = 5) -> dict:
    """OpenAI 相容（vLLM）請求：一個 token、temperature 0、回傳 top logprobs。"""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_POINTWISE},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }


def p_normal_from_top_logprobs(top_logprobs: Sequence[Mapping]) -> float | None:
    """從第一個生成 token 的 top_logprobs 取出 A/B 的機率，正規化成 p(B=正常)。

    兩個都不在 top-k 時回傳 None（記為 fallback，不進記憶、不融合）。
    token 比對忽略前後空白，大小寫須一致。
    """
    probs = {"A": 0.0, "B": 0.0}
    for entry in top_logprobs:
        tok = str(entry.get("token", "")).strip()
        if tok in probs:
            probs[tok] += math.exp(float(entry["logprob"]))
    total = probs["A"] + probs["B"]
    if total <= 0:
        return None
    return probs["B"] / total


def novelty_gate(cand_tokens: np.ndarray, memory_tokens: np.ndarray,
                 pool_nn_median: float) -> np.ndarray:
    """2608.17775 式新穎性閘門：只收「離現有記憶比典型更遠」的 patch。

    cand_tokens: (P, D)；memory_tokens: (M, D)；都已在 Stage 1 的幾何（如 PCW）中。
    回傳長度 P 的布林遮罩：最近鄰餘弦距離 > pool_nn_median。
    """
    c = cand_tokens / np.maximum(np.linalg.norm(cand_tokens, axis=1, keepdims=True), 1e-12)
    m = memory_tokens / np.maximum(np.linalg.norm(memory_tokens, axis=1, keepdims=True), 1e-12)
    nn = 1.0 - (c @ m.T).max(axis=1)
    return nn > pool_nn_median


def purge_refs(refs: np.ndarray, starts: np.ndarray,
               flagged: Sequence[tuple[int, int]], window: int = 240) -> np.ndarray:
    """淨化：移除與任一被判異常區間 [a, b) 重疊的參考視窗（refs 是 starts 的索引）。"""
    refs = np.asarray(refs, dtype=np.int64)
    keep = np.ones(len(refs), dtype=bool)
    for a, b in flagged:
        s0 = starts[refs]
        keep &= ~((s0 < b) & (s0 + window > a))
    return refs[keep]


def reinforce_refs(refs: np.ndarray, admitted: Sequence[int], copies: int = 2) -> np.ndarray:
    """強化：把通過閘門的正常視窗索引在 refs 中多放 copies 份（比例式讀出會受影響）。"""
    extra = np.repeat(np.asarray(admitted, dtype=np.int64), max(copies - 1, 0))
    return np.sort(np.concatenate([np.asarray(refs, dtype=np.int64), extra]))


def fit_mask_excluding(n_views: int, flagged_views: Sequence[int]) -> np.ndarray:
    """PCW 擬合用的視窗遮罩：被判異常的視窗不參與逐位置平均與 ZCA 共變異。"""
    m = np.ones(n_views, dtype=bool)
    m[np.asarray(list(flagged_views), dtype=np.int64)] = False
    return m


def flag_by_quantile(p: Mapping[str, float | None], q: float = 0.2) -> list[str]:
    """分位數門檻（owner 2026-12-13 選定）：取前段有效候選中 p 最高的 ceil(q × n) 個，至少 1 個。

    同分時依候選 ID 排序決定，結果可重現。None（fallback）不參與。
    """
    valid = sorted(((v, cid) for cid, v in p.items() if v is not None), key=lambda t: (-t[0], t[1]))
    if not valid:
        return []
    k = max(1, math.ceil(q * len(valid)))
    return sorted(cid for _, cid in valid[:k])


def crosses_cut(events: Sequence[tuple[int, int]], cut: int) -> bool:
    """任一事件 [a, b) 跨過切點（a < cut < b）就回傳 True；這種序列整條排除（owner 選定）。"""
    return any(a < cut < b for a, b in events)


def posthoc_best_option(gains: Mapping[str, float]) -> tuple[str, float]:
    """G0-a：每個刪除選項在後段同一告警預算下的召回增益，取事後最佳（只當上限診斷）。"""
    cid = max(sorted(gains), key=lambda k: gains[k])
    return cid, gains[cid]


def select_admissions(p_normal: Mapping[str, float | None], tau: float) -> list[str]:
    """高信心正常的候選 ID（p ≥ tau）。None（fallback）一律不收。"""
    return sorted(cid for cid, p in p_normal.items() if p is not None and p >= tau)


def temporal_split(T: int, frac: float = 0.5) -> tuple[slice, slice]:
    """前段給 VLM 看（建立回饋），後段只評估（VLM 沒看過）。"""
    cut = int(round(T * frac))
    return slice(0, cut), slice(cut, T)


def fuse_rank(stage1: np.ndarray, p_anom: np.ndarray, mask: np.ndarray, cut: int,
              weight: float = 0.5) -> np.ndarray:
    """L1 臂（v3，依 Dot 在 #114 的反例修正）：只改前段，後段保留 B0 原始分數。

    前段：以前段內百分位秩為底，遮罩內與 p_anom 等權融合，遮罩外乘 (1-weight)。
    後段 [cut:] 逐點不動，所以 L1 對後段是真正的負對照（搭配 posthalf_recall）。
    """
    out = stage1.astype(np.float64).copy()
    seg = out[:cut]
    order = seg.argsort(kind="stable")
    ranks = np.empty(cut)
    ranks[order] = np.arange(cut) / max(cut - 1, 1)
    m = np.asarray(mask[:cut], dtype=bool)
    fused = ranks * (1 - weight)
    fused[m] = (1 - weight) * ranks[m] + weight * np.asarray(p_anom[:cut])[m]
    out[:cut] = fused
    return out


def event_recall_at_budget(scores: np.ndarray, events: Sequence[tuple[int, int]],
                           budget: int, window: int = 240, nms: int = 120) -> float:
    """固定閱讀預算的唯一事件召回（與 S8 selector 同形：窗平均、stride 60、NMS 120）。

    注意 NMS 120 小於窗長 240，同一事件可能佔兩個預算格；這是沿用 S8 的設定。
    """
    T = len(scores)
    starts = list(range(0, max(T - window, 0) + 1, 60))
    if T >= window and starts[-1] != T - window:
        starts.append(T - window)
    win = np.array([scores[s:s + window].mean() for s in starts])
    picked: list[int] = []
    for i in np.argsort(-win, kind="stable"):
        s = starts[i]
        if all(abs(s - q) >= nms for q in picked):
            picked.append(s)
        if len(picked) >= budget:
            break
    if not events:
        return float("nan")
    hit = sum(any(s < e1 and s + window > e0 for s in picked) for e0, e1 in events)
    return hit / len(events)


def posthalf_recall(scores: np.ndarray, events: Sequence[tuple[int, int]], cut: int,
                    budget: int, **kw) -> float:
    """先切後段，再用同一選窗器：只在 scores[cut:] 上選窗，事件座標平移到後段。"""
    ev = [(a - cut, b - cut) for a, b in events if a >= cut]
    return event_recall_at_budget(scores[cut:], ev, budget, **kw)


ARMS = {
    "B0": "Stage 1（Phase 1 最終組合；若尚未完成則 PCW_x30）",
    "L1": "只在前段融合 p(異常)，後段保留 B0 原始分數（後段負對照）",
    "L2P": "主臂：前段候選中 p_anom 最高的 20%（flag_by_quantile）前段視窗移出 refs 與 PCW 擬合 → 全序列重算",
    "L2P_TOP": "零 VLM 對照：移出前段 Stage 1 最高分候選（同數量）",
    "L2P_RAND": "移出同數量、隨機挑的前段候選（排除「只是少了參考」）",
    "L2P_ORACLE": "只移出真正異常的前段候選（標籤知情上界，只報告）",
    "L2N": "次臂：p_normal 最高的 20% 且通過新穎性閘門的視窗在 refs 加權複製",
    "L2N_NOGATE": "同 L2N 但不做新穎性閘門（拆解用）",
}
