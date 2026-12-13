#!/usr/bin/env python3
"""S7 結果讀取與決策工具（P2／P3／P4 判定重新核對＋EDB 選擇表）。

依據（全部以預登記文字為準；不 import 各階段的 classify 函式，以便獨立核對）：
- PREREG_S7_P2.md §4、S7-P2-A3 第 2 點（harm-first、fail-closed）、2026-12-14 只報告修正案；
- PREREG_S7_P3.md §3（兩臂 Holm 家族、harm-first）、2026-12-14 只報告修正案；
- PREREG_S7_P4.md §3、P4-A1（主張範圍）、P4-A2／A3（PT：獨立比較、不進 EDB）、P4-A4（只報告）；
- PREREG_S7_EDB.md A6、A7、A8、A9（選擇順序 STOP → P3-RANK → P3-PATH → P4-ROUTE → P2
  → P1 → BLOCKED；條件 (a)–(d)；INCART 缺資料時為 NOT_MET_UNAVAILABLE）。
- STAGE7_LOG.md 2026-12-14 00:50 P2 結果前審查：P1／B0 逐序列 VUS 要與 Phase 1 OOF 逐條比對；
  揭露 P2 閘門不含 P5 EGR 的 novelty8。

只讀本機檔案，不連線；只寫 --json-out／--md-out 指定的位置。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

STRATA = ("UCR", "TSB-MULTI", "TSB-SINGLE")
P3_ARMS = ("P3-RANK", "P3-PATH")  # 事前固定順序（A7），不依點估計挑選
BOOTSTRAPS = 10_000
BOOTSTRAP_SEEDS = {"P2": 202712110701, "P3": 202712111501, "P4": 202712132101, "PT": 202712132345}
ALPHA = 0.05
TRAINING_SEEDS = [20261208, 20261209, 20261210]
TOL = 1e-9             # 重算 bootstrap 的容許差
PHASE1_TOL = 1e-9      # 與 Phase 1 OOF 逐序列比對的容許差（審查要求）
METRIC_TOL = 1e-12     # 跨階段結果檔逐 ID 指標比對的容許差
CONCENTRATION_MIN = 0.01   # 拿掉 OPPORTUNITY 後點估計 < +.01 → GAIN_CONCENTRATED_SINGLE_FAMILY
HELD_OUT_FAMILY = "OPPORTUNITY"
EXPECTED_HELD_OUT_N = 27
SCHEMAS = {
    "P2": "s7-p2-oof-evaluation-v1",
    "P3": "s7-p3-oof-evaluation-v1",
    "P4": "s7-p4-oof-evaluation-v1",
    "PHASE1": "s7-a4-phase1-result-v1",
    "HEADROOM": "s7-p4-routing-headroom-v1",
}
NOVELTY8_DISCLOSURE = (
    "揭露：P2 的閘門不含 P5 EGR 的 novelty8 輸入（各專家逐欄的 y 平均與最大值）；P2 是「P5 EGR 架構、不含 novelty8」，"
    "不能與 P5 的 +.100 直接比較；P3、P4 建在同一 P2 架構上，P3 − P2、P4 − P2 仍是同架構比較"
    "（STAGE7_LOG.md 2026-12-14 00:50 審查，agents/S7_AUDIT/P2_PRE_RESULT_AUDIT.md）"
)
GATE_NAMES = {
    "P3-RANK": ("P1", "B0", "APP"),
    "P2": ("P1", "B0", "APP"),
    "gate-only": ("P1", "B0"),
    "P3-PATH": ("P1", "B0", "local", "contextual", "entropy"),
    "P4-ROUTE": ("B0", "R1a", "R1b-x30", "R1b-k3", "R2", "B0__T7_k3", "APP"),
    "P4-SERIES": ("B0", "R1a", "R1b-x30", "R1b-k3", "R2", "B0__T7_k3", "APP"),
    "P4-ROUTE+PT": ("B0", "R1a", "R1b-x30", "R1b-k3", "R2", "B0__T7_k3", "PT", "APP"),
}

MET = "MET"
NOT_MET = "NOT_MET"
UNAVAILABLE = "NOT_MET_UNAVAILABLE"
ERROR = "ERROR"      # 缺欄、NaN、不一致 → 選擇表第 0 列（停止）
MISSING = "MISSING"  # 結果檔沒有提供 → 選擇表第 0 列（停止）
SENS_UNAVAILABLE = "SENSITIVITY_UNAVAILABLE"
CONCENTRATED = "GAIN_CONCENTRATED_SINGLE_FAMILY"

HERE = Path(__file__).resolve()
CORE = HERE.parents[3]  # research/core_synthesis_2026_12_02
DEFAULT_PHASE1 = HERE.parents[1] / "S7_RUN/phase1_formal/s7_a4_result.json"
DEFAULT_MANIFEST = CORE / "stage4/data_manifests/dev_series_v1.csv"
DEFAULT_HEADROOM = HERE.parents[1] / "S7_P4/ROUTING_HEADROOM_ANALYSIS.json"


class DecideError(ValueError):
    """輸入不合法；呼叫端記成 ERROR 並導向停止。"""


class Issues:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, level: str, where: str, message: str) -> None:
        self.items.append({"level": level, "where": where, "message": message})

    def error(self, where: str, message: str) -> None:
        self.add("ERROR", where, message)

    def warn(self, where: str, message: str) -> None:
        self.add("WARN", where, message)

    def info(self, where: str, message: str) -> None:
        self.add("INFO", where, message)

    @property
    def errors(self) -> list[dict]:
        return [item for item in self.items if item["level"] == "ERROR"]


# ---------------------------------------------------------------------------
# 基本讀取與驗證
# ---------------------------------------------------------------------------
def load_json(path: Path) -> Any:
    # json 模組預設接受 NaN／Infinity；之後由 finite() 逐欄攔下。
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or value is None:
        raise DecideError(f"{where}: 缺值或型別錯誤（{value!r}）")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise DecideError(f"{where}: 不是數值（{value!r}）") from exc
    if not math.isfinite(out):
        raise DecideError(f"{where}: 非有限值（{value!r}）")
    return out


def positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or value is None:
        raise DecideError(f"{where}: 缺少計數")
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise DecideError(f"{where}: 計數不是整數（{value!r}）") from exc
    if out != value or out <= 0:
        raise DecideError(f"{where}: 計數必須是正整數（{value!r}）")
    return out


def get(obj: Any, key: str, where: str) -> Any:
    if not isinstance(obj, Mapping):
        raise DecideError(f"{where}: 不是物件，無法讀 {key!r}")
    if key not in obj:
        raise DecideError(f"{where}: 缺欄 {key!r}")
    return obj[key]


def read_summary(obj: Any, where: str, expected_seed: int | None, issues: Issues) -> dict:
    """讀 {delta, ci95_low, ci95_high, n_series, n_groups}（fail-closed）。"""
    if not isinstance(obj, Mapping):
        raise DecideError(f"{where}: 摘要缺失")
    out = {
        "delta": finite(get(obj, "delta", where), f"{where}.delta"),
        "lo": finite(get(obj, "ci95_low", where), f"{where}.ci95_low"),
        "hi": finite(get(obj, "ci95_high", where), f"{where}.ci95_high"),
        "n_series": positive_int(get(obj, "n_series", where), f"{where}.n_series"),
        "n_groups": positive_int(get(obj, "n_groups", where), f"{where}.n_groups"),
    }
    if out["lo"] > out["hi"]:
        raise DecideError(f"{where}: CI 下界 > 上界")
    if out["n_groups"] > out["n_series"]:
        raise DecideError(f"{where}: n_groups > n_series")
    if expected_seed is not None:
        seed = obj.get("bootstrap_seed")
        if seed is None:
            issues.warn(where, "摘要沒有 bootstrap_seed，無法核對種子")
        elif seed != expected_seed:
            raise DecideError(f"{where}: bootstrap_seed {seed} ≠ 預登記 {expected_seed}")
        reps = obj.get("bootstrap_replicates")
        if reps is not None and reps != BOOTSTRAPS:
            raise DecideError(f"{where}: bootstrap_replicates {reps} ≠ {BOOTSTRAPS}")
    return out


def read_contrast(obj: Any, where: str, expected_seed: int | None, issues: Issues, *,
                  left: str | None = None, right: str | None = None, metric="VUS-PR") -> dict:
    """含 overall 與三層的對比；三層必須剛好是 UCR／TSB-MULTI／TSB-SINGLE。"""
    if not isinstance(obj, Mapping):
        raise DecideError(f"{where}: 對比缺失")
    if left is not None and "left" in obj and obj["left"] != left:
        raise DecideError(f"{where}: left={obj['left']!r}，預期 {left!r}")
    if right is not None and "right" in obj and obj["right"] != right:
        raise DecideError(f"{where}: right={obj['right']!r}，預期 {right!r}")
    if obj.get("metric") != metric:
        raise DecideError(f"{where}: metric={obj.get('metric')!r}，預期 {metric}")
    overall = read_summary(get(obj, "overall", where), f"{where}.overall", expected_seed, issues)
    strata_obj = get(obj, "strata", where)
    if not isinstance(strata_obj, Mapping) or set(strata_obj) != set(STRATA):
        found = sorted(strata_obj) if isinstance(strata_obj, Mapping) else strata_obj
        raise DecideError(f"{where}: 分層必須剛好是 {list(STRATA)}，實際 {found}")
    strata = {name: read_summary(strata_obj[name], f"{where}.strata.{name}", expected_seed, issues)
              for name in STRATA}
    if sum(s["n_series"] for s in strata.values()) != overall["n_series"]:
        raise DecideError(f"{where}: 三層 n_series 加總 ≠ 全體 n_series")
    return {"overall": overall, "strata": strata}


# ---------------------------------------------------------------------------
# 預登記判定表（獨立實作）
# ---------------------------------------------------------------------------
def classify(kind: str, contrast: Mapping, *, holm_passed: bool | None = None) -> str:
    """harm-first：HARMFUL → EFFECTIVE → POSITIVE_SMALL → NO_GAIN。

    kind："P2"（READOUT_*）、"P3"（P3_*，需 Holm）、"P4"／"PT"（P4_*，單臂、無 Holm）。
    """
    prefix = {"P2": "READOUT_", "P3": "P3_", "P4": "P4_", "PT": "P4_"}[kind]
    if kind == "P3" and holm_passed is None:
        raise DecideError("P3 判定需要 Holm 結果")
    holm_ok = True if kind != "P3" else bool(holm_passed)
    ov, st = contrast["overall"], contrast["strata"]
    ucr = st["UCR"]
    if ov["hi"] < 0.0 or ucr["hi"] < -0.05:
        return prefix + "HARMFUL"
    if (ov["delta"] >= 0.02 and ov["lo"] > 0.0 and holm_ok
            and ucr["delta"] >= -0.02 and ucr["lo"] > -0.05
            and st["TSB-MULTI"]["delta"] >= -0.03 and st["TSB-SINGLE"]["delta"] >= -0.03):
        return prefix + "EFFECTIVE"
    if ov["lo"] > 0.0 and holm_ok:
        return prefix + "POSITIVE_SMALL"
    if kind != "P3" and not (ov["lo"] <= 0.0 <= ov["hi"]):
        raise DecideError("有限 CI 未落入任何預登記判定")
    return prefix + "NO_GAIN"


def classify_phase1(delta: float, lo: float, hi: float, strata: Mapping[str, float]) -> str:
    """PREREG_S7.md §4（與 s7_p1.classify_primary_result 相同的互斥順序）。"""
    if hi < 0.0:
        return "HARMFUL"
    if lo <= 0.0 <= hi:
        return "NO_ZERO_SHOT_GAIN"
    if delta >= 0.02 and lo > 0.0 and all(strata[s] >= -0.03 for s in STRATA):
        return "COMBINATION_EFFECTIVE"
    return "POSITIVE_SMALL"


def holm_adjust(raw: Mapping[str, float]) -> dict[str, dict]:
    """Holm step-down；同值時依固定臂順序（RANK 先）；調整後 p ≤ .05 為拒絕。"""
    order = {name: i for i, name in enumerate(P3_ARMS)}
    names = sorted(raw, key=lambda n: (raw[n], order.get(n, len(order)), n))
    m = len(names)
    running = 0.0
    out = {}
    for rank, name in enumerate(names):
        running = max(running, min(1.0, (m - rank) * raw[name]))
        out[name] = {"raw_p": raw[name], "holm_adjusted_p": running,
                     "holm_reject_alpha_0_05": running <= ALPHA, "holm_rank": rank + 1}
    return out


def is_positive(decision: str | None) -> bool:
    return bool(decision) and decision.endswith(("_EFFECTIVE", "_POSITIVE_SMALL"))


def concentration_flag(decision: str | None, loo_delta: float | None) -> str | None:
    """2026-12-14 修正案：判定成立（EFFECTIVE 或 POSITIVE_SMALL）但拿掉 OPPORTUNITY 後點估計 < +.01。"""
    if not is_positive(decision):
        return None
    if loo_delta is None:
        return SENS_UNAVAILABLE
    return CONCENTRATED if loo_delta < CONCENTRATION_MIN else None


def combination_effective_vs_b0(c: Mapping) -> bool:
    """A6 (b)：系統 − B0 ≥ +.02、CI 下界 > 0、三層點估計都 ≥ −.03。"""
    ov = c["overall"]
    return ov["delta"] >= 0.02 and ov["lo"] > 0.0 and all(c["strata"][s]["delta"] >= -0.03 for s in STRATA)


def ucr_guard_vs_b0(c: Mapping) -> bool:
    """A6 (c)：相對 B0，UCR 點估計 ≥ −.02 且 CI 下界 > −.05。"""
    ucr = c["strata"]["UCR"]
    return ucr["delta"] >= -0.02 and ucr["lo"] > -0.05


# ---------------------------------------------------------------------------
# 組級 bootstrap 重算
# ---------------------------------------------------------------------------
def group_bootstrap(deltas: Mapping[str, float], groups: Mapping[str, str], seed: int):
    """複製 s7_p1.paired_group_bootstrap：組內平均 → 組等權；percentile 95%。"""
    by_group: dict[str, list[float]] = {}
    for sid in sorted(deltas):
        by_group.setdefault(groups[sid], []).append(float(deltas[sid]))
    keys = sorted(by_group)
    values = np.asarray([np.mean(by_group[k]) for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    samples = values[draws].mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi), samples, len(keys)


def centered_p(samples: np.ndarray, estimate: float) -> float:
    tail = int(np.count_nonzero(np.abs(samples - estimate) >= abs(estimate)))
    return (1 + tail) / (len(samples) + 1)


def paired_deltas(per_id: Mapping, left: str, right: str, where: str) -> dict[str, float]:
    for name in (left, right):
        if name not in per_id:
            raise DecideError(f"{where}: per_id_metrics 缺方法 {name}")
    ids = set(per_id[left])
    if set(per_id[right]) != ids:
        raise DecideError(f"{where}: {left}/{right} 的 ID 集合不同")
    return {sid: finite(per_id[left][sid].get("VUS-PR"), f"{where}/{left}/{sid}")
            - finite(per_id[right][sid].get("VUS-PR"), f"{where}/{right}/{sid}") for sid in ids}


def recompute_contrast(per_id: Mapping, left: str, right: str, records: Mapping, seed: int,
                       where: str) -> dict:
    deltas = paired_deltas(per_id, left, right, where)
    unknown = set(deltas) - set(records)
    if unknown:
        raise DecideError(f"{where}: {len(unknown)} 個 ID 沒有 group_id／stratum（例 {sorted(unknown)[0]}）")
    groups = {sid: records[sid]["group_id"] for sid in deltas}
    est, lo, hi, samples, n_groups = group_bootstrap(deltas, groups, seed)
    out = {"overall": {"delta": est, "lo": lo, "hi": hi, "n_series": len(deltas), "n_groups": n_groups},
           "strata": {}, "samples": samples}
    for stratum in STRATA:
        subset = {sid: v for sid, v in deltas.items() if records[sid]["stratum"] == stratum}
        if not subset:
            raise DecideError(f"{where}: 缺層 {stratum}")
        e, l, h, _, g = group_bootstrap(subset, groups, seed)
        out["strata"][stratum] = {"delta": e, "lo": l, "hi": h, "n_series": len(subset), "n_groups": g}
    return out


def compare_recomputed(reported: Mapping, recomputed: Mapping, where: str, issues: Issues) -> None:
    for scope in ("overall", *STRATA):
        a = reported["overall"] if scope == "overall" else reported["strata"][scope]
        b = recomputed["overall"] if scope == "overall" else recomputed["strata"][scope]
        for key in ("n_series", "n_groups"):
            if a[key] != b[key]:
                issues.error(where, f"{scope}.{key}：檔案 {a[key]}，重算 {b[key]}")
        for key in ("delta", "lo", "hi"):
            if abs(a[key] - b[key]) > TOL:
                issues.error(where, f"{scope}.{key}：檔案 {a[key]:.6f}，由逐序列值重算 {b[key]:.6f}")


# ---------------------------------------------------------------------------
# 共用內容：逐序列指標、記錄、資料族
# ---------------------------------------------------------------------------
class Context:
    def __init__(self, *, records: Mapping | None, family: Mapping | None, phase1_oof: Mapping | None,
                 recompute: bool, family_source: str) -> None:
        self.records = records
        self.family = family
        self.phase1_oof = phase1_oof
        self.recompute = recompute and records is not None
        self.family_source = family_source
        self.count_warned = False


def records_from_phase1(phase1: Any) -> tuple[dict | None, dict | None]:
    """Phase 1 outer.oof → {id: group_id, stratum} 與 {id: B0_VUS-PR, combo_VUS-PR}。"""
    try:
        rows = phase1["outer"]["oof"]
    except (KeyError, TypeError):
        return None, None
    records, values = {}, {}
    for row in rows:
        sid = str(row["id"])
        if sid in records:
            raise DecideError(f"Phase 1 outer.oof: ID 重複 {sid}")
        if not row.get("group_id") or row.get("stratum") not in STRATA:
            raise DecideError(f"Phase 1 outer.oof: {sid} 缺 group_id 或 stratum 不合法")
        records[sid] = {"group_id": str(row["group_id"]), "stratum": str(row["stratum"])}
        values[sid] = {"B0": finite(row.get("B0_VUS-PR"), f"Phase1.oof.{sid}.B0_VUS-PR"),
                       "P1": finite(row.get("combo_VUS-PR"), f"Phase1.oof.{sid}.combo_VUS-PR")}
    return records, values


def load_records(path: Path) -> dict[str, dict]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = load_json(path)
        if isinstance(rows, Mapping):
            rows = rows.get("records", rows)
    out = {}
    for row in rows:
        sid = str(row["id"])
        if sid in out:
            raise DecideError(f"records: ID 重複 {sid}")
        if not row.get("group_id") or row.get("stratum") not in STRATA:
            raise DecideError(f"records: {sid} 缺 group_id 或 stratum 不合法")
        out[sid] = {"group_id": str(row["group_id"]), "stratum": str(row["stratum"])}
    return out


def load_family(path: Path) -> dict[str, str]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or "id" not in rows[0] or "family" not in rows[0]:
        raise DecideError(f"{path}: 需要 id 與 family 欄")
    return {str(r["id"]): str(r["family"]) for r in rows}


def read_per_id(res: Mapping, where: str, methods: tuple[str, ...], issues: Issues, *,
                required: bool) -> dict | None:
    """缺 per_id_metrics：required 時 ERROR，否則 WARN（敏感度不可用）。內容有 NaN 一律 ERROR。"""
    per_id = res.get("per_id_metrics")
    if per_id is None:
        (issues.error if required else issues.warn)(
            where, "結果檔沒有 per_id_metrics（逐序列 VUS-PR）；無法做逐序列核對與敏感度")
        return None
    try:
        if not isinstance(per_id, Mapping):
            raise DecideError("per_id_metrics 不是物件")
        ids = None
        for method in methods:
            rows = get(per_id, method, f"{where}.per_id_metrics")
            if not isinstance(rows, Mapping) or not rows:
                raise DecideError(f"per_id_metrics.{method} 為空")
            if ids is None:
                ids = set(rows)
            elif set(rows) != ids:
                raise DecideError(f"per_id_metrics.{method} 的 ID 集合與其他方法不同")
            for sid, values in rows.items():
                finite((values or {}).get("VUS-PR"), f"per_id_metrics.{method}.{sid}.VUS-PR")
        if res.get("cohort_n") is not None and res["cohort_n"] != len(ids):
            raise DecideError(f"cohort_n={res['cohort_n']} 與 per_id_metrics 的 {len(ids)} 個 ID 不符")
    except (DecideError, AttributeError, TypeError) as exc:
        issues.error(where, str(exc))
        return None
    return per_id


def _safe(issues: Issues, where: str, fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except DecideError as exc:
        issues.error(where, str(exc))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        issues.error(where, f"結構錯誤：{type(exc).__name__}: {exc}")
    return None


def _decision_check(where: str, file_decision: Any, recomputed: str | None, issues: Issues) -> str:
    if recomputed is None:
        return ERROR
    if file_decision is None:
        issues.error(where, f"結果檔沒有判定字串；依預登記重算為 {recomputed}")
        return ERROR
    if file_decision != recomputed:
        issues.error(where, f"判定不一致：結果檔 {file_decision}，依預登記重算為 {recomputed}")
        return ERROR
    return "OK"


def _check_n(contrast: Mapping | None, per_id: Mapping | None, left: str, where: str, issues: Issues) -> None:
    if contrast and per_id and contrast["overall"]["n_series"] != len(per_id[left]):
        issues.error(where, f"n_series={contrast['overall']['n_series']}，但 per_id_metrics 有 {len(per_id[left])} 條")


def _verify(reported: Mapping | None, per_id: Mapping | None, left: str, right: str, seed: int,
            ctx: Context, where: str, issues: Issues) -> dict | None:
    """有逐序列值與 group_id 時，重算估計值與 CI 並比對。回傳重算結果（含 samples）。"""
    if not (ctx.recompute and per_id and reported):
        return None
    rc = _safe(issues, where, recompute_contrast, per_id, left, right, ctx.records, seed, where)
    if rc:
        compare_recomputed(reported, rc, where, issues)
    return rc


def sensitivity(per_id: Mapping | None, left: str, right: str, seed: int, ctx: Context,
                stage_file: str, issues: Issues, where: str) -> dict:
    """拿掉 OPPORTUNITY 的估計與組級 bootstrap CI（同 seed；只報告）。"""
    need = []
    if per_id is None or left not in per_id or right not in per_id:
        need.append(f"{stage_file} 的 per_id_metrics（{left}、{right} 的逐序列 VUS-PR）")
    if ctx.records is None:
        need.append("group_id：Phase 1 s7_a4_result.json 的 outer.oof，或 --records")
    if ctx.family is None:
        need.append("資料族：stage4/data_manifests/dev_series_v1.csv 的 family 欄（--manifest）")
    if need:
        return {"status": SENS_UNAVAILABLE, "need": need}
    try:
        deltas = paired_deltas(per_id, left, right, where)
    except DecideError as exc:
        return {"status": SENS_UNAVAILABLE, "need": [str(exc)]}
    lacking = sorted(set(deltas) - set(ctx.family))
    if lacking:
        return {"status": SENS_UNAVAILABLE,
                "need": [f"{ctx.family_source} 缺 {len(lacking)} 條的 family（例 {lacking[0]}）"]}
    lacking = sorted(set(deltas) - set(ctx.records))
    if lacking:
        return {"status": SENS_UNAVAILABLE, "need": [f"{len(lacking)} 條沒有 group_id（例 {lacking[0]}）"]}
    removed = sorted(sid for sid in deltas if ctx.family[sid] == HELD_OUT_FAMILY)
    if len(removed) != EXPECTED_HELD_OUT_N and not ctx.count_warned:
        ctx.count_warned = True
        issues.warn(where, f"共同集合中 {HELD_OUT_FAMILY} 有 {len(removed)} 條（預期 {EXPECTED_HELD_OUT_N}）；之後不再重複提示")
    kept = {sid: v for sid, v in deltas.items() if sid not in set(removed)}
    if not kept:
        return {"status": SENS_UNAVAILABLE, "need": ["拿掉後沒有序列"]}
    groups = {sid: ctx.records[sid]["group_id"] for sid in kept}
    est, lo, hi, _, n_groups = group_bootstrap(kept, groups, seed)
    return {"status": "OK", "delta": est, "lo": lo, "hi": hi, "n_series": len(kept), "n_groups": n_groups,
            "n_removed": len(removed), "seed": seed}


def phase1_consistency(per_id: Mapping | None, methods: tuple[str, ...], ctx: Context, where: str,
                       issues: Issues, *, required: bool) -> dict:
    """結果檔的 P1／B0 逐序列 VUS-PR 必須等於 Phase 1 outer.oof（combo_VUS-PR、B0_VUS-PR），容差 1e-9。"""
    if ctx.phase1_oof is None or per_id is None:
        status = {"status": "UNAVAILABLE", "methods": list(methods), "mismatches": []}
        (issues.error if required else issues.warn)(
            where, "無法與 Phase 1 outer.oof 逐序列比對（缺 Phase 1 OOF 或結果檔的 per_id_metrics）")
        return status
    mismatches = []
    ok = True
    for method in methods:
        rows = per_id.get(method)
        if rows is None:
            issues.error(where, f"per_id_metrics 缺 {method}，無法與 Phase 1 比對")
            ok = False
            continue
        only_here = sorted(set(rows) - set(ctx.phase1_oof))
        only_p1 = sorted(set(ctx.phase1_oof) - set(rows))
        if only_here or only_p1:
            mismatches.extend({"method": method, "id": sid, "missing": source}
                              for source, ids in (("Phase 1", only_here), ("結果檔", only_p1)) for sid in ids)
            ok = False
            issues.error(where, f"{method}：序列集合與 Phase 1 outer.oof 不同（多 {len(only_here)}、少 {len(only_p1)}；"
                                f"例 {(only_here or only_p1)[0]}）")
        for sid in sorted(set(rows) & set(ctx.phase1_oof)):
            here = float(rows[sid]["VUS-PR"])
            there = ctx.phase1_oof[sid][method]
            if abs(here - there) > PHASE1_TOL:
                mismatches.append({"id": sid, "method": method, "result_file": here, "phase1_oof": there,
                                   "abs_diff": abs(here - there)})
    if mismatches:
        ok = False
        issues.error(where, f"{len(mismatches)} 條序列的 {'/'.join(methods)} VUS-PR 與 Phase 1 outer.oof 不一致"
                            f"（容差 {PHASE1_TOL:g}）：" + "、".join(f"{m['method']}:{m['id']}" for m in mismatches[:10])
                     + (" …" if len(mismatches) > 10 else ""))
    return {"status": "CONSISTENT" if ok else "INCONSISTENT", "methods": list(methods), "mismatches": mismatches}


def gate_family_note(res: Mapping, label: str) -> str:
    keys = [k for k in ("gate_weights", "gates_by_arm", "path_gate_weights") if k in res]
    return (f"{label} 結果檔的閘門權重（{', '.join(keys) or '無'}）只有全體／分層彙總，沒有逐序列值；"
            "按資料族彙整需要 gate npz（用 --gates 提供）")


# ---------------------------------------------------------------------------
# 各階段
# ---------------------------------------------------------------------------
def evaluate_phase1(res: Any, issues: Issues) -> dict:
    where = "Phase1"
    out: dict[str, Any] = {"loaded": res is not None}
    if res is None:
        issues.error(where, "Phase 1 結果缺失")
        return out

    def body():
        if res.get("schema") != SCHEMAS["PHASE1"]:
            raise DecideError(f"schema={res.get('schema')!r}，預期 {SCHEMAS['PHASE1']}")
        summary = get(get(res, "outer", where), "summary", f"{where}.outer")
        delta = finite(get(summary, "delta_VUS-PR", where), f"{where}.delta_VUS-PR")
        lo = finite(get(summary, "ci95_low", where), f"{where}.ci95_low")
        hi = finite(get(summary, "ci95_high", where), f"{where}.ci95_high")
        sd = get(summary, "strata_delta_VUS-PR", where)
        if not isinstance(sd, Mapping) or set(sd) != set(STRATA):
            raise DecideError(f"{where}: strata_delta_VUS-PR 必須剛好是三層")
        strata = {s: finite(sd[s], f"{where}.strata.{s}") for s in STRATA}
        if lo > hi:
            raise DecideError(f"{where}: CI 下界 > 上界")
        final = get(res, "final", where)
        combo = get(final, "combination", f"{where}.final")
        if final.get("final_arm_key") not in (None, combo):
            raise DecideError(f"{where}: final.combination={combo!r} 與 final_arm_key={final['final_arm_key']!r} 不一致")
        selected = final.get("selected")
        if isinstance(selected, Mapping) and all(v is None for v in selected.values()) != (combo == "B0"):
            raise DecideError(f"{where}: final.selected={selected} 與 combination={combo!r} 不一致")
        return delta, lo, hi, strata, classify_phase1(delta, lo, hi, strata), combo, summary.get("decision")

    got = _safe(issues, where, body)
    if got is None:
        out["verified"] = ERROR
        return out
    delta, lo, hi, strata, decision, combo, file_decision = got
    out.update(delta=delta, lo=lo, hi=hi, strata=strata, decision=decision, file_decision=file_decision,
               final_combination=combo)
    out["verified"] = _decision_check(where, file_decision, decision, issues)
    issues.info(where, "D-4「第一次完整執行」無法由結果檔核對，沿用 Phase 1 正式執行紀錄")
    return out


def evaluate_p2(res: Any, issues: Issues, ctx: Context) -> dict:
    where, seed = "P2", BOOTSTRAP_SEEDS["P2"]
    out: dict[str, Any] = {"loaded": res is not None, "disclosure": NOVELTY8_DISCLOSURE}
    if res is None:
        issues.error(where, "P2 結果缺失")
        return out
    if res.get("schema") != SCHEMAS["P2"]:
        issues.error(where, f"schema={res.get('schema')!r}，預期 {SCHEMAS['P2']}")
    # P2 的逐序列值是必要的：審查要求 P1／B0 與 Phase 1 OOF 逐條比對。
    per_id = read_per_id(res, where, ("P2", "P1", "B0", "APP", "gate-only"), issues, required=True)
    out["per_id"] = per_id
    prim_obj = res.get("primary_P2_minus_P1")
    primary = _safe(issues, f"{where}.primary", read_contrast, prim_obj, f"{where}.primary_P2_minus_P1",
                    seed, issues, left="P2", right="P1")
    out["primary"] = primary
    out["decision"] = _safe(issues, f"{where}.primary", classify, "P2", primary) if primary else None
    out["file_decision"] = prim_obj.get("decision") if isinstance(prim_obj, Mapping) else None
    out["verified"] = _decision_check(where, out["file_decision"], out["decision"], issues)

    b0 = _safe(issues, f"{where}.P2_minus_B0", read_contrast, res.get("secondary_P2_minus_B0"),
               f"{where}.secondary_P2_minus_B0", seed, issues, left="P2", right="B0")
    secondary = {"P2 − B0": b0}
    required = res.get("required_P2_contrasts")
    if not isinstance(required, Mapping):
        issues.error(where, "缺 required_P2_contrasts（S7-P2-A3 第 4 點必報）")
        required = {}
    for key, right in (("P2_minus_B0", "B0"), ("P2_minus_APP", "APP"), ("P2_minus_gate-only", "gate-only")):
        got = _safe(issues, f"{where}.{key}", read_contrast, required.get(key),
                    f"{where}.required_P2_contrasts.{key}", seed, issues, left="P2", right=right)
        if key == "P2_minus_B0":
            if got and b0 and got != b0:
                issues.error(where, "required_P2_contrasts.P2_minus_B0 與 secondary_P2_minus_B0 不一致")
        else:
            secondary[f"P2 − {right}"] = got
    out["secondary"], out["b0"] = secondary, b0
    _check_n(primary, per_id, "P2", f"{where}.primary", issues)
    _verify(primary, per_id, "P2", "P1", seed, ctx, f"{where} 重算 P2 − P1", issues)
    for label, c in secondary.items():
        _verify(c, per_id, "P2", label.split(" − ")[1], seed, ctx, f"{where} 重算 {label}", issues)
    out["phase1_consistency"] = phase1_consistency(per_id, ("P1", "B0"), ctx, f"{where} vs Phase 1", issues,
                                                   required=True)
    out["sensitivity"] = {"P2 − P1": sensitivity(per_id, "P2", "P1", seed, ctx, "s7_p2_oof_evaluation.json",
                                                 issues, f"{where} 敏感度")}
    out["flag"] = concentration_flag(out["decision"], out["sensitivity"]["P2 − P1"].get("delta"))
    out["gate_note"] = gate_family_note(res, "P2")
    out["claim"] = claim_p2(out["decision"], out["flag"])
    return out


def evaluate_p3(res: Any, issues: Issues, ctx: Context) -> dict:
    where, seed = "P3", BOOTSTRAP_SEEDS["P3"]
    out: dict[str, Any] = {"loaded": res is not None, "arms": {}}
    if res is None:
        issues.error(where, "P3 結果缺失")
        return out
    if res.get("schema") != SCHEMAS["P3"]:
        issues.error(where, f"schema={res.get('schema')!r}，預期 {SCHEMAS['P3']}")
    per_id = read_per_id(res, where, ("P2", "P1", "B0", *P3_ARMS), issues, required=False)
    out["per_id"] = per_id
    primary_all = res.get("primary_arm_minus_P2") if isinstance(res.get("primary_arm_minus_P2"), Mapping) else {}
    secondary_all = res.get("secondary") if isinstance(res.get("secondary"), Mapping) else {}
    if not primary_all or not secondary_all:
        issues.error(where, "缺 primary_arm_minus_P2 或 secondary")

    raw_p: dict[str, float] = {}
    contrasts: dict[str, Any] = {}
    for arm in P3_ARMS:
        obj = primary_all.get(arm)
        contrasts[arm] = _safe(issues, f"{where}.{arm}", read_contrast, obj,
                               f"{where}.primary_arm_minus_P2.{arm}", seed, issues, left=arm)
        p = _safe(issues, f"{where}.{arm}", finite,
                  obj.get("raw_p_centered_group_bootstrap") if isinstance(obj, Mapping) else None,
                  f"{where}.{arm}.raw_p_centered_group_bootstrap")
        if p is not None:
            if 0.0 < p <= 1.0:
                raw_p[arm] = p
            else:
                issues.error(f"{where}.{arm}", f"raw p={p} 不在 (0, 1]")
    holm = holm_adjust(raw_p) if len(raw_p) == len(P3_ARMS) else None
    if holm is None:
        issues.error(where, "Holm 家族不完整（兩臂都需要 raw p）")
    else:
        meta = res.get("holm_family")
        if not isinstance(meta, Mapping):
            meta = {}
        if meta.get("arms_in_fixed_order") != list(P3_ARMS) or meta.get("alpha") != ALPHA or set(primary_all) != set(P3_ARMS):
            issues.error(where, "Holm 家族、順序或 alpha 與預登記不符")
        family = meta.get("adjusted_p_values")
        if not isinstance(family, Mapping):
            issues.error(where, "缺 holm_family.adjusted_p_values")
            family = {}
        for arm in P3_ARMS:
            for label, src in (("primary.holm", (primary_all.get(arm) or {}).get("holm")),
                               ("holm_family", family.get(arm))):
                if not isinstance(src, Mapping):
                    issues.error(f"{where}.{arm}", f"缺 {label}")
                    continue
                adj, rej = src.get("holm_adjusted_p"), src.get("holm_reject_alpha_0_05")
                if src.get("raw_p") != raw_p[arm] or src.get("holm_rank") != holm[arm]["holm_rank"] or src.get("holm_family_size", 2) != 2:
                    issues.error(arm, f"{label} raw_p／排名／家族大小不一致")
                try:
                    if abs(finite(adj, label) - holm[arm]["holm_adjusted_p"]) > 1e-12:
                        issues.error(f"{where}.{arm}", f"{label}: Holm 調整後 p={adj}，重算 {holm[arm]['holm_adjusted_p']}")
                except (TypeError, ValueError):
                    issues.error(f"{where}.{arm}", f"{label}: Holm 調整後 p 不是數值（{adj!r}）")
                if rej is not holm[arm]["holm_reject_alpha_0_05"]:
                    issues.error(f"{where}.{arm}", f"{label}: Holm 拒絕={rej!r}，重算 {holm[arm]['holm_reject_alpha_0_05']}")

    for arm in P3_ARMS:
        obj = primary_all.get(arm) if isinstance(primary_all.get(arm), Mapping) else {}
        row: dict[str, Any] = {"primary": contrasts[arm], "raw_p": raw_p.get(arm), "holm": holm[arm] if holm else None}
        row["decision"] = (_safe(issues, f"{where}.{arm}", classify, "P3", contrasts[arm],
                                 holm_passed=holm[arm]["holm_reject_alpha_0_05"])
                           if contrasts[arm] is not None and holm is not None else None)
        row["file_decision"] = obj.get("decision")
        row["verified"] = _decision_check(f"{where}.{arm}", row["file_decision"], row["decision"], issues)
        sec = secondary_all.get(arm) if isinstance(secondary_all.get(arm), Mapping) else {}
        if not sec:
            issues.error(f"{where}.{arm}", "缺 secondary（臂 − B0、臂 − P1 必報）")
        row["b0"] = _safe(issues, f"{where}.{arm}.minus_B0", read_contrast, sec.get("minus_B0"),
                          f"{where}.secondary.{arm}.minus_B0", seed, issues, left=arm)
        row["secondary"] = {
            f"{arm} − B0": row["b0"],
            f"{arm} − P1": _safe(issues, f"{where}.{arm}.minus_P1", read_contrast, sec.get("minus_P1"),
                                 f"{where}.secondary.{arm}.minus_P1", seed, issues, left=arm),
        }
        _check_n(contrasts[arm], per_id, arm, f"{where}.{arm}", issues)
        rc = _verify(contrasts[arm], per_id, arm, "P2", seed, ctx, f"P3 重算 {arm} − P2", issues)
        if rc is not None and arm in raw_p:
            p = centered_p(rc["samples"], rc["overall"]["delta"])
            if abs(p - raw_p[arm]) > 1e-12:
                issues.error(f"P3 重算 {arm}", f"raw p：檔案 {raw_p[arm]:.6f}，由逐序列值重算 {p:.6f}")
        for base in ("B0", "P1"):
            _verify(row["secondary"][f"{arm} − {base}"], per_id, arm, base, seed, ctx,
                    f"P3 重算 {arm} − {base}", issues)
        row["sensitivity"] = {f"{arm} − P2": sensitivity(per_id, arm, "P2", seed, ctx,
                                                         "s7_p3_oof_evaluation.json", issues, f"P3 敏感度 {arm}")}
        row["flag"] = concentration_flag(row["decision"], row["sensitivity"][f"{arm} − P2"].get("delta"))
        row["claim"] = claim_p3(row["decision"], row["flag"])
        out["arms"][arm] = row
    out["phase1_consistency"] = phase1_consistency(per_id, ("P1", "B0"), ctx, "P3 vs Phase 1", issues,
                                                   required=False)
    out["gate_note"] = gate_family_note(res, "P3")
    return out


P4_SECONDARY = (
    ("P4-ROUTE − P4-SERIES", "P4-ROUTE_minus_P4-SERIES", "P4-ROUTE", "P4-SERIES"),
    ("P4-ROUTE − P4-LEN", "P4-ROUTE_minus_P4-LEN", "P4-ROUTE", "P4-LEN"),
    ("P4-SERIES − P2", "P4-SERIES_minus_P2", "P4-SERIES", "P2"),
)


def inference_controls(res, primary, issues):
    rows = {}
    for key, arm, control in (
        ("mean_gate_control", "P4-ROUTE", "ROUTE-mean-gate"),
        ("series_window_mean_control", "P4-SERIES", "SERIES-window-mean-gate"),
    ):
        obj = res.get(key)
        if not isinstance(obj, Mapping):
            issues.warn(key, "缺推論對照")
            rows[key] = {"status": "UNAVAILABLE"}
            continue
        if key == "mean_gate_control" and obj.get("ran") is False:
            if primary and primary["overall"]["delta"] >= .02:
                issues.warn(key, "已達 +.02，卻未執行")
            rows[key] = {"status": "NOT_RUN"}
            continue
        contrasts = obj.get("formal_minus_control", obj.get("route_minus_mean_gate"))
        row = rows[key] = {"status": "OK", "label": f"{arm} − {control}"}
        for metric in ("VUS-PR", "AUC-PR"):
            try:
                row[metric] = read_contrast(get(contrasts, metric, key), key, BOOTSTRAP_SEEDS["P4"],
                                            issues, left=arm, right=control, metric=metric)
            except DecideError as exc:
                issues.warn(key, str(exc))
                row["status"] = "INCOMPLETE"
    return rows


def evaluate_p4(res: Any, issues: Issues, ctx: Context) -> dict:
    where, seed = "P4", BOOTSTRAP_SEEDS["P4"]
    out: dict[str, Any] = {"loaded": res is not None}
    if res is None:
        issues.error(where, "P4 結果缺失")
        return out
    if res.get("schema") != SCHEMAS["P4"]:
        issues.error(where, f"schema={res.get('schema')!r}，預期 {SCHEMAS['P4']}")
    per_id = read_per_id(res, where, ("P4-ROUTE", "P4-SERIES", "P4-LEN", "P2", "B0"), issues, required=False)
    out["per_id"] = per_id
    prim_obj = res.get("primary_P4_minus_P2")
    primary = _safe(issues, f"{where}.primary", read_contrast, prim_obj, f"{where}.primary_P4_minus_P2",
                    seed, issues, left="P4-ROUTE", right="P2")
    out["primary"] = primary
    out["decision"] = _safe(issues, f"{where}.primary", classify, "P4", primary) if primary else None
    out["file_decision"] = prim_obj.get("decision") if isinstance(prim_obj, Mapping) else None
    out["verified"] = _decision_check(where, out["file_decision"], out["decision"], issues)
    b0 = _safe(issues, f"{where}.P4_minus_B0", read_contrast, res.get("secondary_P4_minus_B0"),
               f"{where}.secondary_P4_minus_B0", seed, issues, left="P4-ROUTE", right="B0")
    out["b0"] = b0
    vus = res.get("vus_pr_contrasts")
    if not isinstance(vus, Mapping):
        issues.error(where, "缺 vus_pr_contrasts（P4-A1 必報次要比較）")
        vus = {}
    secondary = {"P4-ROUTE − B0": b0}
    for label, key, left, right in P4_SECONDARY:
        secondary[label] = _safe(issues, f"{where}.{key}", read_contrast, vus.get(key),
                                 f"{where}.vus_pr_contrasts.{key}", seed, issues, left=left, right=right)
    if vus:
        dup = _safe(issues, where, read_contrast, vus.get("P4-ROUTE_minus_P2"),
                    f"{where}.vus_pr_contrasts.P4-ROUTE_minus_P2", seed, issues)
        if dup and primary and dup != primary:
            issues.error(where, "vus_pr_contrasts.P4-ROUTE_minus_P2 與 primary_P4_minus_P2 不一致")
    out["secondary"] = secondary
    _check_n(primary, per_id, "P4-ROUTE", f"{where}.primary", issues)
    _verify(primary, per_id, "P4-ROUTE", "P2", seed, ctx, "P4 重算 P4-ROUTE − P2", issues)
    _verify(b0, per_id, "P4-ROUTE", "B0", seed, ctx, "P4 重算 P4-ROUTE − B0", issues)
    for label, _key, left, right in P4_SECONDARY:
        _verify(secondary[label], per_id, left, right, seed, ctx, f"P4 重算 {label}", issues)
    out["phase1_consistency"] = phase1_consistency(per_id, ("B0",), ctx, "P4 vs Phase 1", issues, required=False)
    # P4-A4 第 1 點：主要與必報比較都另報拿掉 OPPORTUNITY
    out["sensitivity"] = {
        label: sensitivity(per_id, left, right, seed, ctx, "s7_p4_oof_evaluation.json", issues, f"P4 敏感度 {label}")
        for label, left, right in (("P4-ROUTE − P2", "P4-ROUTE", "P2"),
                                   ("P4-ROUTE − P4-SERIES", "P4-ROUTE", "P4-SERIES"),
                                   ("P4-ROUTE − P4-LEN", "P4-ROUTE", "P4-LEN"),
                                   ("P4-ROUTE − B0（參照線用）", "P4-ROUTE", "B0"))
    }
    out["flag"] = concentration_flag(out["decision"], out["sensitivity"]["P4-ROUTE − P2"].get("delta"))
    if res.get("incart_guard") not in (None, UNAVAILABLE):
        issues.warn(where, f"結果檔 incart_guard={res.get('incart_guard')!r}；本工具只採用 --incart 提供的數字")
    out["controls"] = inference_controls(res, primary, issues)
    out["gate_note"] = gate_family_note(res, "P4")
    out["claim"] = claim_p4(out["decision"], secondary, out["flag"])
    return out


def evaluate_pt(res: Any, issues: Issues, ctx: Context) -> dict:
    where, seed = "PT", BOOTSTRAP_SEEDS["PT"]
    out: dict[str, Any] = {"loaded": res is not None}
    if res is None:
        return out  # 選用；不進 EDB 選擇表
    per_id = read_per_id(res, where, ("P4-ROUTE+PT", "P4-ROUTE", "P2", "B0"), issues, required=False)
    out["per_id"] = per_id
    prim_obj = res.get("primary_PT_minus_ROUTE")
    primary = _safe(issues, f"{where}.primary", read_contrast, prim_obj, f"{where}.primary_PT_minus_ROUTE",
                    seed, issues, left="P4-ROUTE+PT", right="P4-ROUTE")
    out["primary"] = primary
    out["decision"] = _safe(issues, f"{where}.primary", classify, "PT", primary) if primary else None
    out["file_decision"] = prim_obj.get("decision") if isinstance(prim_obj, Mapping) else None
    out["verified"] = _decision_check(where, out["file_decision"], out["decision"], issues)
    versus = res.get("versus") if isinstance(res.get("versus"), Mapping) else {}
    secondary = {}
    for right in ("P2", "B0"):
        secondary[f"P4-ROUTE+PT − {right}"] = _safe(
            issues, f"{where}.versus.{right}", read_contrast, (versus.get(right) or {}).get("VUS-PR"),
            f"{where}.versus.{right}.VUS-PR", seed, issues, left="P4-ROUTE+PT", right=right)
    median_one = prim_obj.get("median_one") if isinstance(prim_obj, Mapping) else None
    if isinstance(median_one, Mapping):
        got = _safe(issues, f"{where}.median_one", read_summary, median_one, f"{where}.median_one", seed, issues)
        secondary["PT − ROUTE（事件長度中位數 = 1 子集）"] = {"overall": got, "strata": None} if got else None
    else:
        issues.error(where, "缺事件長度中位數為 1 的子集（P4-A2 必報）")
    out["secondary"] = secondary
    if res.get("edb_eligible") is not False:
        issues.warn(where, "P4-A2：P4-ROUTE+PT 不加入 EDB 選擇表；結果檔 edb_eligible 不是 False")
    _check_n(primary, per_id, "P4-ROUTE+PT", f"{where}.primary", issues)
    _verify(primary, per_id, "P4-ROUTE+PT", "P4-ROUTE", seed, ctx, "PT 重算 PT − ROUTE", issues)
    out["phase1_consistency"] = phase1_consistency(per_id, ("B0",), ctx, "PT vs Phase 1", issues, required=False)
    out["sensitivity"] = {"P4-ROUTE+PT − P4-ROUTE": sensitivity(
        per_id, "P4-ROUTE+PT", "P4-ROUTE", seed, ctx, "s7_p4_pt_oof_evaluation.json", issues, "PT 敏感度")}
    out["flag"] = concentration_flag(out["decision"], out["sensitivity"]["P4-ROUTE+PT − P4-ROUTE"].get("delta"))
    out["gate_note"] = gate_family_note(res, "PT")
    for right in ("P2", "B0", "PT-column-only", "PT-A2-tail"):
        label = f"P4-ROUTE+PT − {right}"
        if right.startswith("PT-"):
            try:
                secondary[label] = read_contrast(versus[right]["VUS-PR"], label, seed, issues,
                                                 left="P4-ROUTE+PT", right=right)
            except (KeyError, TypeError, DecideError) as exc:
                issues.warn(label, f"缺或無效的 A3 對照：{exc}")
        if per_id and right in per_id:
            _verify(secondary.get(label), per_id, "P4-ROUTE+PT", right, seed, ctx, label, issues)
    out["tail_flips"] = res.get("tail_flips_to_corrected")
    if not out["tail_flips"]:
        issues.warn(where, "缺 tail_flips_to_corrected")
    out["claim"] = claim_pt(out["decision"], out["flag"])
    return out


# ---------------------------------------------------------------------------
# 主張範圍
# ---------------------------------------------------------------------------
SCOPE = "限定為已曝光 DEV 上的巢狀估計"
FAMILY_NOTE = {
    CONCENTRATED: f"{CONCENTRATED}：增益主要來自單一資料族（{HELD_OUT_FAMILY}），主張範圍相應縮小",
    SENS_UNAVAILABLE: f"{SENS_UNAVAILABLE}：無法判斷增益是否集中於 {HELD_OUT_FAMILY}",
}


def _with_flag(text: str, flag: str | None) -> str:
    return text if flag is None else f"{text}；{FAMILY_NOTE[flag]}"


def claim_p2(decision: str | None, flag: str | None = None) -> str:
    base = {
        "READOUT_EFFECTIVE": "監督式閘控讀出相對 Phase 1 輸出有增益",
        "READOUT_POSITIVE_SMALL": "相對 Phase 1 只有小幅增量（未達 EFFECTIVE）",
        "READOUT_NO_GAIN": "未偵測到相對 Phase 1 的增益（不代表等效）",
        "READOUT_HARMFUL": "讀出相對 Phase 1 有害（全體或 UCR 守衛）",
    }.get(decision or "", "無法判定")
    return _with_flag(f"{base}；{SCOPE}；新意不在讀出層本身；UCR 雙重守衛不是正式非劣性檢定；"
                      "INCART 是已曝光資料，不是外部驗證；P2 為「P5 EGR 架構、不含 novelty8」", flag)


def claim_p3(decision: str | None, flag: str | None = None) -> str:
    base = {
        "P3_EFFECTIVE": "可寫成「自然任務的方法增益」（相對 P2；不能歸給監督本身）",
        "P3_POSITIVE_SMALL": "只能寫成小幅增量，不能寫成方法增益",
        "P3_NO_GAIN": "未偵測到增益（含名目為正但未通過 Holm）；不代表等效",
        "P3_HARMFUL": "相對 P2 有害（全體或 UCR 守衛）",
    }.get(decision or "", "無法判定")
    return _with_flag(f"{base}；{SCOPE}；pairwise 排序、條件路由、MoE 皆有先例，不能宣稱首創", flag)


def _win(c: Mapping | None) -> str:
    """工具的操作化定義：CI 下界 > 0 為「贏」，CI 上界 < 0 為「輸」，其餘為「未分勝負」。"""
    if c is None:
        return "缺"
    if c["overall"]["lo"] > 0.0:
        return "贏"
    if c["overall"]["hi"] < 0.0:
        return "輸"
    return "未分勝負"


def claim_p4(decision: str | None, secondary: Mapping, flag: str | None = None,
             a5_flags: list[str] | None = None) -> str:
    if decision in ("P4_EFFECTIVE", "P4_POSITIVE_SMALL"):
        parts = ["P4-ROUTE 贏 P2：可說「加入零樣本專家集合有用」"
                 + ("（小幅，未達 EFFECTIVE）" if decision == "P4_POSITIVE_SMALL" else "")]
        series = _win(secondary.get("P4-ROUTE − P4-SERIES"))
        parts.append("也贏 P4-SERIES：支持「逐欄的局部路由」" if series == "贏"
                     else f"相對 P4-SERIES {series}：不能支持「逐欄的局部路由」")
        length = _win(secondary.get("P4-ROUTE − P4-LEN"))
        parts.append("也贏 P4-LEN：可說監督閘門優於深度 2 長度規則" if length == "贏"
                     else f"相對 P4-LEN {length}：不能說監督閘門比簡單的長度規則好")
    else:
        parts = [{"P4_NO_GAIN": "P4-ROUTE 相對 P2 未偵測到增益（不代表等效）",
                  "P4_HARMFUL": "P4-ROUTE 相對 P2 有害（全體或 UCR 守衛）"}.get(decision or "", "無法判定"),
                 "次要比較只作描述，不支持任何路由主張"]
    parts.append("依資料庫選專家只是診斷，不是方法")
    for item in a5_flags or ():
        parts.append(f"P4-A5 {item}：{A5_TEXT[item]}")
    parts.append(SCOPE + "；單臂比較，未併入 P3 的 Holm 家族（跨階段多重比較需揭露）")
    return _with_flag("；".join(parts), flag)


def claim_pt(decision: str | None, flag: str | None = None) -> str:
    base = {
        "P4_EFFECTIVE": "逐點專家 PT 相對 P4-ROUTE 有增量",
        "P4_POSITIVE_SMALL": "PT 相對 P4-ROUTE 只有小幅增量",
        "P4_NO_GAIN": "PT 相對 P4-ROUTE 未偵測到增量（不代表等效）",
        "P4_HARMFUL": "PT 相對 P4-ROUTE 有害",
    }.get(decision or "", "無法判定")
    return _with_flag(f"{base}；獨立比較，不併入 P4-ROUTE − P2 或 P3 的 Holm 家族；"
                      f"不進 EDB 選擇表（若要加入，須在任何 EDB 分數前另寫修正案）；{SCOPE}", flag)


# ---------------------------------------------------------------------------
# P4-A4 參照線與閘門權重（只描述）
# ---------------------------------------------------------------------------
def headroom_reference(p4: Mapping, headroom: Any, issues: Issues) -> dict:
    if headroom is None:
        return {"status": "UNAVAILABLE", "need": "agents/S7_P4/ROUTING_HEADROOM_ANALYSIS.json（--headroom）"}
    try:
        if headroom.get("schema") != SCHEMAS["HEADROOM"]:
            raise DecideError(f"schema={headroom.get('schema')!r}")
        refs = {
            "oracle（整序列硬選上限）": finite(headroom["oracle"]["oracle"]["all"]["delta"], "oracle"),
            "依資料庫選專家（診斷）": finite(headroom["reproduce_review"]["by_database"]["all"]["delta"], "by_database"),
            "長度樹深度 2": finite(headroom["reproduce_review"]["len_tree_depth2"]["all"]["delta"], "len_tree_depth2"),
            "只用長度的最近鄰（T, k=15）": finite(headroom["knn_oof"]["T|k15"]["all"]["delta"], "knn"),
        }
        no_opp = headroom["sensitivity_without_OPPORTUNITY"]
        refs_no_opp = {
            "oracle": finite(no_opp["oracle"]["delta"], "no_opp.oracle"),
            "依資料庫": finite(no_opp["by_database"]["delta"], "no_opp.by_database"),
            "長度樹深度 2": finite(no_opp["len_tree_depth2"]["delta"], "no_opp.len_tree_depth2"),
            "最近鄰 T k=15": finite(no_opp["knn_T_k15"]["delta"], "no_opp.knn"),
        }
    except (DecideError, KeyError, TypeError, AttributeError) as exc:
        issues.warn("P4 參照線", f"ROUTING_HEADROOM_ANALYSIS.json 讀取失敗：{exc}")
        return {"status": "UNAVAILABLE", "need": "合法的 ROUTING_HEADROOM_ANALYSIS.json"}
    out = {"status": "OK", "references": refs, "references_without_OPPORTUNITY": refs_no_opp,
           "note": "只作描述，不是判準；參照值來自 Phase 1 已曝光逐序列成績"}
    b0 = p4.get("b0")
    if b0:
        route = b0["overall"]["delta"]
        oracle = refs["oracle（整序列硬選上限）"]
        out["route_minus_B0"] = route
        out["oracle_fraction"] = route / oracle
        out["versus_simple_rules"] = {k: route - v for k, v in refs.items() if not k.startswith("oracle")}
    sens = (p4.get("sensitivity") or {}).get("P4-ROUTE − B0（參照線用）") or {}
    if sens.get("status") == "OK":
        out["route_minus_B0_without_OPPORTUNITY"] = sens["delta"]
        out["oracle_fraction_without_OPPORTUNITY"] = sens["delta"] / refs_no_opp["oracle"]
    return out


# ---------------------------------------------------------------------------
# P4-A5：MSAD 公平復現與不訓練基準（只影響主張範圍；不影響 P4 判定表與 EDB 選擇表）
# ---------------------------------------------------------------------------
A5_SEED = 202712140105
A5_METHODS = ("MSAD-Vote", "MSAD-Avg3", "MSAD-local", "OE", "OE+PT", "P2+PT")
A5_COMPARISONS = (
    ("P4-ROUTE − MSAD-Vote", "P4-ROUTE", "MSAD-Vote"),
    ("P4-ROUTE − MSAD-local", "P4-ROUTE", "MSAD-local"),
    ("P4-ROUTE − OE", "P4-ROUTE", "OE"),
    ("P4-SERIES − MSAD-Vote", "P4-SERIES", "MSAD-Vote"),
    ("MSAD-Vote − B0", "MSAD-Vote", "B0"),
    ("MSAD-Vote − P2", "MSAD-Vote", "P2"),
    ("P4-ROUTE+PT − OE+PT", "P4-ROUTE+PT", "OE+PT"),
    ("P4-ROUTE+PT − P2+PT", "P4-ROUTE+PT", "P2+PT"),
)
BEATS_MS = "BEATS_MODEL_SELECTION"
COMPARABLE_MS = "COMPARABLE_TO_MODEL_SELECTION"
BELOW_MS = "BELOW_MODEL_SELECTION"
MS_UNAVAILABLE = "MODEL_SELECTION_UNAVAILABLE"
GATE_NOT_BETTER = "GATE_NOT_BETTER_THAN_AVERAGE"
OE_UNAVAILABLE = "OE_COMPARISON_UNAVAILABLE"
BEATS_MARGIN = 0.01    # P4-A5：兩個點估計都 ≥ +.01 且 CI 下界 > 0
BELOW_MARGIN = -0.01   # 工具的操作化：任一點估計 ≤ −.01 → BELOW；其餘 → COMPARABLE（見 README）
A5_TEXT = {
    BEATS_MS: "可以說「勝過同條件下的模型選擇」（MSAD-Vote 與 MSAD-local 皆 ≥ +.01 且 CI 下界 > 0）",
    COMPARABLE_MS: "只能說「與同條件下的模型選擇相當」",
    BELOW_MS: "照實寫「不如同條件下的模型選擇」",
    MS_UNAVAILABLE: "沒有 MSAD 公平復現結果：不能做任何相對模型選擇的主張",
    GATE_NOT_BETTER: "ROUTE − OE 的 CI 下界 ≤ 0：不能說監督閘門比簡單平均有用",
    OE_UNAVAILABLE: "沒有 OE 對照：不能說監督閘門比簡單平均有用",
}


def load_msad(path: Path) -> dict:
    """接受 JSON（含 per_id_metrics）或長格式 CSV（id,method,VUS-PR）。"""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        per_id: dict[str, dict] = {}
        for row in rows:
            wide = {k.removesuffix("__VUS-PR"): v for k, v in row.items() if k.endswith("__VUS-PR")}
            for method, value in (wide or {row["method"]: row["VUS-PR"]}).items():
                series = per_id.setdefault(method, {})
                if row["id"] in series:
                    raise DecideError(f"重複 {method}/{row['id']}")
                series[row["id"]] = {"VUS-PR": finite(value, method)}
        return {"schema": "s7-p4-msad-evaluation-v1", "per_id_metrics": per_id, "source": "csv"}
    return load_json(path)


def model_selection_flags(vote: Mapping | None, local: Mapping | None, oe: Mapping | None) -> list[str]:
    flags = []
    if vote is None or local is None:
        flags.append(MS_UNAVAILABLE)
    else:
        pair = (vote["overall"], local["overall"])
        if all(c["delta"] >= BEATS_MARGIN and c["lo"] > 0.0 for c in pair):
            flags.append(BEATS_MS)
        elif min(c["delta"] for c in pair) <= BELOW_MARGIN:
            flags.append(BELOW_MS)
        else:
            flags.append(COMPARABLE_MS)
    if oe is None:
        flags.append(OE_UNAVAILABLE)
    elif oe["overall"]["lo"] <= 0.0:
        flags.append(GATE_NOT_BETTER)
    return flags


def evaluate_a5(msad: Any, stages: Mapping[str, Mapping], ctx: Context, issues: Issues) -> dict:
    where = "P4-A5"
    out: dict[str, Any] = {"loaded": msad is not None, "seed": A5_SEED, "comparisons": {}, "sensitivity": {}}
    pool: dict[str, Mapping] = {}
    for stage in ("P2", "P4", "PT"):
        for method, rows in ((stages.get(stage) or {}).get("per_id") or {}).items():
            pool.setdefault(method, rows)
    if msad is not None:
        try:
            if not isinstance(msad, Mapping):
                raise DecideError("MSAD 結果必須是物件")
            if msad.get("schema") not in (None, "s7-p4-msad-evaluation-v1"):
                issues.warn(where, f"schema={msad.get('schema')!r}，預期 s7-p4-msad-evaluation-v1")
            if msad.get("bootstrap_seed") not in (None, A5_SEED):
                issues.warn(where, f"結果檔 bootstrap_seed={msad['bootstrap_seed']}，P4-A5 規定 {A5_SEED}")
            per_id = get(msad, "per_id_metrics", where)
            if not isinstance(per_id, Mapping):
                raise DecideError("缺逐序列指標")
            for method, rows in per_id.items():
                if not isinstance(rows, Mapping) or not rows or (ctx.phase1_oof and set(rows) != set(ctx.phase1_oof)):
                    raise DecideError(f"{method} 共同集合不符")
                for sid, values in rows.items():
                    finite((values or {}).get("VUS-PR"), f"{where}.per_id_metrics.{method}.{sid}")
                if method in pool:  # MSAD 檔也帶 B0／P2 時與階段結果逐條比對
                    ref = pool[method]
                    bad = [s for s in rows if s not in ref or abs(float(rows[s]["VUS-PR"]) - float(ref[s]["VUS-PR"])) > METRIC_TOL]
                    if bad or set(ref) != set(rows):
                        issues.warn(where, f"MSAD 檔的 {method} 與階段結果不一致（{len(bad)} 條；例 {(bad or ['集合不同'])[0]}）")
                else:
                    pool[method] = rows
            missing = [m for m in A5_METHODS if m not in per_id]
            if missing:
                issues.warn(where, f"MSAD 結果缺方法 {missing}")
        except (DecideError, AttributeError, TypeError) as exc:
            issues.warn(where, f"MSAD 結果不合法：{exc}")
            for method in A5_METHODS:
                pool.pop(method, None)
            out["loaded"] = False
    for label, left, right in A5_COMPARISONS:
        need = [name for name in (left, right) if name not in pool]
        if need or ctx.records is None:
            out["comparisons"][label] = {"status": "UNAVAILABLE",
                                         "need": [f"{n} 的逐序列 VUS-PR" for n in need]
                                         + ([] if ctx.records is not None else ["group_id（Phase 1 outer.oof 或 --records）"])}
            out["sensitivity"][label] = {"status": SENS_UNAVAILABLE, "need": out["comparisons"][label]["need"]}
            continue
        try:
            rc = recompute_contrast(pool, left, right, ctx.records, A5_SEED, f"{where}/{label}")
        except DecideError as exc:
            issues.warn(where, f"{label}: {exc}")
            out["comparisons"][label] = {"status": "UNAVAILABLE", "need": [str(exc)]}
            out["sensitivity"][label] = {"status": SENS_UNAVAILABLE, "need": [str(exc)]}
            continue
        rc.pop("samples", None)
        rc["status"] = "OK"
        reported = ((msad or {}).get("contrasts") or {}).get(f"{left}_minus_{right}") if isinstance(msad, Mapping) else None
        if reported is not None:
            sub = Issues()
            try:
                compare_recomputed(read_contrast(reported, f"{where}.contrasts.{label}", A5_SEED, sub), rc, label, sub)
            except DecideError as exc:
                sub.error(label, str(exc))
            for item in sub.items:
                issues.warn(where, f"MSAD 檔自報的 {label} 與重算不一致：{item['message']}")
            rc["reported_matches"] = not sub.errors
        out["comparisons"][label] = rc
        out["sensitivity"][label] = sensitivity(pool, left, right, A5_SEED, ctx, "MSAD／P4 結果", issues,
                                                f"{where} 敏感度 {label}")
    if isinstance(msad, Mapping) and isinstance(msad.get("per_id_metrics"), Mapping) \
            and "oracle" in msad["per_id_metrics"] and "B0" in pool and ctx.records is not None:
        try:
            rc = recompute_contrast(pool, "oracle", "B0", ctx.records, A5_SEED, f"{where}/oracle")
            rc.pop("samples", None)
            out["oracle_upper_bound"] = rc
        except DecideError as exc:
            issues.warn(where, f"oracle − B0: {exc}")

    def ok(label):
        c = out["comparisons"].get(label)
        return c if c and c.get("status") == "OK" else None

    out["flags"] = model_selection_flags(ok("P4-ROUTE − MSAD-Vote"), ok("P4-ROUTE − MSAD-local"), ok("P4-ROUTE − OE"))
    out["note"] = ("獨立比較家族，不併入既有 Holm 家族；只影響主張範圍，不影響 P4 判定表與 EDB 選擇表；"
                   "整序列 oracle 只當上界")
    return out


def gates_by_family(label: str, arrays: Mapping[str, np.ndarray], ctx: Context, issues: Issues) -> dict:
    if ctx.family is None:
        return {"status": "UNAVAILABLE", "need": "stage4/data_manifests/dev_series_v1.csv（--manifest）"}
    if ctx.phase1_oof and set(arrays) != set(ctx.phase1_oof):
        raise DecideError("閘門 ID 不符 Phase 1 OOF")
    vectors, variances = {}, {}
    for sid, raw in arrays.items():
        if isinstance(raw, Mapping):
            raw = [raw[k] for k in GATE_NAMES[label]]
        matrix = np.asarray(raw, dtype=float)
        if matrix.ndim > 1:
            matrix = matrix.reshape(-1, matrix.shape[-1])
            variances[sid] = matrix.var(axis=0)
            matrix = matrix.mean(axis=0)
        vectors[sid] = matrix
    arrays = vectors
    widths = {np.asarray(v).reshape(-1).shape[0] for v in arrays.values()}
    if len(widths) != 1:
        issues.warn(f"閘門 {label}", "各序列的閘門向量長度不一致")
        return {"status": "UNAVAILABLE", "need": "各序列等長的閘門向量"}
    width = widths.pop()
    names = GATE_NAMES.get(label)
    if names is None or len(names) != width:
        issues.warn(f"閘門 {label}", f"未知標籤或寬度 {width} 與預期名稱不符；以 e0… 命名")
        names = tuple(f"e{i}" for i in range(width))
    lacking = sorted(set(arrays) - set(ctx.family))
    if lacking:
        issues.warn(f"閘門 {label}", f"{len(lacking)} 條沒有 family（例 {lacking[0]}），略過")
    by_family: dict[str, list[np.ndarray]] = {}
    for sid, values in arrays.items():
        v = np.asarray(values, dtype=float).reshape(-1)
        if not np.isfinite(v).all():
            issues.warn(f"閘門 {label}", f"{sid} 的閘門有非有限值，略過")
            continue
        if sid in ctx.family:
            by_family.setdefault(ctx.family[sid], []).append(v)
    table = {fam: {"n_series": len(rows), "mean": dict(zip(names, np.mean(rows, axis=0).tolist()))}
             for fam, rows in sorted(by_family.items(), key=lambda kv: (-len(kv[1]), kv[0]))}
    note = "每族各專家的平均權重（序列等權）；"
    if variances and len(variances) == len(arrays):
        note += "序列內逐欄變異的平均：" + str(dict(zip(names, np.mean(list(variances.values()), axis=0).tolist())))
    else:
        note += "只有逐序列平均，無法算逐欄權重在序列內的變異"
    return {"status": "OK", "experts": list(names), "by_family": table, "note": note}


# ---------------------------------------------------------------------------
# INCART 守衛（A8 第 3 點、A9）
# ---------------------------------------------------------------------------
INCART_CONTROLS = {"P2": ("P2", "P1"), "P3-RANK": ("P3-RANK", "P2"), "P3-PATH": ("P3-PATH", "P2"),
                   "P4-ROUTE": ("P4-ROUTE", "P2")}


def read_incart(data: Any, issues: Issues) -> dict[str, dict]:
    out = {key: {"status": UNAVAILABLE,
                 "reason": "未提供 INCART 轉移結果（A9：定義與結果齊備前一律 NOT_MET_UNAVAILABLE）"}
           for key in INCART_CONTROLS}
    if data is None:
        return out
    if not isinstance(data, Mapping):
        issues.error("INCART", "INCART 檔必須是以路徑為鍵的物件")
        return {key: {"status": ERROR, "reason": "INCART 檔格式錯誤"} for key in out}
    for key, (left, right) in INCART_CONTROLS.items():
        entry, where = data.get(key), f"INCART.{key}"
        if entry is None:
            continue
        try:
            if entry.get("available") is False or entry.get("status") == UNAVAILABLE:
                out[key] = {"status": UNAVAILABLE, "reason": str(entry.get("reason", "檔案標示為不可用"))}
                continue
            expected = f"{left} - {right}"
            if entry.get("contrast") is not None and entry["contrast"].replace("−", "-") != expected:
                raise DecideError(f"contrast={entry['contrast']!r}，A9 規定 {expected!r}")
            helper = entry.get("p5_db_bootstrap") if isinstance(entry.get("p5_db_bootstrap"), Mapping) else {}
            for side, name in (("left", left), ("right", right)):
                if helper.get(side) is not None and helper[side] != name:
                    raise DecideError(f"p5_db_bootstrap.{side}={helper[side]!r}，預期 {name!r}")
            if entry.get("unit") not in (None, "patient"):
                raise DecideError(f"unit={entry.get('unit')!r}，A9 規定病人等權")
            values = [finite(src[k], f"{where}.{k}") for src in (helper, entry)
                      for k in ("difference", "point_estimate") if k in src]
            if not values:
                issues.warn(where, "缺 difference／point_estimate")
                continue
            delta = values[0]
            if any(v != delta for v in values):
                raise DecideError("difference／point_estimate 不一致")
            n_units = helper.get("n_units", entry.get("n_units"))
            if n_units is not None:
                positive_int(n_units, f"{where}.n_units")
            if "full_pool_final_model" not in entry or "seeds" not in entry:
                issues.warn(where, "缺 full_pool_final_model／seeds，無法核對 A9「全池最終模型、3 種子平均」")
                continue
            else:
                if entry["full_pool_final_model"] is not True:
                    raise DecideError("A9 規定兩邊都用全池最終模型")
                if sorted(entry["seeds"]) != TRAINING_SEEDS:
                    raise DecideError(f"seeds={entry['seeds']}，A9 規定 {TRAINING_SEEDS}")
            row = {"status": MET if delta >= -0.020 else NOT_MET, "delta": delta,
                   "reason": f"{left} − {right} = {delta:+.4f}（門檻 ≥ −.020）"}
            if entry.get("vs_B0") is not None:
                row["vs_B0"] = finite(entry["vs_B0"], where + ".vs_B0")
                row["reason"] += f"；相對 B0 {row['vs_B0']:+.4f}"
            else:
                issues.warn(where, "缺相對 B0 的描述性差值 vs_B0")
            out[key] = row
        except DecideError as exc:
            issues.error(where, str(exc))
            out[key] = {"status": ERROR, "reason": str(exc)}
        except (AttributeError, TypeError) as exc:
            issues.error(where, f"結構錯誤：{exc}")
            out[key] = {"status": ERROR, "reason": "結構錯誤"}
    return out


# ---------------------------------------------------------------------------
# 跨檔一致性
# ---------------------------------------------------------------------------
def cross_check(stages: Mapping[str, Mapping], issues: Issues) -> None:
    methods = {"P2": ("P2", "P1", "B0"), "P3": ("P2", "P1", "B0"), "P4": ("P2", "B0", "P4-ROUTE"),
               "PT": ("P2", "B0", "P4-ROUTE")}
    reference: dict[str, tuple[str, Mapping]] = {}
    for stage, names in methods.items():
        per_id = (stages.get(stage) or {}).get("per_id")
        if not per_id:
            continue
        for method in names:
            rows = per_id.get(method)
            if rows is None:
                continue
            if method not in reference:
                reference[method] = (stage, rows)
                continue
            ref_stage, ref = reference[method]
            if set(ref) != set(rows):
                issues.error("跨檔", f"{method}：{ref_stage} 與 {stage} 的共同有效集合不同")
                continue
            bad = [sid for sid in ref if abs(float(ref[sid]["VUS-PR"]) - float(rows[sid]["VUS-PR"])) > METRIC_TOL]
            if bad:
                issues.error("跨檔", f"{method}：{ref_stage} 與 {stage} 的逐序列 VUS-PR 有 {len(bad)} 條不同（例 {bad[0]}）")


# ---------------------------------------------------------------------------
# EDB 選擇表（A8 順序）
# ---------------------------------------------------------------------------
def _cond(status: str, detail: str) -> dict:
    return {"status": status, "detail": detail}


def _row_status(conditions: Mapping[str, Mapping]) -> str:
    states = [c["status"] for c in conditions.values()]
    if any(s in (NOT_MET, UNAVAILABLE) for s in states):
        return NOT_MET
    if any(s in (ERROR, MISSING) for s in states):
        return "UNDETERMINED"
    return MET


def _path_conditions(loaded: bool, decision: str | None, verified: str | None, effective: str,
                     b0: Mapping | None, incart: Mapping, label: str) -> dict:
    if not loaded:
        miss = _cond(MISSING, f"{label} 結果缺失")
        return {"a": miss, "b": miss, "c": miss, "d": _cond(incart["status"], incart["reason"])}
    if decision is None or verified != "OK":
        a = _cond(ERROR, f"判定無法核對（重算 {decision}）")
    else:
        a = _cond(MET if decision == effective else NOT_MET, f"重算判定 {decision}")
    if b0 is None:
        b = c = _cond(ERROR, "缺 系統 − B0 對比或含 NaN")
    else:
        ov, ucr = b0["overall"], b0["strata"]["UCR"]
        layer = "、".join(f"{s} {b0['strata'][s]['delta']:+.4f}" for s in STRATA)
        b = _cond(MET if combination_effective_vs_b0(b0) else NOT_MET,
                  f"− B0 = {ov['delta']:+.4f} [{ov['lo']:+.4f}, {ov['hi']:+.4f}]；{layer}")
        c = _cond(MET if ucr_guard_vs_b0(b0) else NOT_MET, f"UCR − B0 = {ucr['delta']:+.4f}，CI 下界 {ucr['lo']:+.4f}")
    return {"a": a, "b": b, "c": c, "d": _cond(incart["status"], incart["reason"])}


def selection_table(phase1: Mapping, p2: Mapping, p3: Mapping, p4: Mapping, incart: Mapping,
                    issues: Issues) -> dict:
    combo = phase1.get("final_combination")
    combo_text = combo if combo is not None else "（Phase 1 未驗證）"
    rows = []
    for arm in P3_ARMS:
        arm_row = (p3.get("arms") or {}).get(arm) or {}
        cond = _path_conditions(bool(p3.get("loaded")), arm_row.get("decision"), arm_row.get("verified"),
                                "P3_EFFECTIVE", arm_row.get("b0"), incart[arm], "P3")
        cond["a"]["detail"] += "（含 Holm）"
        rows.append({"path": arm, "system": f"Phase 1 最終組合（{combo_text}）＋{arm} 讀出", "conditions": cond})
    rows.append({"path": "P4-ROUTE",
                 "system": "P4-ROUTE 系統（B0、R1a、R1b-x30、R1b-k3、R2、T7 六個分數專家＋APP 的逐欄路由）",
                 "conditions": _path_conditions(bool(p4.get("loaded")), p4.get("decision"), p4.get("verified"),
                                                "P4_EFFECTIVE", p4.get("b0"), incart["P4-ROUTE"], "P4")})
    p2_system = ("B0＋外觀專家的閘控讀出（P2 系統）" if combo == "B0"
                 else f"Phase 1 最終組合（{combo_text}）＋Phase 2 讀出")
    rows.append({"path": "P2", "system": p2_system,
                 "conditions": _path_conditions(bool(p2.get("loaded")), p2.get("decision"), p2.get("verified"),
                                                "READOUT_EFFECTIVE", p2.get("b0"), incart["P2"], "P2")})
    if not phase1.get("loaded") or phase1.get("verified") != "OK":
        p1a = p1b = _cond(ERROR if phase1.get("loaded") else MISSING, "Phase 1 結果缺失或無法核對")
    else:
        dec = phase1["decision"]
        p1a = _cond(MET if dec in ("POSITIVE_SMALL", "COMBINATION_EFFECTIVE") else NOT_MET,
                    f"Phase 1 判定 {dec}（需至少 POSITIVE_SMALL）")
        p1b = _cond(MET if combo != "B0" else NOT_MET, f"最終組合 = {combo}")
    rows.append({"path": "P1", "system": f"Phase 1 最終組合（{combo_text}）", "conditions": {"a": p1a, "b": p1b}})
    for row in rows:
        row["status"] = _row_status(row["conditions"])

    stop = bool(issues.errors) or any(r["status"] == "UNDETERMINED" for r in rows)
    if stop:
        provisional = None
        for row in rows:
            if row["status"] == "UNDETERMINED":
                break
            if row["status"] == MET:
                provisional = row["path"]
                break
        outcome = {"result": "STOP", "system": None,
                   "explanation": "第 0 列：前置結果缺失、無法驗證或輸入不合法 → 停止（不當成負結果，也不人工填入通過）",
                   "provisional_first_met_path_no_force": provisional}
    else:
        selected = next((r for r in rows if r["status"] == MET), None)
        if selected is None:
            outcome = {"result": "BLOCKED", "system": None,
                       "explanation": "P3-RANK、P3-PATH、P4-ROUTE、P2、P1 都不成立 → BLOCKED，EDB 保持封存"}
        else:
            follow = ("走 P1 列：MDD 用 Phase 1 最終組合 − B0 的 DEV 組差值（原規格）" if selected["path"] == "P1"
                      else "A6「走第 1 列時」適用：全池最終模型、3 種子、EDB 45 段推論契約、計分器與收據整套重新綁定、"
                           "MDD 用該系統 − B0 的 DEV 組差值、對實際受測系統做 READY_TO_SCORE")
            outcome = {"result": "SELECTED", "path": selected["path"], "system": selected["system"],
                       "explanation": "依固定順序取第一個成立者（不依點估計大小挑選）", "follow_up": follow}
    return {"order": ["STOP", *P3_ARMS, "P4-ROUTE", "P2", "P1", "BLOCKED"], "rows": rows, "outcome": outcome}


# ---------------------------------------------------------------------------
# 組裝
# ---------------------------------------------------------------------------
def run(*, phase1: Any, p2: Any, p3: Any, p4: Any, pt: Any = None, incart: Any = None, msad: Any = None,
        records: Mapping | None = None, family: Mapping | None = None, headroom: Any = None,
        gates: Mapping[str, Mapping[str, np.ndarray]] | None = None, recompute: bool = True,
        family_source: str = "dev_series_v1.csv") -> dict:
    issues = Issues()
    ph = evaluate_phase1(phase1, issues)
    p1_records, p1_values = None, None
    if phase1 is not None:
        got = _safe(issues, "Phase1.outer.oof", records_from_phase1, phase1)
        if got:
            p1_records, p1_values = got
    if records is None:
        records = p1_records
    elif p1_records is not None:
        bad = [sid for sid in set(records) & set(p1_records) if records[sid] != p1_records[sid]]
        if bad:
            issues.error("records", f"{len(bad)} 條的 group_id／stratum 與 Phase 1 outer.oof 不同（例 {sorted(bad)[0]}）")
    if records is None:
        issues.warn("重算", "沒有 group_id／stratum（Phase 1 outer.oof 或 --records）：不重算 CI，敏感度不可用")
    elif not recompute:
        issues.info("重算", "--no-recompute：不從逐序列值重算估計值與 CI")
    if family is None:
        issues.warn("資料族", "沒有資料族清單：拿掉 OPPORTUNITY 的敏感度與閘門按族彙整都不可用")
    ctx = Context(records=records, family=family, phase1_oof=p1_values, recompute=recompute,
                  family_source=family_source)
    stages = {}
    descriptive = {}
    for name, source, evaluator, arms in (
        ("P2", p2, evaluate_p2, ("P2", "APP", "gate-only")),
        ("P3", p3, evaluate_p3, P3_ARMS),
        ("P4", p4, evaluate_p4, ("P4-ROUTE", "P4-SERIES")),
        ("PT", pt, evaluate_pt, ("P4-ROUTE+PT",)),
    ):
        stage = _safe(issues, name, evaluator, source, issues, ctx) or {"loaded": False}
        stages[name] = stage
        if not stage.get("loaded"):
            continue
        for arm in arms:
            try:
                metrics = stage["per_id"][arm]
                ap = {sid: finite(row["AUC-PR"], arm) for sid, row in metrics.items()}
                groups = {}
                for sid, value in ap.items():
                    groups.setdefault(records[sid]["group_id"], []).append(value)
                budget = source["candidate_budget_p1_percent" if name == "P3" else "candidate_budget_p1"]
                macro = budget[arm]["group_macro"]
                descriptive[arm] = {"AP": float(np.mean([np.mean(v) for v in groups.values()])),
                                    "recall": finite(macro["event_recall_p1"], arm),
                                    "long": macro["long_event_recall_p1"]}
            except (KeyError, AttributeError, TypeError, ValueError) as exc:
                issues.warn(arm, f"AP／1% 事件召回或長事件資料缺失或無效：{exc}")
    s2, s3, s4, spt = stages.values()
    if incart is None:
        incart = {}
        for name, source in (("P2", p2), ("P4-ROUTE", p4)):
            if isinstance(source, Mapping) and "incart_transfer" in source:
                incart[name] = source["incart_transfer"]
        if isinstance(p3, Mapping) and isinstance(p3.get("incart_transfer"), Mapping):
            incart.update({a: p3["incart_transfer"].get(a) for a in P3_ARMS})
    inc = read_incart(incart, issues)
    cross_check({"P2": s2, "P3": s3, "P4": s4, "PT": spt}, issues)
    a5 = evaluate_a5(msad, {"P2": s2, "P4": s4, "PT": spt}, ctx, issues) if s4.get("loaded") else None
    if a5 is not None:
        s4["a5_flags"] = a5["flags"]
        s4["claim"] = claim_p4(s4.get("decision"), s4.get("secondary") or {}, s4.get("flag"), a5["flags"])
    reference = headroom_reference(s4, headroom, issues) if s4.get("loaded") else None
    gates = dict(gates or {})
    for label, src in (("P2", p2), ("P3-PATH", p3), ("P4-ROUTE", p4), ("P4-ROUTE+PT", pt)):
        if isinstance(src, Mapping):
            for key in ("per_id_gate_weights", "gate_weights", "path_gate_weights", "gates_by_arm"):
                raw = src.get(key)
                if isinstance(raw, Mapping):
                    for arm in (label, "P4-SERIES") if label == "P4-ROUTE" else (label,):
                        data = raw.get(arm, raw if arm == label else None)
                        if isinstance(data, Mapping) and data and set(data) == set(p1_records or {}):
                            gates.setdefault(arm, data)
    gate_tables = {}
    for label, arrays in gates.items():
        try:
            gate_tables[label] = gates_by_family(label, arrays, ctx, issues)
        except (ValueError, TypeError, KeyError) as exc:
            issues.warn(label, f"閘門權重無法彙整：{exc}")
    table = selection_table(ph, s2, s3, s4, inc, issues)
    return {"schema": "s7-decide-v1", "phase1": ph, "P2": s2, "P3": s3, "P4": s4, "PT": spt, "incart": inc,
            "p4_reference_line": reference, "p4_a5": a5, "gates_by_family": gate_tables, "edb_selection": table,
            "descriptive": descriptive, "issues": issues.items}


# ---------------------------------------------------------------------------
# 輸出
# ---------------------------------------------------------------------------
def _fmt(s: Mapping | None) -> str:
    if s is None:
        return "—"
    return f"{s['delta']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def _cells(c: Mapping | None) -> list[str]:
    if c is None:
        return ["缺／無效"] + ["—"] * len(STRATA)
    strata = c.get("strata") or {}
    return [_fmt(c["overall"])] + [_fmt(strata.get(s)) if strata else "—" for s in STRATA]


def _sens_line(label: str, s: Mapping) -> str:
    if s.get("status") == "OK":
        return (f"| {label}，拿掉 {HELD_OUT_FAMILY}（{s['n_removed']} 條；n={s['n_series']}，{s['n_groups']} 組） | "
                f"{_fmt(s)} | — | — | — |")
    return f"| {label}，拿掉 {HELD_OUT_FAMILY} | **{SENS_UNAVAILABLE}**：需要 " + "；".join(s.get("need", [])) + " | — | — | — |"


def _consistency_lines(c: Mapping | None) -> list[str]:
    if not c:
        return []
    lines = [f"- 與 Phase 1 outer.oof 逐序列比對（{'/'.join(c['methods'])}，容差 {PHASE1_TOL:g}）：**{c['status']}**"]
    for m in c["mismatches"]:
        if "missing" in m:
            lines.append(f"  - {m['method']} {m['id']}：{m['missing']} 缺序列")
            continue
        lines.append(f"  - {m['method']} {m['id']}：結果檔 {m['result_file']:.12f}，Phase 1 {m['phase1_oof']:.12f}"
                     f"（差 {m['abs_diff']:.3g}）")
    return lines


HEADER = ["| 比較 | 全體 Δ [95% CI] | UCR | TSB-MULTI | TSB-SINGLE |", "|---|---|---|---|---|"]


def render_markdown(result: Mapping) -> str:
    L = ["# S7 決策總表（decide.py）", ""]
    ph = result["phase1"]
    L += ["## Phase 1", ""]
    if ph.get("decision"):
        L.append(f"- 外折組合 − B0：{ph['delta']:+.4f} [{ph['lo']:+.4f}, {ph['hi']:+.4f}]；"
                 + "、".join(f"{s} {ph['strata'][s]:+.4f}" for s in STRATA))
        L.append(f"- 判定（重算）{ph['decision']}；結果檔 {ph.get('file_decision')}；最終組合 {ph['final_combination']}")
    else:
        L.append("- 缺失或無法核對")
    L.append("")

    def stage_block(title, primary_label, stage):
        L.extend([f"## {title}", ""])
        if not stage.get("loaded"):
            L.extend(["- 結果檔未提供", ""])
            return
        if stage.get("disclosure"):
            L.extend([f"> {stage['disclosure']}", ""])
        L.extend(HEADER)
        L.append(f"| **主要** {primary_label} | " + " | ".join(_cells(stage.get("primary"))) + " |")
        for label, c in (stage.get("secondary") or {}).items():
            L.append(f"| {label}（次要） | " + " | ".join(_cells(c)) + " |")
        for key, control in stage.get("controls", {}).items():
            if control["status"] != "OK":
                L.append(f"| {key} | {control['status']} | — | — | — |")
            for metric in ("VUS-PR", "AUC-PR"):
                if metric in control:
                    L.append(f"| {key}：{control['label']} ({metric}) | " + " | ".join(_cells(control[metric])) + " |")
        for label, s in (stage.get("sensitivity") or {}).items():
            L.append(_sens_line(label, s))
        L.append("")
        L.append(f"- 判定（依預登記重算）：**{stage.get('decision')}**；結果檔：{stage.get('file_decision')}；"
                 f"核對：{stage.get('verified')}")
        if stage.get("flag"):
            L.append(f"- **{stage['flag']}**：{FAMILY_NOTE[stage['flag']]}")
        L.extend(_consistency_lines(stage.get("phase1_consistency")))
        L.append(f"- 主張範圍：{stage.get('claim')}")
        if stage.get("tail_flips"):
            L.append(f"- A3 尾段告警翻轉：{stage['tail_flips']}")
        if stage.get("gate_note"):
            L.append(f"- 閘門權重：{stage['gate_note']}")
        L.append("")

    stage_block("P2（監督式閘控讀出）", "P2 − P1", result["P2"])
    p3 = result["P3"]
    L.extend(["## P3（兩臂 Holm 家族）", ""])
    if not p3.get("loaded"):
        L.extend(["- 結果檔未提供", ""])
    else:
        L.extend(HEADER)
        for arm, row in p3["arms"].items():
            L.append(f"| **主要** {arm} − P2 | " + " | ".join(_cells(row.get("primary"))) + " |")
            for label, c in (row.get("secondary") or {}).items():
                L.append(f"| {label}（次要） | " + " | ".join(_cells(c)) + " |")
            for label, s in (row.get("sensitivity") or {}).items():
                L.append(_sens_line(label, s))
        L.append("")
        for arm, row in p3["arms"].items():
            h = row.get("holm") or {}
            L.append(f"- {arm}：raw p {row.get('raw_p')}；Holm 調整後 {h.get('holm_adjusted_p')}；"
                     f"拒絕 {h.get('holm_reject_alpha_0_05')}；判定（重算）**{row.get('decision')}**；"
                     f"結果檔 {row.get('file_decision')}；核對 {row.get('verified')}")
            if row.get("flag"):
                L.append(f"  - **{row['flag']}**：{FAMILY_NOTE[row['flag']]}")
            L.append(f"  - 主張範圍：{row.get('claim')}")
        L.extend(_consistency_lines(p3.get("phase1_consistency")))
        L.append(f"- 閘門權重：{p3.get('gate_note')}")
        L.append("")
    stage_block("P4-ROUTE", "P4-ROUTE − P2", result["P4"])
    ref = result.get("p4_reference_line")
    if ref:
        L.extend(["### P4 參照線（P4-A4；只描述，不影響判定）", ""])
        if ref.get("status") != "OK":
            L.append(f"- 不可用：需要 {ref.get('need')}")
        else:
            if "route_minus_B0" in ref:
                L.append(f"- P4-ROUTE − B0 = {ref['route_minus_B0']:+.4f}；為 oracle 的 **{ref['oracle_fraction']:.1%}**")
            for name, value in ref["references"].items():
                diff = (ref.get("versus_simple_rules") or {}).get(name)
                L.append(f"  - {name}：{value:+.4f}" + ("" if diff is None else f"（ROUTE − B0 減此值 = {diff:+.4f}）"))
            if "route_minus_B0_without_OPPORTUNITY" in ref:
                L.append(f"- 拿掉 {HELD_OUT_FAMILY}：ROUTE − B0 = {ref['route_minus_B0_without_OPPORTUNITY']:+.4f}；"
                         f"oracle {ref['references_without_OPPORTUNITY']['oracle']:+.4f}；"
                         f"比例 {ref['oracle_fraction_without_OPPORTUNITY']:.1%}")
            L.append("- 參照（拿掉 OPPORTUNITY）：" + "、".join(
                f"{k} {v:+.4f}" for k, v in ref["references_without_OPPORTUNITY"].items()))
            L.append(f"- {ref['note']}")
        L.append("")
    a5 = result.get("p4_a5")
    if a5:
        L.extend([f"### P4-A5：MSAD 公平復現與不訓練基準（seed {a5['seed']}；只影響主張範圍）", ""])
        if not a5.get("loaded"):
            L.append("- MSAD 結果未提供或不合法（--msad）；需要 MSAD-Vote、MSAD-Avg3、MSAD-local、OE、OE+PT、P2+PT 的逐序列 VUS-PR")
        L.extend(HEADER)
        for label, c in a5["comparisons"].items():
            if c.get("status") == "OK":
                L.append(f"| {label} | " + " | ".join(_cells(c)) + " |")
            else:
                L.append(f"| {label} | 不可用：需要 " + "；".join(c.get("need", [])) + " | — | — | — |")
        for label, s in a5["sensitivity"].items():
            L.append(_sens_line(label, s))
        if a5.get("oracle_upper_bound"):
            L.append(f"| oracle − B0（只當上界） | " + " | ".join(_cells(a5["oracle_upper_bound"])) + " |")
        L.append("")
        for flag in a5["flags"]:
            L.append(f"- **{flag}**：{A5_TEXT[flag]}")
        L.append(f"- {a5['note']}")
        L.append("")
    if result["PT"].get("loaded"):
        stage_block("P4-ROUTE+PT（P4-A2；不進 EDB）", "PT − P4-ROUTE", result["PT"])

    if result.get("descriptive"):
        L.extend(["## 描述性指標（組等權）", "", "| 臂 | AP (AUC-PR) | 1% 事件召回 | 長事件召回 |", "|---|---|---|---|"])
        for arm, values in result["descriptive"].items():
            L.append(f"| {arm} | {values['AP']:.4f} | {values['recall']:.4f} | {values['long']} |")
        L.append("")
    if result.get("gates_by_family"):
        L.extend(["## 閘門權重按資料族（只報告）", ""])
        for label, g in result["gates_by_family"].items():
            if g.get("status") != "OK":
                L.append(f"- {label}：不可用，需要 {g.get('need')}")
                continue
            L.append(f"### {label}")
            L.append("| 資料族 | n | " + " | ".join(g["experts"]) + " |")
            L.append("|---|---|" + "---|" * len(g["experts"]))
            for fam, row in g["by_family"].items():
                L.append(f"| {fam} | {row['n_series']} | " + " | ".join(f"{row['mean'][e]:.3f}" for e in g["experts"]) + " |")
            L.append(f"- {g['note']}")
            L.append("")

    L.extend(["## INCART 守衛（A9）", "", "| 路徑 | 狀態 | 說明 |", "|---|---|---|"])
    for key, row in result["incart"].items():
        L.append(f"| {key} | {row['status']} | {row['reason']} |")
    L.append("")

    table = result["edb_selection"]
    L.extend(["## EDB 選擇表（A8 順序：STOP → P3-RANK → P3-PATH → P4-ROUTE → P2 → P1 → BLOCKED）", "",
              "| 順序 | 路徑 | (a) | (b) | (c) | (d) | 列判定 |", "|---|---|---|---|---|---|---|"])
    out = table["outcome"]
    L.append(f"| 0 | 停止（前置缺失／無法驗證／不合法） | | | | | {'**觸發**' if out['result'] == 'STOP' else '未觸發'} |")
    for i, row in enumerate(table["rows"], start=1):
        cells = ["" if row["conditions"].get(k) is None
                 else f"{row['conditions'][k]['status']}：{row['conditions'][k]['detail']}" for k in "abcd"]
        L.append(f"| {i} | {row['path']} | " + " | ".join(cells) + f" | {row['status']} |")
    L.append(f"| {len(table['rows']) + 1} | BLOCKED | | | | | {'選中' if out['result'] == 'BLOCKED' else ''} |")
    L.append("")
    if out["result"] == "SELECTED":
        L += [f"**EDB 受測系統：{out['path']} → {out['system']}**", f"- {out['explanation']}", f"- {out['follow_up']}"]
    elif out["result"] == "BLOCKED":
        L.append(f"**EDB：BLOCKED**；{out['explanation']}")
    else:
        L.append(f"**EDB：停止**；{out['explanation']}")
        if out.get("provisional_first_met_path_no_force"):
            L.append(f"- （僅供參考、不具效力）若補齊缺漏且數字不變，依序第一個成立的是 {out['provisional_first_met_path_no_force']}")
    L.extend(["", "## 問題清單", ""])
    if not result["issues"]:
        L.append("- 無")
    for item in result["issues"]:
        L.append(f"- **{item['level']}** [{item['where']}] {item['message']}")
    L.append("")
    return "\n".join(L)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items() if k not in ("per_id", "samples")}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S7 P2／P3／P4 判定重新核對與 EDB 選擇表")
    parser.add_argument("--phase1", type=Path, default=DEFAULT_PHASE1, help="Phase 1 s7_a4_result.json")
    parser.add_argument("--p2", type=Path, help="s7_p2_oof_evaluation.json")
    parser.add_argument("--p3", type=Path, help="s7_p3_oof_evaluation.json")
    parser.add_argument("--p4", type=Path, help="s7_p4_oof_evaluation.json")
    parser.add_argument("--pt", type=Path, help="s7_p4_pt_oof_evaluation.json（選用；不進 EDB）")
    parser.add_argument("--msad", type=Path, action="append", help="P4-A5 逐序列 JSON 或寬／長 CSV；可重複")
    parser.add_argument("--incart", type=Path, help="INCART 轉移結果（格式見 README）；缺 → NOT_MET_UNAVAILABLE")
    parser.add_argument("--records", type=Path, help="覆寫 id,group_id,stratum（預設取自 Phase 1 outer.oof）")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="資料族清單（id,family）")
    parser.add_argument("--headroom", type=Path, default=DEFAULT_HEADROOM, help="ROUTING_HEADROOM_ANALYSIS.json")
    parser.add_argument("--gates", action="append", default=[], metavar="LABEL=NPZ",
                        help="逐序列閘門 npz（例 P4-ROUTE=.../gate_weights.npz）；可重複")
    parser.add_argument("--no-recompute", action="store_true", help="不從逐序列值重算 CI（只核對判定邏輯）")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--md-out", type=Path)
    args = parser.parse_args(argv)

    load_errors: list[str] = []
    load_warnings: list[str] = []

    def maybe(path: Path | None, label: str, *, optional: bool = False) -> Any:
        if path is None:
            return None
        try:
            return load_json(path)
        except (OSError, json.JSONDecodeError) as exc:
            (load_warnings if optional else load_errors).append(f"{label}: 讀取失敗 {exc}")
            return None

    inputs = {name: maybe(getattr(args, name), name) for name in ("phase1", "p2", "p3", "p4", "pt", "incart")}
    headroom = maybe(args.headroom, "headroom", optional=True)
    msad = None
    if args.msad is not None:
        try:
            for path in args.msad:
                part = load_msad(path)
                if msad is None:
                    msad = part
                    continue
                for method, rows in part["per_id_metrics"].items():
                    if msad["per_id_metrics"].setdefault(method, rows) != rows:
                        raise DecideError(f"MSAD 檔案間 {method} 不一致")
        except (OSError, KeyError, ValueError, AttributeError, TypeError) as exc:
            msad = None
            load_warnings.append(f"msad: 讀取失敗 {exc}")
    records = None
    if args.records is not None:
        try:
            records = load_records(args.records)
        except (OSError, DecideError, KeyError, json.JSONDecodeError) as exc:
            load_errors.append(f"records: {exc}")
    family = None
    try:
        family = load_family(args.manifest)
    except (OSError, DecideError) as exc:
        load_warnings.append(f"manifest: {exc}")
    gates = {}
    for spec in args.gates:
        label, _, path = spec.partition("=")
        try:
            with np.load(path, allow_pickle=False) as archive:
                gates[label] = {sid: np.asarray(archive[sid]) for sid in archive.files}
        except (OSError, ValueError) as exc:
            load_warnings.append(f"gates {label}: {exc}")
    result = run(phase1=inputs["phase1"], p2=inputs["p2"], p3=inputs["p3"], p4=inputs["p4"], pt=inputs["pt"],
                 incart=inputs["incart"], msad=msad, records=records, family=family, headroom=headroom, gates=gates,
                 recompute=not args.no_recompute, family_source=str(args.manifest.name))
    for message in load_warnings:
        result["issues"].append({"level": "WARN", "where": "讀檔", "message": message})
    for message in load_errors:
        result["issues"].append({"level": "ERROR", "where": "讀檔", "message": message})
    if load_errors and result["edb_selection"]["outcome"]["result"] != "STOP":
        result["edb_selection"]["outcome"] = {"result": "STOP", "system": None,
                                              "explanation": "第 0 列：輸入檔讀取失敗 → 停止",
                                              "provisional_first_met_path_no_force": None}
    text = render_markdown(result)
    print(text)
    if args.json_out:
        args.json_out.write_text(json.dumps(_jsonable(result), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")
    if args.md_out:
        args.md_out.write_text(text, encoding="utf-8")
    return 2 if result["edb_selection"]["outcome"]["result"] == "STOP" else 0


if __name__ == "__main__":
    sys.exit(main())
