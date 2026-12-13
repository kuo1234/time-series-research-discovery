"""Summarize only after exact H0 parity and complete official evaluations."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

OUT = Path.home() / "geo_pilot/resolution_1212"
REF = OUT.parent / "headroom_a1_full"
ARMS = ["R0", "R1", "R2", "R3"]
SEED = 20261212


def collect():
    rows = []
    pool = pd.read_csv(OUT / "pool.csv")
    assert len(pool) == pool.series.nunique() == 511 and pool.group_id.nunique() == 381
    assert (pool.source_stem == "Stock").sum() == 20
    for r in pool.itertuples():
        name = r.series
        with np.load(OUT / f"scores/{name}.npz") as z, np.load(REF / f"scores/{name}.npz") as h:
            point_diff = float(np.max(np.abs(z["R0"] - h["H0_x30"])))
        data = json.loads((OUT / f"metrics/{name}.json").read_text())
        ref = json.loads((REF / f"metrics/{name}.json").read_text())
        assert data["event_lengths"] == ref["event_lengths"]
        item = dict(series=name, group=r.group_id, stratum=r.stratum, source=r.source_stem,
                    median=float(np.median(data["event_lengths"])), events=data["n_events"])
        for m, key in [("VUS-PR", "VUS-PR"), ("AP", "AUC-PR")]:
            if key == "VUS-PR":
                vus_diff = abs(data["metrics"]["R0"][key] - ref["metrics"]["H0_x30"][key])
                item.update(point_max_abs=point_diff, vus_abs=vus_diff,
                            parity_ok=point_diff <= 1e-5 and vus_diff <= 1e-6)
            for a in ARMS:
                value = data["metrics"][a][key]
                assert np.isfinite(value)
                item[m + a] = value
        rows.append(item)
    return pd.DataFrame(rows)


def summarize(d):
    grouped = d.groupby("group", sort=True)
    n = grouped.ngroups
    result = dict(series=len(d), groups=n, events=int(d.events.sum()))
    indices = np.random.default_rng(SEED).integers(n, size=(10000, n))
    for metric in ("VUS-PR", "AP"):
        x = grouped[[metric + a for a in ARMS]].mean().to_numpy()
        summary = dict(zip(ARMS, x.mean(0).tolist()))
        for i, j in [(1, 0), (2, 0), (3, 0), (2, 1), (2, 3)]:
            diff = x[:, i] - x[:, j]
            ci = np.quantile(diff[indices].mean(1), [.025, .975])
            summary[f"R{i}-R{j}"] = dict(delta=float(diff.mean()), ci95=ci.tolist())
        result[metric] = summary
    return result


def main():
    d = collect()
    clean = d.source != "Stock"
    short = d["median"] <= 16
    single = d["median"] == 1
    splits = {"P5": d, **{s: d[d.stratum == s] for s in ("UCR", "MULTI", "NONUCR")},
              "短": d[short], "長": d[~short], "中位數 1": d[single],
              "排除 Stock": d[clean], "MULTI 排除 Stock": d[clean & (d.stratum == "MULTI")],
              "短排除 Stock": d[clean & short], "中位數 1 排除 Stock": d[clean & single]}
    stats = {k: summarize(v) for k, v in splits.items() if len(v)}
    parity = dict(point_limit=1e-5, vus_limit=1e-6, point_max_abs=float(d.point_max_abs.max()),
                  vus_max_abs=float(d.vus_abs.max()), passed=int(d.parity_ok.sum()),
                  point_failed=int((d.point_max_abs > 1e-5).sum()),
                  vus_failed=int((d.vus_abs > 1e-6).sum()))
    print(parity)
    meta = dict(seed=SEED, bootstrap=10000, parity=parity, short_median_le=16,
                summaries=stats, per_series=d.to_dict("records"))
    (OUT / "RESOLUTION_REPORT.json").write_text(json.dumps(meta, ensure_ascii=False,
                                                         indent=2, allow_nan=False) + "\n")
    text = ["# S6 RESOLUTION：點分數時間解析度", "",
            f"P5 511 條／381 組。CPU R0 對 GPU HEADROOM A1 H0_x30：{parity['passed']}/511 通過兩項容差。"
            f"點分數最大絕對差 {parity['point_max_abs']:.12g}（門檻 1e-5，超標 {parity['point_failed']} 條），"
            f"VUS-PR 最大絕對差 {parity['vus_max_abs']:.12g}（門檻 1e-6，超標 {parity['vus_failed']} 條）。",
            "全部序列均納入。R1–R3 的基準均為同次 CPU R0，GPU 僅供一致性檢查。lab2 CPU 16 執行緒以 GEO 的 64 張批次、FP16 回捨、PCW shrinkage 0.1 及 E21 x30 重算，共用同一份 grid。",
            "", "## 拼接方式", "",
            "240 點窗，步距 60。15×15 grid 先沿列以 bilinear（align_corners=False）展至 240 列。"
            "R0（lab.readout）與 R1 在欄中心 7.5+16j 間線性插值，端點夾持，再取最高 60 列平均。"
            "W=240，resample 為恆等。R0 平均重疊窗，R1 取最大。",
            "R2／R3 改在原欄取最高 60 列平均，各欄分數填滿 16 點，再分別跨窗取最大／平均。"
            "規則窗欄界相位 0、12、8、4，等價於 4 點格；不足四窗時可能較粗，尾窗起點 T−240 依真實欄界切分。"
            "這是移除跨欄插值的檢查；R0 原可逐點變動，4 點格不代表新增獨立量測。",
            "", "## 估計", "",
            "沿用 headroom_eval → s4_metrics.evaluate_one 的 whole_series，TSB-AD AUC-PR 為 average precision。"
            "短／長按每條序列連續正標記事件長度中位數 ≤16／>16 點。先篩序列，再組內平均、組間等權。"
            "成對重抽組 10,000 次，seed 20261212，百分位 95% CI，未校正多重比較。排除 Stock 去掉 20 條。"]
    for metric in ("VUS-PR", "AP"):
        for keys in (["R1-R0", "R2-R0", "R3-R0"], ["R2-R1", "R2-R3"]):
            text += ["", f"### {metric}（差值及 95% CI）", "",
                     "|子集|序列／組|R0|" + "|".join(keys) + "|", "|" + "---|" * (3+len(keys))]
            for label, s in stats.items():
                m = s[metric]
                line = f"|{label}|{s['series']}/{s['groups']}|{m['R0']:.5f}|"
                for k in keys:
                    l, h = m[k]["ci95"]
                    line += f"{m[k]['delta']:+.5f} [{l:+.5f}, {h:+.5f}]|"
                text.append(line)
    text += ["", "R3−R0 與 R2−R1 分別固定平均與最大，檢查去插值；R1−R0 與 R2−R3 則檢查最大池化。"
             "子集含重疊組，不宜以各自 CI 判定交互作用。逐序列數值見同名 JSON。"]
    (OUT / "RESOLUTION_REPORT.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
