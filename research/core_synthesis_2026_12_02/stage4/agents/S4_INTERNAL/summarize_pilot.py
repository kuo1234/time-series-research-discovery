#!/usr/bin/env python3
"""Pre-registered group-paired pilot contrasts, CIs, and rank summaries."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SEED = 202712070402
B = 10_000


def paired_group_bootstrap(frame, delta_col, seed):
    group_values = frame.groupby("group", sort=True)[delta_col].mean().dropna().to_numpy(float)
    if len(group_values) == 0:
        return {"n_groups": 0, "mean": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    boot = np.empty(B, dtype=float)
    for i in range(B):
        boot[i] = rng.choice(group_values, size=len(group_values), replace=True).mean()
    return {
        "n_groups": int(len(group_values)),
        "mean": float(group_values.mean()),
        "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "bootstrap_seed": seed,
        "bootstrap_reps": B,
    }


def compare(df, label, subset, a, b, seed):
    part = df.loc[subset].copy()
    part["delta"] = part[a] - part[b]
    result = paired_group_bootstrap(part, "delta", seed)
    result.update({
        "comparison": label,
        "n_series": int(len(part)),
        "stratum_counts": part.stratum.value_counts().to_dict(),
    })
    return result


def rank_means(df):
    pool = [
        "INTERNAL_trajectory|VUS_PR",
        "RAW_k3|VUS_PR",
        "RAW_x30|VUS_PR",
        "PCW_k3|VUS_PR",
    ]
    ranks = df[pool].apply(lambda row: rankdata(-row.to_numpy(float), method="average"), axis=1)
    rank_frame = pd.DataFrame(ranks.tolist(), index=df.index, columns=pool)
    rank_frame["group"] = df["group"]
    per_group = rank_frame.groupby("group", sort=True)[
        ["INTERNAL_trajectory|VUS_PR", "RAW_x30|VUS_PR"]
    ].mean()
    values = per_group.to_numpy(float)
    rng = np.random.default_rng(SEED + 10)
    sampled = rng.integers(0, len(values), size=(B, len(values)))
    sampled_values = values[sampled]
    boot = sampled_values.mean(axis=1)
    boot_delta = (sampled_values[:, :, 0] - sampled_values[:, :, 1]).mean(axis=1)
    out = {}
    for i, method in enumerate(per_group.columns):
        out[method] = {
            "mean_group_rank": float(values[:, i].mean()),
            "ci95": [float(np.quantile(boot[:, i], 0.025)), float(np.quantile(boot[:, i], 0.975))],
            "pool": pool,
        }
    out["paired_difference_INTERNAL_minus_RAW_x30"] = {
        "mean_group_rank_delta": float((values[:, 0] - values[:, 1]).mean()),
        "ci95": [float(np.quantile(boot_delta, 0.025)), float(np.quantile(boot_delta, 0.975))],
        "interpretation": "negative favors INTERNAL_trajectory",
        "bootstrap_seed": SEED + 10,
        "bootstrap_reps": B,
    }
    return out


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--toys", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    df = pd.read_json(args.results, lines=True)
    main = "INTERNAL_trajectory|VUS_PR"
    all_mask = np.ones(len(df), dtype=bool)
    contrasts = [
        compare(df, "ALL: trajectory - RAW_k3", all_mask, main, "RAW_k3|VUS_PR", SEED),
        compare(df, "MULTI: trajectory - RAW_x30", df.stratum.eq("MULTI"), main, "RAW_x30|VUS_PR", SEED + 1),
        compare(df, "UCR: trajectory - PCW_k3", df.stratum.eq("UCR"), main, "PCW_k3|VUS_PR", SEED + 2),
    ]
    for i, stratum in enumerate(("MULTI", "UCR", "NONUCR"), start=3):
        contrasts.append(compare(
            df, f"{stratum}: trajectory - RAW_k3",
            df.stratum.eq(stratum), main, "RAW_k3|VUS_PR", SEED + i,
        ))
    for i, signal in enumerate(("attention_entropy", "high_norm"), start=6):
        col = f"INTERNAL_{signal}|VUS_PR"
        if col in df and df[col].notna().all():
            contrasts.append(compare(
                df, f"ALL: {signal} - RAW_k3",
                all_mask, col, "RAW_k3|VUS_PR", SEED + i,
            ))
    desc = {}
    for signal in ("trajectory", "attention_entropy", "high_norm"):
        col = f"INTERNAL_{signal}|VUS_PR"
        if col in df:
            part = df.assign(delta=df[col] - df["RAW_k3|VUS_PR"])
            desc[signal] = {
                "mean_vus_pr": float(df[col].mean()),
                "mean_delta_vs_RAW_k3": float(part.groupby("group").delta.mean().mean()),
                "n_series": int(df[col].notna().sum()),
            }
    metric_summary = {}
    metric_columns = [
        f"INTERNAL_{signal}|{metric}"
        for signal in ("trajectory", "attention_entropy", "high_norm")
        for metric in ("VUS_PR", "AUC_PR")
    ] + [f"{baseline}|VUS_PR" for baseline in ("RAW_k3", "RAW_x30", "PCW_k3")]
    for col in metric_columns:
        if col in df:
            valid = df.loc[df[col].notna(), ["group", col]]
            metric_summary[col] = {
                "n_series": int(len(valid)),
                "mean_series": float(valid[col].mean()),
                "median_series": float(valid[col].median()),
                "mean_group": float(valid.groupby("group")[col].mean().mean()),
            }
    ranks = rank_means(df)

    toy = pd.read_csv(args.toys)
    toy_traj = toy.pivot(index="source", columns="variant", values=main)
    toy_delta = (toy_traj["repeat5"] - toy_traj["single"]).dropna()
    toy_summary = {
        "per_source": {
            str(k): float(v) for k, v in toy_delta.items()
        },
        "mean_repeat5_minus_single": float(toy_delta.mean()) if len(toy_delta) else None,
        "n_sources_with_both_variants": int(len(toy_delta)),
        "expected_no_collapse": bool(
            len(toy_delta) == 3
            and toy_delta.mean() >= -0.05
            and int((toy_delta >= -0.05).sum()) >= 2
        ),
    }

    ledgers = []
    with open(args.ledger) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("agent") == "S4_INTERNAL":
                ledgers.append(row)
    forwards = sum(int(x.get("n_forward", 0)) for x in ledgers)
    expected_strata = {"MULTI": 27, "UCR": 10, "NONUCR": 3}
    stratum_counts = df.stratum.value_counts().to_dict()
    main_contrast = contrasts[0]
    complete_pilot = (
        len(df) == 40
        and df.group.nunique() == 40
        and stratum_counts == expected_strata
    )
    worth_expanding = (
        complete_pilot
        and forwards <= 25000
        and main_contrast["mean"] is not None
        and main_contrast["mean"] >= 0.02
        and main_contrast["ci95"][0] > 0
    )
    summary = {
        "n_series": int(len(df)),
        "n_groups": int(df.group.nunique()),
        "expected_pilot_complete": complete_pilot,
        "expected_stratum_counts": expected_strata,
        "stratum_counts": stratum_counts,
        "contrasts": contrasts,
        "descriptive_candidates_vs_RAW_k3": desc,
        "metric_summary": metric_summary,
        "rank_means": ranks,
        "toy": toy_summary,
        "toy_complete": len(toy) == 9,
        "forwards_total": int(forwards),
        "forward_budget": 25000,
        "within_budget": bool(forwards <= 25000),
        "ledger_entries": len(ledgers),
        "preregistered_expand_threshold": {
            "mean_delta_min": 0.02,
            "ci95_lower_min_exclusive": 0.0,
        },
        "recommend_expand_to_remaining_DEV_A": bool(worth_expanding),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    df.to_csv(out.with_name("pilot_results.csv"), index=False)
    pd.DataFrame(contrasts).to_csv(out.with_suffix(".contrasts.csv"), index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
