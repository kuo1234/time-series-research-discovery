> **Historical intermediate (index note added 2026-11-03).** This file records the B0 v1/v2 `STAGE_B_DATA_INSUFFICIENT` pause. It was **superseded** by amendment A2 (`runB/E_LAYER_B_AMENDMENT_A2.md`) and the final result `resultsB/E_LAYER_B_RESULT.md` (`STAGE_B_HARM`). The text below is kept unchanged.

# E-LAYER Stage B — status: `STAGE_B_DATA_INSUFFICIENT` (stopped by the pre-registered rule; no rendering, no scoring)

| Audit | kuo job | Candidates | DUP_READ | NO_VARIATION | Eligible | Eligible with labelled anomaly | Rule (≥ 10) |
|---|---|---|---|---|---|---|---|
| B0 v1 (sealed) | `fc62adf0` | 12 | 7 | 1 | 4 | 2 | insufficient |
| B0 v2 (amendment A1) | `0fa7fb4d` | 22 | 15 | 1 | 6 | 4 | **insufficient** |

Eligible after B0 v2:
- Labelled: NAB `machine_temperature_system_failure` and `rogue_agent_key_updown`; TSB-AD-U Stock `150_Stock_id_2` and
  `168_Stock_id_20`.
- Anomaly-free: NAB `art_daily_small_noise` and `art_noisy`.

Why so few:
- 5/7 NAB realKnownCause series are content duplicates of TSB-AD-U evaluation series already read in E-EXPAND
  (8-gram overlap ≥ 0.995).
- 10/12 non-eval Stock files share 43–82 % of their 8-grams with read Stock series.
- All non-eval NAB and SMD files in the TSB-AD-U zip are duplicates of read series or Tuning files.

Per amendment A1, **no further data source is added without an owner decision.** Stage A
(`STAGE_A_SIGNAL(B6)`, exploratory) therefore stands **unconfirmed**. No improvement claim is made for B6 beyond
the exploratory read data.

Candidate external sources for an owner decision (none downloaded or inspected):
1. SMD (Server Machine Dataset): channels of machines/metrics not included in TSB-AD-U, used as univariate series
   with the SMD interpretation labels.
2. KPI / AIOps-2018 univariate KPIs.
3. UCR Anomaly Archive series not present in TSB-AD-U.

All three would go through the same B0 content audit against the read universe.
