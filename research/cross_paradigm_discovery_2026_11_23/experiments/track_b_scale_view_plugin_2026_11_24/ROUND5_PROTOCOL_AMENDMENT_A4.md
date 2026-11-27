# Round 5 protocol amendment A4 — raw P-only gate and interpretation

**Amendment status:** sealed before Phase 0 and before any Round 5 quality metric.
**Base protocol:** [ROUND5_PROTOCOL.md](ROUND5_PROTOCOL.md), with [A1](ROUND5_PROTOCOL_AMENDMENT_A1.md), [A2](ROUND5_PROTOCOL_AMENDMENT_A2.md), and [A3](ROUND5_PROTOCOL_AMENDMENT_A3.md).

## Required raw P-only comparison

Amend the first `SCALE_VIEW_PLUGIN_MECHANISM_PASS` gate in the base protocol. The candidate's primary local-detail macro AP gain must be at least `+0.02` over each of `LMP_RAW`, `P_RAW`, and `P_CAL`, with the paired 95% bootstrap CI lower bound above zero for every comparison. The calibrated P-only arm remains required; it does not substitute for the raw P-only baseline. All other frozen margins and gates remain in force.

## Scope of the interaction contrast

Report `AP(S11)-AP(S10)-AP(S01)+AP(S00)` as the preregistered factorial score contrast, alongside the paired gains over both constituent arms. Since support `C` is calculated from excess `E`, this contrast is an operational attribution check for this fixed score construction; do not interpret it as a general causal interaction or as evidence that scale and views are independent factors.

In every pairwise support calculation, “exclude the target view” means that each pair has distinct endpoints `v != w`; do not remove the full timestamp statistic or use a leave-one-view-out estimator. This is the A2 unordered-pair operator.

## Random-support audit and event-position scope

Keep the A2 exact-signature timestamp derangement unchanged. In the raw manifest, record each target-to-donor timestamp offset and the number of identical view IDs (input windows) shared by the target and donor signatures. This documents the null's strength; it does not change donor selection or the decision rule.

Every injected event remains centered at timestamp 360 as specified by the base protocol. Any positive result is scoped to the tested event positions and their renderer/patch phases; it does not establish robustness to other event placements. Do not add post-hoc positions to the confirmatory score set.

No other protocol item changes. This amendment was made before any Round 5 Phase 0 or quality metric was run.
