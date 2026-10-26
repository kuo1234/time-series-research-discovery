# H5 numerical source mismatch — static postmortem

2026-10-26. Status: `H5_TECH_BLOCKED_EVIDENCE_ACCEPTED`; method and quality `NOT_ASSESSED`.
Task: [Issue #20 owner review](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6406955112).

## Observed evidence

The sealed `8f90a96e479350b6e095887a16680e9f4a1f9cd1` run, preserved by `cedd333eb758c912cba807e92c4308f101fae7b3`, stopped at TS2/B first paid view58 in `_explicit_p0_path`, before fusion. Error: `P0 large branch contains non-finite values before fusion`. Five cache/geometry preflights passed; no initial8 completion, no source parity completion (`checks={}`), no control/quality assessment, labels0/new encodes0. The original artifacts contain no raw branch coordinate/value observations. Their elapsed times remain 10.662s manifest and 10.673s claim.

## Source-derived cause and its limits

Public pinned upstream [model_utils.py at 0be0fc57112debc488b646202884547465d4a0fa](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py) was retrieved by GitHub API during this repair. Git blob SHA1 verified `1c2468d7da8c4ea33fc9da62b9f8bc4108f153e8`; SHA256 `1a71411ce0a9ccfe67fb758161ed6060d4544cb5c62dc892134d80af1f25efc3`.

`patch_scale.make_mask` unfolds a 15×15 board of IDs0..224. `harmonic_aggregation` checks whether each mask contains `idx+1`, for idx0..224. At idx224, no mask contains225; count0 divided by empty reciprocal sum0 yields NaN. Other locations use shifted matching. This algebra explains an unavoidable unsupported position for the pinned mask construction; it does not establish the coordinates/counts of private view58, diagnose cache corruption, or rule out other numerical problems.

Immutable `g2_p0_harness.py::score_windows` fuses `(large+mid+patch)/3`, then calls `torch.nan_to_num(nan=0,posinf=0,neginf=0)`, THEN bilinear resize. The original H5 explicit path instead required each raw branch and raw fusion to be finite. Its stronger admission condition is incompatible with frozen P0 semantics. No upstream, P0, H4, or original H5 byte is changed.

Removing this assertion alone would leave diagnostic per-branch NaNs propagating through bilinear resize and top-quarter aggregation. Filling these with zero without carrying validity could change ranks/disagreement and active query choices. The new recovery contract therefore treats official P0 outputs and branch diagnostics separately, with conservative validity as specified in `H5_NUMERICS_RECOVERY_PROTOCOL.md`.

## Preserved boundaries

Original H5 seal and preparation seal remain byte-identical and validate their original files. The seven terminal artifacts plus transfer receipt and report remain byte-identical. Original H5 permanent claim SHA256: `414b09032a796c7a16988c181e08ae98ddc612c838ccb0deace0738c8649d701`. Both H4 claims remain historical protected records. This repair does not contact kuo, inspect private caches, read labels, or execute private scoring. Pure algebra/mocks are not a new pilot or anomaly-detection evidence.
