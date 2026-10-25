# P0.7 numerical boundary and generator unit-test specification

Status: DESIGN/FIXTURE_TESTS_ONLY, not method evaluation. Test source: [test_issue20_p07_contracts.py](../../tests/test_issue20_p07_contracts.py). No model artifact is opened; no archived score/label file is read. Only handmade arrays and the explicit development fixture seed99500 are used. `plan()` may enumerate future episode IDs but draws no RNG and constructs no validation/confirm series.

| Case | Fixed expectation |
|---|---|
| Constant F, majority exact ties, nearly zero MAD | Shared fit rejects MAD_SCALE_TOO_SMALL; no candidate-only fallback |
| Moderate finite quantization | Audit unique count/fraction and max tie mass; do not reject all quantization automatically |
| NaN, +Inf, -Inf | Reject before statistical/score propagation |
| Huge finite scale inputs | Overflowing statistics rejected; no invalid output JSON claims |
| Finite input but absolute z>1e6 | Eligibility rejection, no clipping |
| Exact absolute z=1e6 | Finite convex outputs allowed; all operators use same880 mask |
| Isolated handmade local peak | D equals center minus median16 excluded-center neighbors; w=1/(1+D), not neighborhood-prominence average |
| Nonuniform neighbors | Explicit left8/right8 endpoints; no half-open-slice off-by-one |
| Hard-gate cutoff | Fitted only on scale-cal D, unchanged by a query |
| One joint alarm threshold | q99(higher), strict score>threshold; no sum of branch budgets |
| CI exact NI boundary | lower==margin PASS; upper==margin with lower below =>INCONCLUSIVE; upper<margin FAIL |
| Invalid/unavailable CI | INCONCLUSIVE, never inferred as retention |
| Pure split plan | Confirm24/12strata×2, validation12/12strata×1; disjoint seed/stream identities; no RNG invoked |
| Construction guard | Validation/confirm reject even with flag; no actual series for their IDs |
| Fixture99500 only | reference2048/scale/alarm/query1024; ten families; point band magnitude, random margins, omission retains noise, repeated gaps>=32 |
| No model pathway | Patch model loader to fail; fixture construction must still succeed without touching it |

Command for these **unit fixtures only**:

```powershell
C:/Python314/python.exe -m pytest tests/test_issue20_p07_contracts.py -q
```

Final root boundary run: **20 passed in2.09seconds**; independent fixture-only verification: **20 passed in2.04seconds**. This verifies numerical contracts and one development fixture; it does not validate efficacy, confidence-interval coverage, zero data leakage or every generator property. The generator and contracts are draft code, not a P07 runner. No confirm/validation generation, prediction, training or exposed-data diagnostic occurred. Future unit-suite extensions must remain on fixtures and not inspect confirm data.
