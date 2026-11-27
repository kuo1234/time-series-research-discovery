# Round 5 protocol amendment A5 — per-scale point projection

**Amendment status:** sealed before Phase 0 and before any Round 5 quality metric.
**Base protocol:** [ROUND5_PROTOCOL.md](ROUND5_PROTOCOL.md), with [A1](ROUND5_PROTOCOL_AMENDMENT_A1.md), [A2](ROUND5_PROTOCOL_AMENDMENT_A2.md), [A3](ROUND5_PROTOCOL_AMENDMENT_A3.md), and [A4](ROUND5_PROTOCOL_AMENDMENT_A4.md).

## Internal P/M/L point vectors

To define the pre-stitch per-view point scores used by scale calibration and residual `E`, apply the pinned `ORIG` harmonic map (`isin(idx+1)`) independently to L and M; reshape P directly to its 15×15 map. For each individual scale map only, replace NaN and ±Inf values with zero, then bilinearly resize to 240×240 and read the mean of the largest 60 rows for every column. This yields separate `[9,240]` P, M, and L view vectors. Record per-scale raw-map NaN/Inf counts and require all projected supported values to be finite.

This per-scale projection is only the internal readout for calibration, residuals, and their controls. Preserve `LMP_RAW` exactly as the original fused-map path: `(L+M+P)/3`, then upstream `nan_to_num`, bilinear resize, top-60-row column readout, and overlap-mean stitch. Never reconstruct LMP from these three separately projected vectors. Preserve `P_RAW` as the direct P map through the same resize/readout/stitch path, without scale-specific remapping.

Only absent view/timestamp contributions remain missing. The zero replacement above applies to unassigned/nonfinite cells inside an existing per-scale map and does not create view support or fill uncovered timestamps. All other protocol items and gates remain unchanged.

No Phase 0 or quality metric had been run when this mapping choice was sealed.
