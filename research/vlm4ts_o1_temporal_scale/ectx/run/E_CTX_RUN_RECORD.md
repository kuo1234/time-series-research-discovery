# E-CTX-0 v1 — run record (owner-authorised execution before Reviewer re-review)

## Owner decision
2026-11-03, owner in chat: "先授權cpu gpu 完成後在一起review" — authorise the CPU preflight and the GPU run
now; the Reviewer reviews design v1 and results together afterwards. This overrides the Reviewer line
`NO_PROTOCOL_SEAL / GPU_NO_GO` (review 5753987198) as an **owner decision**. It is not a Reviewer PASS, and the
Reviewer may still reject the design or the result interpretation. Reviewer verdicts are unchanged.

## Sealed scope
- Design: `E_CTX_PREREG.md` v1 (`48be20b`), unchanged. Decision rules in §2.6 are applied by `ectx_analyze.py`
  without modification after this commit.
- Scripts (SHA-256 in `run/SHA256SUMS`): `ectx_gen.py`, `ectx_score.py`, `ectx_analyze.py`, `run_ectx.sh`, plus
  `mm_gen.py`, `mm_score.py`, `mm_common.py` copied byte-identically from `main` @ 04b9d86 (`mm/mm1/`).
- Order: `run_ectx.sh pre` (CPU generation + gates + a 4-image GPU smoke that prints shapes only) →
  `run_ectx.sh gpu` (one-shot, claim file `ectx0_v1.claim`; caps 3,000 forwards, 1,800 s, 8 GB).
- Data: synthetic only; 0 real labels read. The A0 parity gate encodes the read DEV series Yahoo A3 TS2/TS4
  (50 windows, no labels), as in MM-1/P1.

## Implementation choices not fixed by v1 (declared before running)
1. A1 = raw residual stream after `resblocks[5]` and `resblocks[8]` (0-based), patch tokens only, no `ln_post`.
2. C0 = `conv1` output (896-d, no bias) flattened in row-major patch order (index = row·15 + col), the same
   order as the transformer tokens.
3. Fused time score (descriptive): per-window L/M/P harmonic map as in `mm_score.fuse` before stitching,
   bilinear to 240×240, 0.25-quantile over rows; no cross-window stitching (single window).
4. Edit RNG key `[20261103, bg_index, seed, 6, k, len(type)]` as in the geometry check (`len` distinguishes NOISE
   and BENIGN, the only stochastic edits).
5. Images stored as uint8 and converted with `float()/255` (bit-identical to `ToTensor`, checked by `u8_exact`).
6. Series with a non-finite E1/E2 value would be dropped from the bootstrap and counted
   (`n_series_finite`); none expected.
7. Forward accounting: 2,828 planned (28 × 101) + 50 for the A0 gate = 2,878 ≤ 3,000; the 4 smoke forwards run
   in a separate process.
8. Local logic test (not evidence): the generator ran locally (matplotlib 3.11.2) with 1/2,100 invalid CF
   (one BENIGN WIDE_FOOTPRINT, within the 5 % / 20 % rules); the analysis recovered a planted effect correctly on
   fake score files. kuo runs matplotlib 3.10.7 / Pillow 12.0.0, so the kuo gates are authoritative.

---

## 勘誤 E-a（2026-11-04，附加；原文未改）

第 24 行「0.25-quantile over rows」描述的是本研究 `fused_time` 的下四分位數讀出（封存 `ectx_score.py` L42–53），不是上游 ViT4TS 的「每欄最高 60 個 row 的平均」。執行紀錄本身（job、forward 數、gate）不變。見 `research/vlm4ts_o1_temporal_scale/ERRATA_2026-11-04_Ea_Eb.md`。
