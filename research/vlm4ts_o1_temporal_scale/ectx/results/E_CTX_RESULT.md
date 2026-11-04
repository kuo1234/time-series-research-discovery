> **勘誤通知（2026-11-04）：** §3 的「0.25 row-quantile」不是上游讀出，觀察 4 的局部性比較混入 `ln_post` 差異。見文末「勘誤 E-a／E-b」。

# E-CTX-0 v1 — result (owner-authorised run; awaiting joint Reviewer review of design v1 + result)

**Pre-registered verdicts:** E1 = `CONTEXT_EFFECT_OBSERVED`; E2 = `NO_HARMFUL_SPILLOVER_DETECTED`.
Design `E_CTX_PREREG.md` v1 (`48be20b`), seal `f8ee9fe` (`run/SHA256SUMS`, `sha256sum -c` passed in both jobs).
kuo jobs: preflight `ef85031d` (CPU generation + gates + 4-image smoke), main `068fd195` (one-shot, claim file
`ectx0_v1.claim`). The run was authorised by the owner before Reviewer re-review (see `run/E_CTX_RUN_RECORD.md`),
so this is not a Reviewer PASS. Synthetic data only; 0 real labels read.

## Gates and resources
| Gate / resource | Result |
|---|---|
| G-A0: M0 on A3 TS2 / TS4 vs saved FIXED | 5.6e-8 / 8.6e-8 (≤ 1e-6) ✓ |
| G-REND on kuo (matplotlib 3.10.7): SHAM bit-identical, uint8 exact, detrend equal | ✓ ✓ ✓ |
| Invalid CFs | 1 / 2,100 (one BENIGN WIDE_FOOTPRINT; max cell 1.7 %; rules 5 % / 20 %) ✓ |
| Clipping | 0 |
| G-C0: conv1 token max abs. diff on admissible patches | 0.0 ✓ (cosine D max 3.0e-7, float rounding) |
| SHAM D (A0) | p99 1.2e-7, max 2.4e-7 → ε = 1e-4; 0/28 series with G ≤ ε |
| Forwards / wall / peak VRAM | 2,878 (cap 3,000) / 20.3 s / 1.86 GB |

## Pre-registered results (A0, 28 series, background-stratified bootstrap, 10,000 resamples)
| Estimand | Estimate | 95 % CI | Rule | Verdict |
|---|---|---|---|---|
| Ḡ (self-signal, edited column) | 0.2294 | — | evaluability | evaluable |
| E1 Δ_feat, d ∈ {1,2}, FG admissible, ANOM − BENIGN | **0.0421** (= 0.18 Ḡ) | [0.0407, 0.0436] | lb > 0 and ≥ 0.10 Ḡ = 0.0229 | `CONTEXT_EFFECT_OBSERVED` |
| E2 ΔFAR, d ≥ 1, FG admissible, per-series τ (99th pct) | **−0.0010** | [−0.0021, +0.0001] | ub < 0.05 | `NO_HARMFUL_SPILLOVER_DETECTED` |

Reading: changing one patch column changes the tokens of pixel-identical patches elsewhere in the window
(feature effect), but at the patch level and the pre-registered threshold it does not raise the false-alarm rate
relative to a same-phase normal change. Per the v1 §3 rule, the operator pilot E-CTX-1 (V–V / NACLIP /
STRIP_APPROX), which required `HARMFUL_SPILLOVER_OBSERVED`, is **not triggered**.

## Descriptive results (not decision rules; exploratory)
Mean feature drift D by patch-column distance d (FG patches, series means):

| Rep | Type | d=0 | 1 | 2 | 4 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| A0 | SPIKE | 0.188 | 0.063 | 0.041 | 0.031 | 0.024 | 0.023 |
| A0 | PHASE | 0.202 | 0.053 | 0.019 | 0.011 | 0.0085 | 0.0085 |
| A0 | BENIGN | 0.102 | 0.013 | 0.0036 | 0.0021 | 0.0018 | 0.0016 |
| B9 | SPIKE | 0.224 | 0.056 | 0.031 | 0.022 | 0.015 | 0.015 |
| B6 | SPIKE | 0.155 | 0.016 | 0.0054 | 0.0032 | 0.0019 | 0.0018 |
| C0 | all | 0.13–0.33 | 0 | 0 | 0 | 0 | 0 |

1. **The A0 effect is long-range.** SPIKE drift at d = 8–10 is still about 12 % of its d = 0 value and more than
   10× the BENIGN drift. Drift grows with depth (B6 → B9 → A0), and C0 is exactly 0, so the effect comes from
   attention. d = 14 shows an uptick (e.g. SPIKE 0.047), which only occurs for edge-to-edge pairs; this is not
   interpreted.
2. **Score shift without false alarms.** A0 P-scale Δs is small, positive and nearly flat in d (SPIKE ≈ +0.005 at
   d = 2–8 vs +0.035 at d = 0). FAR at 1 ≤ d ≤ 10 stays between 0.7 % and 1.6 % for every type, and BENIGN is in the same range
   (1.2–1.6 %), against a clean base-window FAR of 1.08 %.
3. **Fused time score (upstream L/M/P harmonic map → 0.25 row-quantile, single window).**
   - The far-field shift is a large fraction of the local shift. For SPIKE, Δt is +0.0150 at d = 0, +0.0097 at
     d = 4 and +0.0080 at d = 8; the d ≥ 4 part cannot come from the designed L/M pooling (radius ≤ 2 columns).
   - Localisation is weak. The argmax of the fused time score falls inside the edited column in 28 % of SPIKE,
     24 % LEVEL, 42 % NOISE and 22 % PHASE CFs, vs 7.6 % for BENIGN (chance ≈ 6.7 %).
   - Post-hoc hypothesis, not tested: on average 6.7 of 15 rows per column are foreground. A 0.25 row-quantile can
     therefore be set by blank patches, whose tokens can change only through attention. That would turn the time
     score largely into a context readout.
4. **Beneficial context / layer.** Detection rate at the edited column (FG patches above each rep's own τ):

   | Type | A0 | B9 | B6 | C0 (pixel-local) |
   |---|---|---|---|---|
   | SPIKE | 0.082 | 0.142 | 0.145 | 0.029 |
   | LEVEL | 0.075 | 0.175 | 0.276 | 0.021 |
   | NOISE | 0.141 | 0.313 | 0.400 | 0.136 |
   | PHASE | 0.037 | 0.102 | 0.199 | 0.035 |

   Contextualised tokens detect better than pixel-local ones (A0 > C0 except PHASE, where they are about equal). The
   mid-layer B6 is both **more local** (far drift about 10× smaller than A0) and **more sensitive** at its own 99th
   percentile threshold. Its FAR at 2 ≤ d ≤ 10 stays at 0.8–1.4 %, with a small rise at d = 1 (up to 2.1 % for PHASE vs
   1.1 % for BENIGN). All patch-level detection rates are low because the edit
   touches only 4–6 of about 6–7 FG patches per column.
5. Dose: near-field D rises with the changed-pixel L1 mass (Pearson r = 0.75, n = 2,099); BENIGN changes are
   smaller, as disclosed in v1 §2.5.

## Limits
- Synthetic: 7 background families, 28 series, w240 only. No resolution manipulation, so nothing is claimed about
  the resolution–context dilemma.
- E2 is patch-level FAR at a per-series 99th-percentile threshold. It does not cover event-level false alarms,
  thresholds chosen on stitched series, or localisation, which observations 3–4 suggest may be where the
  context effect matters.
- Observations 3–4 are post-hoc. Testing them needs a new pre-registration and real data with a data decision.

## Candidate next steps (for the joint review; none started)
1. **Mid-layer token readout** (B6/B9 instead of final tokens, or a multi-layer mix as in PatchCore / APRIL-GAN /
   AnomalyCLIP). This is a known-method adaptation that fits the owner scope note, and observation 4 is its
   motivation.
2. **Row-collapse readout check:** which rows set the 0.25-quantile, and whether a foreground-restricted collapse
   improves localisation. This can be computed from re-encoded maps.
3. Both need a real-data comparison vs original ViT4TS with matched simple baselines.

---

## 勘誤 E-a／E-b（2026-11-04，附加；原文未改）

- **E-a：** 上方 §3 的「融合時間分數」與第 2 個候選步驟所說的「0.25 row-quantile」，是本研究 `fused_time`（封存 `ectx_score.py` L42–53）實作的**下四分位數**，不是上游 ViT4TS 的列讀出。上游的列讀出是「每欄最高 60 個 row 的平均」（`model_utils.py` L266–291）。因此 §3 的遠場 Δt 與 argmax 比例只描述下四分位數單窗讀出；§3 的事後假說（6.7/15 列前景 → 由空白 patch 決定）就上游讀出而言**撤回**。E1、E2 的預註冊判定不受影響。
- **E-b：** A0 是最後一個 block 經 `ln_post` 的未投影 token，B6／B9 是 `resblocks[5]`／`[8]` 的殘差流，沒有經過 `ln_post`。觀察 4 的「B6 較局部、較敏感」同時混入深度與正規化的差異，不能只歸因於深度。
- 完整來源、不變／撤回清單：`research/vlm4ts_o1_temporal_scale/ERRATA_2026-11-04_Ea_Eb.md`。
