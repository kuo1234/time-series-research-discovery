# S6_ALIGN outcome report

- Outcome: **ALIGN_NO_GAIN**
- Analysis status: `PASS_S6_ALIGN_ANALYSIS`
- W2-R reuse binding SHA-256: `b47835885b41a3764cfb5b93fb8d5e410ea02f8ef0621f484b1c2112cf6538d4`
- Preregistration: PREREG_ALIGN §3–§5 + ALIGN-A1/A2; no post-result tuning.
- **Source leakage:** groups_v1 split same-machine SMD and same-trace Exathlon sequences across folds in the wider benchmark. Stage 7's 2026-12-15 source-isolated rerun found inflated learned-method performance. ALIGN uses v1 folds (SMD present, no Exathlon in this pool); absolute scores may be optimistic and paired differences are not evidence of unseen-source generalization.

## Registered criteria

- AL1 C-align − C-full: **False** — Δ=0.0011764395335807816; 95% CI [-0.0030272192460997316, 0.005928230958096697]
- AL2 C-align − C-misalign: **False** — Δ=0.002427668175851733; 95% CI [-0.003241742506052369, 0.00861918873083508]
- AL3 C-align − B (point-estimate guard only): **True** — Δ=0.00898913444323188; 95% CI [0.003417233075392903, 0.014839375680494479]
- AL4 P-REF/stratum guard: **False**
- AL1 seed deltas: `{'20261208': 0.003962771112860877, '20261209': -0.00020853115957288783, '20261210': 0.005430175125035225}`
- P_REF_masking_C_align_minus_C_full / fixed_B_denominator_z: Δ=46.60732624059975; 95% CI [-38.847922312245096, 183.62921768130587]
- P_REF_masking_C_align_minus_C_full / primary_z: Δ=85.74304409369097; 95% CI [-82.37897969786137, 302.9768605263496]
- P_REF_normal_repeat_C_align_minus_C_full / fixed_B_denominator_z: Δ=15.758034126055936; 95% CI [-8.971059108984456, 50.6705722699315]
- P_REF_normal_repeat_C_align_minus_C_full / primary_z: Δ=-84.9505318572623; 95% CI [-277.08096857988824, 18.742771736220135]
- stratum_C_align_minus_C_full / MULTI: Δ=0.0007035907556834562; 95% CI [-0.0034692655752166556, 0.005420126359531201]
- stratum_C_align_minus_C_full / NONUCR: Δ=0.001536820191432302; 95% CI [-0.011237666818989264, 0.01393042727517662]
- stratum_C_align_minus_C_full / UCR: Δ=0.00597255355192108; 95% CI [-0.023122259191722543, 0.037812620960823606]

## Other registered natural-task contrasts

- `C-align_minus_C-full`: Δ=0.0011764395335807816; 95% CI [-0.0030272192460997316, 0.005928230958096697]
- `C-align_minus_C-misalign`: Δ=0.002427668175851733; 95% CI [-0.003241742506052369, 0.00861918873083508]
- `C-align_minus_B`: Δ=0.00898913444323188; 95% CI [0.003417233075392903, 0.014839375680494479]
- `C-full_minus_B`: Δ=0.007812694909651098; 95% CI [0.0026045280812095166, 0.01294756049780481]
- `C-misalign_minus_C-full`: Δ=-0.0012512286422709511; 95% CI [-0.005791576612263129, 0.003614172541777577]

## Scoring-only sensitivity (descriptive, not a new registered decision)

Same v1 OOF predictions; remove OPPORTUNITY, average sequences within groups_v2 sources, then weight sources equally. Paired source bootstrap (10,000, seed 202712111001). No retraining: regrouping cannot undo leakage. The controlled P-REF probe is unchanged.
- 504 sequences, 366 sources; 4 span multiple v1 folds.
- Mean VUS-PR: `{'B': 0.8476486119508956, 'C-align': 0.8574926378181279, 'C-full': 0.8562132571304608, 'C-misalign': 0.8548242064113853}`
- C-align − C-full by seed: `{'20261208': 0.005259689274632738, '20261209': -0.001037126743602417, '20261210': 0.005282332287424158}`
- C-align_minus_C-full (contrasts): Δ=0.001279380687665942; 95% CI [-0.003149559772133889, 0.006004539892904338]
- C-align_minus_C-misalign (contrasts): Δ=0.0026684314067426293; 95% CI [-0.003242882424066045, 0.008755659379501133]
- C-align_minus_B (contrasts): Δ=0.009844025867232547; 95% CI [0.004131249678360218, 0.01580754847071328]
- C-full_minus_B (contrasts): Δ=0.008564645179566606; 95% CI [0.003356722401531224, 0.013718515186823134]
- C-misalign_minus_C-full (contrasts): Δ=-0.0013890507190766866; 95% CI [-0.005937176427391537, 0.0034802500352322575]
- MULTI (by_stratum): Δ=0.0006477463296136636; 95% CI [-0.0035266362757714583, 0.005413717815695056]
- NONUCR (by_stratum): Δ=0.0034883918327827945; 95% CI [-0.009103451408801703, 0.01578897054190739]
- UCR (by_stratum): Δ=0.006091468067644752; 95% CI [-0.02335296716131571, 0.03898964916446923]

## Alignment diagnostics

Counts are selected query-patch/reference entries pooled across seeds; valid lag uses the frozen confidence threshold.

### C-align

- Valid lag distribution (points): `{'-112': 13760070, '-16': 25429032, '-32': 8998629, '-48': 7249908, '-64': 6010659, '-80': 6985524, '-96': 14402283, '0': 114142098, '112': 13736403, '16': 25415520, '32': 9010272, '48': 7243719, '64': 6051426, '80': 7028700, '96': 14392560}`
- Fallback: 0.48181657557025387; boundary clipping: 0.2276806042124336
- Candidate-band overlap: 0.15271811348463094; mean Jaccard: 0.03054362277786501; pooled Jaccard: 0.02611779566106087
- Same top patch as C-full: 0.7904749862471333 (C-full vs C-align)

- UCR: lag={'-112': 6514164, '-16': 15560394, '-32': 5246121, '-48': 4416009, '-64': 2399871, '-80': 3687078, '-96': 10544592, '0': 59706171, '112': 6549348, '16': 15470277, '32': 5282331, '48': 4410606, '64': 2382720, '80': 3701700, '96': 10559481}; fallback=0.3457435884438286; clipping=0.22809424761659725; overlap=0.15275525265113446; same patch=0.7280105311154235
- MULTI: lag={'-112': 6523395, '-16': 8836809, '-32': 3183891, '-48': 2368080, '-64': 3140877, '-80': 2896833, '-96': 3377031, '0': 50803569, '112': 6474408, '16': 8908809, '32': 3161154, '48': 2369769, '64': 3201282, '80': 2916132, '96': 3345582}; fallback=0.5840534740713637; clipping=0.2244744688795755; overlap=0.15279072270764346; same patch=0.844017217353046
- NONUCR: lag={'-112': 722511, '-16': 1031829, '-32': 568617, '-48': 465819, '-64': 469911, '-80': 401613, '-96': 480660, '0': 3632358, '112': 712647, '16': 1036434, '32': 566787, '48': 463344, '64': 467424, '80': 410868, '96': 487497}; fallback=0.637675559095; clipping=0.25224798899911977; overlap=0.15155132196075638; same patch=0.808149509826275

### C-misalign

- Valid lag distribution (points): `{'-112': 13760070, '-16': 25429032, '-32': 8998629, '-48': 7249908, '-64': 6010659, '-80': 6985524, '-96': 14402283, '0': 114142098, '112': 13736403, '16': 25415520, '32': 9010272, '48': 7243719, '64': 6051426, '80': 7028700, '96': 14392560}`
- Fallback: 0.48181657557025387; boundary clipping: 0.2276806042124336
- Candidate-band overlap: 0.15271811348463094; mean Jaccard: 0.03054362277786501; pooled Jaccard: 0.02611779566106087
- Same top patch as C-full: 0.5172716363391103 (C-full vs C-misalign)

- UCR: lag={'-112': 6514164, '-16': 15560394, '-32': 5246121, '-48': 4416009, '-64': 2399871, '-80': 3687078, '-96': 10544592, '0': 59706171, '112': 6549348, '16': 15470277, '32': 5282331, '48': 4410606, '64': 2382720, '80': 3701700, '96': 10559481}; fallback=0.3457435884438286; clipping=0.22809424761659725; overlap=0.15275525265113446; same patch=0.3906911574615811
- MULTI: lag={'-112': 6523395, '-16': 8836809, '-32': 3183891, '-48': 2368080, '-64': 3140877, '-80': 2896833, '-96': 3377031, '0': 50803569, '112': 6474408, '16': 8908809, '32': 3161154, '48': 2369769, '64': 3201282, '80': 2916132, '96': 3345582}; fallback=0.5840534740713637; clipping=0.2244744688795755; overlap=0.15279072270764346; same patch=0.6119062259044937
- NONUCR: lag={'-112': 722511, '-16': 1031829, '-32': 568617, '-48': 465819, '-64': 469911, '-80': 401613, '-96': 480660, '0': 3632358, '112': 712647, '16': 1036434, '32': 566787, '48': 463344, '64': 467424, '80': 410868, '96': 487497}; fallback=0.637675559095; clipping=0.25224798899911977; overlap=0.15155132196075638; same patch=0.6660900578621326

## Claim boundary

- AL1 is not a single-factor alignment effect: search range, row constraint, and hard/soft aggregation differ from C-full.
- C-misalign is not a strict no-signal negative control; two bandwidth-1 bands can share one column.
- AL3 is a point-estimate guard, not evidence of a positive increment over B.
- Only if all four criteria pass: under the frozen pairing/supervision contract, estimated temporal alignment is more useful than the misaligned control. No novelty claim over RegAD or InCTRL.

## Artifacts

- Machine-readable result: `/home/p76141495/HDD/S6_ALIGN_A2_RUN_20261211/training/analysis.json`
- Per-sequence metrics, OOF diagnostics, and event coverage: `/home/p76141495/HDD/S6_ALIGN_A2_RUN_20261211/training/artifacts`
- P-REF receipt: `/home/p76141495/HDD/S6_ALIGN_A2_RUN_20261211/training/pref_scores.json`
- W2-R SHA receipt: `/home/p76141495/HDD/S6_ALIGN_A2_RUN_20261211/provenance/w2r_store_readonly_sha_receipt.json`
