
## [VG] Synthetic generator (`gen_synth.py`)

Command: `$PY -B gen_synth.py --split dev|confirm --out $VWORK [--summary FILE] [--i-am-authorized-to-generate-confirm]` (refuses if `inputs/synth/<split>` or `private/synth/<split>` exists; confirm needs the flag).

Public, `inputs/synth/<split>/`:
- `T/<key>.npy` float64 [T], T = 3600 + tail (0/17/59). `keys_T.txt` one key per line (LF), split-level random order.
- `FR/<qid>.npz`: `q`, `b1`, `b2` float64 [180]; plot on fixed y range [-0.1, 1.1], do not normalise; middle = samples 60..119. `keys_FR.txt` shuffled. Includes dev-only control questions (indistinguishable publicly).
- `FP/<qid>.npz`: `x` float64 [300] (NaN = missing sample, hatch it; only dev missing_edge), `seg` int64 [2] half-open bracket in x (always [115,196)), `anchor` int64 scalar (0-d array), `cands` int64 [k] unordered (shuffled). `keys_FP.txt` shuffled.

Private, `private/synth/<split>/`:
- `manifest.csv`: key, type (T/FR/FP), split, family, base, module, variant (T0..T7 | 甲/乙/mixed | recovery/persistent/normal), kind (full | main/pollution | main/normal_peak/all_wrong/missing_edge), control (0/1), length, tail, polarity, reg_width, gap, amplitude, noise_sd, phi, array_sha256 (float64 bytes; FR = concat q,b1,b2).
- `truth_T/<key>.npy` int8 [T], 1 only on changed supports.
- `events_T.csv`: key, event_id (0.. per key), start, end (half-open), width_bin (one/two60/long), kind (';'-joined: weak_point, normal_point, missing_pulse, move_old, move_new, short_pulse, recovery_peak, persistent_double, shift, repeated_peak, edge_point), injection_ids (';'-joined per-series ints), width, variant, family, base.
- `answers_FR.csv`: qid, base, family, has_peak (0/1), version (甲/乙/mixed), pair_id (`f<f>b<b>-peak|nopeak`, empty for controls), expected_anomalous (1 = the "應異常" side of the pair, 0 = "應重現", empty for controls), direction (extra = has-peak Q, missing = no-peak Q), kind (main/pollution). Pair d = e(expected_anomalous=1) − e(expected_anomalous=0). Pollution: correct e = 0; e = −1 is a wrong strong veto.
- `answers_FP.csv`: qid, version, gap, correct_pos, distractor_pos (';'-joined if two), expected_choice_pos (x position or `none`), expected_recovery (yes/no), base, family, kind, pair_id (`f<f>b<b>-fp`, empty for controls), anchor, seg_start, seg_end. Positions are in x coordinates; map to displayed IDs via the renderer's SHA rule.
- `generator.json`: version, generator_sha256, numpy, root, components (SeedSequence map), profiles, params, per-base params (incl. jitters, regular centres, t4_gaps, t6_len), first_read_utc, cross_split_dedup, counts (= summary).

## [VM] Render / ask / audit / smoke

Prompts (`code/prompts/`): `system.txt`, `R.txt`, `P.txt` (UTF-8, one trailing LF, `{ids}` placeholder in P), `schema_R.json`, `schema_P_template.json` (protocol.json copies), `layout.json` (locked layout `vlm1-layout-v1`; processor fields added after the vLLM run). Prompt version `vlm1-prompts-v1`.

`private/render/<stage>/<task>/<qid_safe>[__<variant>].png` with qid_safe = question_id with "/" -> "__"; task dir R, P, FR, FP or smoke. 1344x1008 RGB, PNG metadata stripped, byte-reproducible (re-render refuses a differing image).
`private/render/<stage>/render_index.csv`: question_id, variant (main/audit_swap/audit_cycle/far/smoke), task (R/P/FR/FP/smokeR/smokeP), stage, path (relative to $VWORK), image_sha256, layout_version, width, height, ids (JSON list of shown P IDs, [] for R), id_map (P: {"b1": t,...} actually drawn; R queue: {"B1":[s,e],"B2":[s,e]} as drawn; FR: {"B1":"b1"|"b2",...}), order_swap (R: 1 if B1/B2 shown swapped vs refs order), input_sha256 (digest of the drawn arrays + marks), utc.

Queue fields read by render.py (agent VP): R: question_id, task "R", key, j, view [s,e) (= [60j-60, 60j+120)), middle [60j, 60j+60), refs [[s,e],[s,e]], spares [[s,e],[s,e]] (far only), order_swap (bool/int, must equal the SHA rule). P: question_id, task "P", key, alarm_id, seg [a,b), anchor, cands [t...], id_map {"b1": t,...} (must equal the SHA rule). Full series from `inputs/synth/<split>/T/<key>.npy` (U: `--series-dir`).

`private/answers/<stage>/<task>.jsonl` (task R/P/FR/FP/smokeR/smokeP; one line per attempt): question_id, task, variant (main/audit_swap/audit_cycle/audit_repeat/far/smoke), stage, attempt (1, or 2 = the single identical retry), cache_key (sha256 of request digest + variant), request (digest: task, question_id, prompt_version, system/user/prompt/schema sha256, image_sha256, layout_version, id_map, ids, model, repo, revision, settings), body_sha256 (exact request bytes), http_status (null = none), raw_text, finish_reason, parsed (object or null), status (ok/invalid/abstain_valid/no_http/timeout/other), detail, error, latency_s, prompt_tokens, completion_tokens, image_tokens, reasoning_chars, response_model, utc. `runs.jsonl`: one summary per ask run (workers, wall, p50/p95, token sets). `quarantine.jsonl`: digest/mapping failures (run aborted).
`private/answers/<stage>/answers_index.csv` (`python parse.py index --stage S`): task, question_id, variant, cache_key, attempts, final_attempt, status, detail, http_status, b1, b2, extra, e (R, audit_swap already swapped back), consistent, choice, recovery, add_t (P coordinate added: shown ID + recovery=yes, else empty), id_map, image_sha256. First flow only (attempt 1, or attempt 2 only after no HTTP response); never voting.
`private/audit/<stage>/{R,P}_qids.txt`, `consistency.csv` (task, question_id, kind audit_swap/audit_cycle/audit_repeat, main/alt status, R: main_e, alt_e, same_e, sign_flip, same_fields; P: main_add, alt_add, same_action, same_coord, same_choice; abstain flags, error, same_image), `summary.json`.
`private/smoke/dev/cases.json`, `smoke_report.csv`; `logs/structured_check.json`, `logs/serve_args.txt`, `logs/vllm_version.json`.

## [VP] N0 / propose / apply (`n0.py`, `propose.py`, `apply.py`, helpers `vp_common.py`)

Commands (env loaded, `$PY -B`, `MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1`):
`n0.py dev|confirm` (GPU, refuses without `$VWORK/GPU_OK`, re-checks it before every series), `n0.py U` (CPU, no encoding),
`propose.py <stage>` (CPU, needs the N0 SEAL), `apply.py <stage> [--answers PATH]` (CPU, default `private/answers/<stage>/answers_index.csv`).
Tests: `test_n0.py [--encode-T 480,559] [--dev-keys N]`, `test_propose.py`, `test_apply.py` (all CPU; results appended to `logs/tests_VP.jsonl`).
Paths below are relative to `$VWORK/private`. Coordinates are zero-based; all ranges are half-open `[s, e)`. Alpha strings `"0.1" "0.01" "0.001"`, directions `F`, `Bi`.

### `n0/<stage>/<key>.npz` (`np.savez`, no pickle)
| member | dtype / shape | meaning |
|---|---|---|
| `T` | int64 scalar | length |
| `a` | float64 [T] | N0 unsmoothed A. Synthetic: `signals.vectors(p,m,large,None,T,eu)["A"]` after `signals.distances(raw,False)` on tokens from the pinned `predict.full/tokens` (batch 16, FP32, TF32 off). U: pinned `scores.read($U_PREV~V1~sprivate/encode, meta)["A"]` |
| `H__F`, `H__Bi` | float64 [T] | `nf.smooth(a, d)` |
| `thr__<d>__<α>` | float64 scalar | `nf.q(H, α)` = mean + ndtri(1−α)·std(ddof=0) |
| `seg__<d>__<α>` | int64 [n,2] | maximal runs of `H > thr`; (0,2) if none |
| `peak__<d>__<α>` | int64 [n] | earliest argmax of `a` in each run |

`n0/<stage>/SEAL.json` (0400, all npz 0400): `config` (code SHA-256 of every loaded pinned module + `n0.py`, `vp_common.py`; weights, evaluator, device, batch, dtype, input listing digest), `counts` (keys, windows, alarms and empty files per d|α, `inputs` = key → sha256(x float64 bytes)), `files` (path → sha256). U also writes `n0/U/n0_history.csv`: key,T,windows,input_ok,receipt_ok, then one 0/1 column per check (`H_F`, `H_Bi`, `S_<d>_<α>` = our seg+peak vs `$U_PREV~V1~sprivate/pred/<key>.npz` `S__N0__0__<d>__<α>`); any mismatch aborts. Log: `logs/n0_<stage>.jsonl` (per series: seconds, encode_s, windows, token_sha256, input_sha256, gpu_peak) + `logs/n0_<stage>_config.json` (resume refuses a changed config).

### `queue/<stage>/` (written once, 0400, before any model call)
`R.jsonl`, `P.jsonl`, `R_far.jsonl` (synthetic only; empty file for U), `pool.csv`, `QUEUE_SEAL.json`. One JSON object per line, sorted keys. Common fields: `question_id`, `task` (`R`/`P`), `variant` (`main`; `far` in R_far), `stage`, `key`, `T`, `x_source` (relative: `inputs/synth/<split>/T/<key>.npy` or `U_PREV~V1~sprivate/inputs/<key>.npy`), `input_sha256` (x bytes), `n0_sha256` (N0 npz), `prompt_version` (`vlm_parallel_v1/PROMPTS.md@b88c0550`), `prompts_digest` (digest of `code/prompts/` at queue time, null if absent).

R record: `j`, `middle` = [60j, 60j+60), `view` = target 180-point view [60j−60, 60j+120) (may leave [0,T): hatch), `refs` = two primary reference views in nearest-first order, `ref_tiles` (their tile indices), `spares`/`spare_tiles` (0–2 spare views), `order_swap` (bool, SHA rule), `B1`/`B2` and `B1_tile`/`B2_tile` (display order after the swap), `selection` (`top`/`upper`/`lower`), `rank` (position in the max(A) tile ranking), `far_eligible` (two spares). R_far records are copies of the selected R records with `variant` = `far` and B1/B2 taken from `spares` under the same order flag. The renderer reads `view`, `middle`, `refs`/`spares` and `order_swap`.

P record: `alarm_id` (index of the N0 Bi 0.1 segment), `seg` [a,b), `anchor` p, `cands` (1–3 candidate positions sorted by time, NOT by A), `id_map` {`b1`..: t} by the SHA rule, `ids`, `overview_view` [a−60, b+60), `close_view` [min(shown)−16, max(shown)+17), `zooms` {`A`/id: [t−16, t+17)}.

`pool.csv` columns: `task,key,unit,start,end,complete,rank,in_pool,selection,sendable,sent_planned,reason,n_primary,n_spare,far,n_cands,question_id`. R: one row per tile j (unit = j, all tiles incl. the incomplete last one). P: one row per N0 Bi 0.1 segment (unit = alarm_id). `reason` ∈ `ok`, `incomplete_tile`, `not_selected`, `no_refs` (R), `no_candidates`, `not_selected` (P). `sent_planned` = sendable (actual sending status is in the apply action tables). `QUEUE_SEAL.json`: files → sha256, counts (see report), N0 seal digest, code SHA.

### `pred/<stage>/` (apply.py; every file 0400, then `SEAL.json`)
`<key>.npz` for every key (also keys without questions): `T`, `a`, `tiles_sendable` int64 (R question tiles), `reviewed` bool [ceil(T/60)] (valid primary R answer), `perm_no_discrimination` bool (exactly one sendable tile). For m ∈ {N0, R, R_down, R_up, R_vit, R_perm}: `e__<m>` int8 [ceil(T/60)] (tile evidence actually applied), `H__<m>__<d>`, `thr__<m>__<d>__<α>`, `seg__<m>__<d>__<α>`, `peak__<m>__<d>__<α>` (recomputed thresholds; peaks from the original A), and the old-q diagnostic `segq0__<m>__<d>__<α>`, `peakq0__<m>__<d>__<α>` (runs of H_m > N0 threshold). N0 is λ = 0 and is asserted bit-identical to the N0 file. V: `veto__protected`, `veto__unprotected`, `veto_ctrl` int64 indices into the N0 Bi 0.1 segments. P: `padd__<m>` int64 [n_seg] (added point or −1) and `peaks__<m>` int64 sorted (all N0 Bi 0.1 anchors + additions) for m ∈ {P, P_all, P_same, P_count}.
`far/<key>.npz` (synthetic, every key): `T`, `tiles_far`, and the same per-method fields for R_near (main answers on the far subset only) and R_far (far answers on the same tiles).
`actions_R.csv`: question_id,key,j,status,b1,b2,extra,e_R,e_R_down,e_R_up,e_R_vit,e_R_perm,perm_single,far,status_far,e_R_far. `status` ∈ answers statuses, `unsent` (no row in the index), `invalid_schema` (status ok/abstain_valid but the object failed re-validation; e = 0).
`actions_P.csv`: question_id,key,alarm_id,n_cands,status,choice,recovery,added,add_P,add_P_all,add_P_same,add_P_count (−1 = none).
`veto.csv`: key,alarm_id,start,end,all_negative,all_reviewed,touches_bi001,max_H,population,veto_protected,veto_unprotected,veto_ctrl.
`flips.csv`: key,method,d,alpha,tiles_changed,thr_n0,thr_new,on_in,off_in,on_out,off_out (mask vs N0 inside/outside changed tiles, recomputed threshold), oldq_on_in..oldq_off_out (same with the N0 threshold), nseg_n0,nseg_new.
`SEAL.json`: λ, ramp, code SHA, N0/queue seal digests, answers_index digest, counts (status and e histograms, far, P additions, V counts), files.

Answers contract used by apply.py: `answers_index.csv` with `question_id`, `variant`, `status` ∈ {ok, abstain_valid, invalid, no_http, timeout, other} and either a `parsed` JSON column or the per-field columns `b1,b2,extra` / `choice,recovery` (agent VM's layout). Only variants `main` (R, P) and `far` (R_far) are used. Fixed FR/FP and audit/smoke rows are ignored. An R/P row whose question is not in the queue aborts.

### [VP] Released-task gating for U (`--tasks`)
`propose.py U --tasks R|P|R,P` and `apply.py U --tasks R|P|R,P` (same value; required for U; for dev/confirm `--tasks` may be omitted or must be `R,P`, any other value is an error, so DEV/confirm behaviour is unchanged).
- propose: an unreleased task gets no questions, no `pool.csv` rows and **no queue file** (R → `R.jsonl` + `R_far.jsonl`; P → `P.jsonl`), so the renderer/ask step cannot run it (render_queue raises FileNotFoundError). `QUEUE_SEAL.json` has `tasks`.
- apply: refuses unless `--tasks` equals the sealed `tasks`; aborts on any answers_index row (any variant) for an R/P question that is not in a released queue. R not released → the pred npz holds only N0 (λ = 0) fields and P fields: no `e__*`, R methods, V fields, `actions_R.csv`, `veto.csv`, `flips.csv`. P not released → no `padd__*`/`peaks__*` and no `actions_P.csv`. SEAL.json lists `tasks` and `methods` (VE should score only `methods`).
Regression: `test_vp_vm.py` (CPU, temp root; VP queue → VM render main/far/audit_swap/audit_cycle + smoke → fake attempts → parse.write_index → apply; plus U-only-R / U-only-P fixtures).

## [VE] Evaluation (`veval.py`, `veval_u.py`, `vaggregate.py`, `vassemble.py`, `vcheck_bundle.py`, `vpack.sh`)

Reads (all after the prediction seal is verified): `pred/<stage>/SEAL.json` (+ every listed file; paths relative to the pred dir, `n0/`, `queue/`, `answers/` prefixes relative to `$VWORK/private`), `n0/<stage>/SEAL.json`, `answers/<stage>/answers_index.csv` (must equal SEAL `answers_index_sha256`), `queue/<stage>/{R,P}.jsonl`, `pool.csv`, `private/synth/<stage>/{manifest,events_T,answers_FR,answers_FP}.csv`, `truth_T/`. U only: `release.json`, previous public roster/overlap, `freeze.json["overlap"]`, `inputs.csv`, `inputs/`, and (bundles step only) the previous truth.

Private outputs `private/eval/<stage>/`:
- `seal_check.json` (seal digest, side-file digests of answers/queue at check time, N0 seal verified), `ksel.json` + `ksel.sha256` (matched-K selection frozen before truth), `tech.csv` (task, denominator fixed / fixed_control / full_sequence / smoke_pollution_budget, n_main, tech_fail, abstain_valid, rate, limit, ok, status_counts).
- `fixed_R_questions.csv`, `fixed_R_pairs.csv` (unit, direction extra/missing, e_anomalous, e_reproduce, d, score, positive/tie/negative, both_correct, both_definite, abstain_any, fail_any), `fixed_P_questions.csv` (kind, version, gap, category correct_add / wrong_position / extra_in_persistent / extra_add / keep / abstain / failure), `fixed_P_pairs.csv` (pair_success, recovery_correct_add, persistent_wrong_add), `fixed_done.json`.
- `official.csv.gz` (key, method, direction, w, subset all/far, mode rank/oracle/fixed, alpha, metric, value, status; 33 rows per setting), `{risk,events,matched_k,rank_effects,veto,peaks,ceiling,layer}_file.csv.gz`, `series_info.csv`, `errors.csv` (replay, ramp/tile, e__ mismatch, P input issues), `synth_done.json`.
- `agg.json` (R / P gates with conditions, preconditions, failed list; V summary; fixed-question stats; bootstrap spec) and `pub_*.csv` consumed by `vaggregate.py export`.
- `private/eval/release.json` (confirm gate -> R/P/V released, digests). U: `private/eval/U/bundles/U350/` (npz y, w, H, S per released setting; `settings.csv`, `manifest.csv`, READY), `scores/U350/` (parts, merged per key, DONE), `agg.json` (U decisions).

Public (`$VWORK/public`, RETURN §4): root `series.csv.gz, metrics.csv, risk.csv, events.csv.gz, rank_effects.csv, matched_k.csv, veto.csv, peaks.csv, ceiling.csv, paired.csv, drop_one.csv` with a `stage` column (dev, confirm, U); `synth/{manifest,counterfactual,strata}.csv`; `roster.csv` (stage, key, source = family or dataset, scope flags, pool counts), `proposals.csv.gz` (pool rows without coordinates), `actions.csv.gz` (answers_index enumerations without coordinates / id maps), `cost.csv`, `consistency.csv`, `receipts.csv` (stage, kind, item, sha256, utc), `checks.json`, `tests.csv` (from `logs/tests_*.csv`), `errors.csv`, `environment.txt`, `commands.txt`, `README.md`, `code/` (+MANIFEST.txt), `prompts/`, `protocol.json`; `decision.json` from `vaggregate.py decide`; `freeze.json` is written by the freeze step (not VE). `u/official/Uni_<arm>_<F|Bi>.csv` (file, Time, 9 official metrics), `u/overlap.csv`, `u/n0_replay.csv`.
Paired rows: stage, scope (T, T_far, U350, U279, U281), direction, method, ref_method, metric, mode, alpha, kind, unit (pp or count), delta / lo / hi / worst_delta / drop_min with `_pp` or `_count`, draws, draws_valid, n_groups, win/tie/loss, complete, positive, n_total, n_two_class, n_common, left_value, right_value. P rows have task = P.

### [VE] 2026-12-22 scoring handoff (supersedes earlier runner notes)
- Same `pub_*` names, `seal_check.json` includes `n0_verified`, `n0_seal_sha256`, `queue_seal_sha256`, `tasks`, `methods`; stage-specific `agg.json` records `seal_sha256` (synthetic), and U decision objects contain `{status: NOT_RUN}` for unreleased tasks. `vaggregate.py export` writes the existing root tables and synth files. `synth/strata.csv` includes fixed summaries, technology denominators and layer losses. `synth/fixed_summary.csv` and `tech.csv` are redundant working copies in public/; package only the registered files.
- `series.csv.gz` retains the complete grid incl. R_near/R_far, with `far_active=1` only for files with questions on the frozen subset. Identical-to-N0 rows without a far question are excluded from `T_far` paired and aggregate comparisons. `events.csv.gz` uses only continuous arms; extra P and V per-event fields live on N0 Bi 0.1 rows. `ceiling.csv` uses `any_position` = count, no coordinates: privacy checker must allow that exact aggregate header (also in synth/strata.csv). `drop_one.csv` contains mode and alpha for P, too.
- `veval.py {seal,ksel,tech} --stage U [--tasks R|P|R,P]`, `veval_u.py {counts,bundles,events} [--tasks ...]`, `PROCS_ORIG=8 ./start_scoring_vlm.sh [--tasks ...]` (foreground, local-only pool plus merge; use after bundles before events), `vaggregate.py u [--tasks ...]`. Default task set is release.json, explicit tasks must agree. U bundles under `private/eval/U/bundles/U350` never leave this machine. No remote scoring. `vaggregate.py release` once after confirm aggregate; `vaggregate.py decide` and `vaggregate.py export` after stopping or U completion, then hand off to packaging.

### [VE] 2026-12-22 additions (takeover; fields added, nothing removed)
- `ceiling_file.csv.gz` / `ceiling.csv`: + `sent_single_candidate` (sent segments with exactly one candidate).
- synthetic `private/eval/<stage>/agg.json`: + `background` {swap {compared, change_rate, sign_flip, errors} | null, counterfactual {pairs, change_rate} | null, near_minus_far {delta_pp, lo_pp, hi_pp, complete, n_common} | null, missing [..], supports_background_claim, rule}; `P` gate + `single_candidate` {sent, sent_single, only_single}.
- U `private/eval/U/agg.json`: `decision.P.single_candidate` {U350, U279: {sent, sent_single, only_single}} when P is released.
- `public/decision.json`: + `claims` {system, always_not [..], R|V|P: {status, may_claim [..], may_not_claim [..]}}.
- `paired.csv`, `drop_one.csv`: integer bookkeeping columns are integers (blank when not applicable).
- Tests: `test_veval.py` classes Measure, Tiles, PCandidates, RankEffects, Regression, Gates, Release (both STOP / R only / P only / both, incl. vcheck_bundle.release_tasks cross-check), FrozenRoster, DryRunU (U P only / R only / both on a fake previous-round tree), Synthetic (real DEV generator into a temp tree, every dev control question failing technically). Results append to logs/tests_VE.csv.
