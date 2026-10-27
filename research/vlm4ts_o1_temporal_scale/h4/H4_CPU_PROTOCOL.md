# H4 CPU protocol — review-only independent seal

Date: 2026-10-25. Binding review: [Issue20 comment6398225174](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6398225174). Parent design `ce6e9b66c572186e8f7ef9476f15dcd89b09ac9f`: [H4_PROPOSAL.md](H4_PROPOSAL.md). **Status: `H4_CPU_PROTOCOL_SEALED_AWAITING_REVIEW_AND_OWNER`; execution is not authorized.**

This independent commit contains the protocol, CPU-only harness and no-label algebraic fixtures; it contains no real-run authorization grant or quality results. A future result must be a separate commit after protocol review and explicit owner authorization. The seal's SHA-256 map fixes file bytes; the pushed Git commit establishes pre-run chronology. H3's specific null STOP and S1/S2/FC negative results remain valid.

## 1. Objective and permitted future pilot

One five-series, cached-token mechanism diagnosis: TS2, TS4, TS5, TS13, TS23 from existing Yahoo A3 P0 caches. It is exploratory, n=5, not confirm. Diagnose MEAN−OWNER on identical windows/reference/projection/support, with raw fine common-U AP as the key uncalibrated check. Full-length A uses OWNER-conditioned affine, so it is explicitly calibration-conditional. B is primarily coverage/selection opportunity cost; its identity-fusion AP/F1 are descriptive under one fixed rule, not a formally aligned end-to-end method comparison.

No encoder/model construction, CLIP forward, CUDA scoring, training, paid API, synthetic anomaly data, download, new dataset, A4, new NAB, or confirm80 quality evaluation. No retries, tuning, per-series alpha selection, seed replacement, extra operator, or subset selected after results. Only algebraic geometry/projection fixtures may run before authorization; their numeric scores are symbolic arrays, not model/anomaly results. No private data or labels may be read in this preparation turn.

## 2. Files, authority and one-run claim

Harness `h4_cpu_harness.py`; tests `test_h4_cpu_harness.py`; seal `H4_CPU_SEAL.json`. Seal `schema_version=o1-h4-cpu-seal-v1` has `files` (repo-relative SHA-256), `expected_cache_sha256` (five cache hashes from unchanged H3 inventory), `expected_upstream_ref=0be0fc5`, and parent design commit. Seal does not hash itself; Git byte equality covers it. Tests and verification evidence are separate from future pilot results.

Future `run` requires both `--execute-authorized` and an externally supplied JSON with `schema_version=o1-h4-run-authorization-v1`, `authorized=true`, nonempty `authorization_id`, `protocol_sha256`, `seal_sha256`, `expected_git_head_sha`, `remotely_pushed_commit_sha`, `remote_branch=research/vlm4ts-o1-temporal-scale`, and the exact five `series_ids` (`A3Benchmark-TS2`, `A3Benchmark-TS4`, `A3Benchmark-TS5`, `A3Benchmark-TS13`, `A3Benchmark-TS23`, in that order). The two commit values must equal clean tracked local HEAD and the branch's remote head at canonical `https://github.com/kuo1234/time-series-research-discovery.git`. Protocol/harness/seal bytes must match committed HEAD; listed file hashes must match. Authorization records owner intent; a file/flag by itself is not an approval issued by this preparation. **No live grant is supplied here.**

Absent/malformed grant, wrong hash/ref/branch, dirty tracked source or missing remote verification: refuse before accessing private roots or creating output/claim. Allowed live input roots resolve to `/home/p76141495/vlm4ts_phase_r`, its `g2_p0_cache`, and `VLM4TS`; paths/series are fixed, not arbitrary scan inputs.

After authorization/output validation, reserve fresh output and atomically create permanent `RUN/h4_cpu_pilot_once.claim` with exclusive creation **before private reads**. It is shared across output directories, grants and source revisions. Any prior claim refuses a second attempt. After claim consumption, success, preflight failure, timeout or error never releases it. Preserve authorization identifier, input/source hashes, stage, partial records, traceback/error and timings; no automatic recovery or new output retry. Runtime deadline900 seconds and four CPU threads; zero added encodes. The harness uses a900s POSIX alarm plus stage/chunk checks; native-call interruption timing is not verified by mocks. A future operator must additionally impose an OS watchdog (TERM at900s, KILL no later than910s) on the whole process. External termination may leave the last persisted stage/claim rather than a completed failure JSON; that is terminal partial, not retry permission.

## 3. Source/input verification and label barrier

Ordered barriers, all five series before progressing:

1. Verify authorization, immutable committed files, seal and fixed roots; take one-run claim.
2. Verify historical P0/FC script hashes, upstream `0be0fc57112debc488b646202884547465d4a0fa` checkout and unmodified scoring/projection files; neutral historical runner patches elsewhere do not permit scoring modifications. Orion source is fixed to `10b76ac4830af1750c67c85e002a0f36f4395807`; expected Git blobs: common.py `6d85c35e86fa4c2b617732a48d5a0e84c699b8b5`, contextual.py `e1f092a900b6468a9840b8fc9233aac67ea1d357`. Verify all five cache hashes against H3 inventory. Record current coarse score hashes/sizes as observed provenance, **not** proof of historical score parity (H3 recorded only their paths/sizes).
3. Load only five fixed coarse scores and caches on CPU; enforce expected tensor keys/shapes, finite values, types and sequence geometry. Cache large/mid/patch shapes and dtype must match H3 inventory. Masks lm `[9,169]` and mm `[4,196]` must equal pinned `model_utils.patch_scale((240,240)).make_mask` with kernel48/32, patch/stride16, squeeze(0); this is source-derived geometry, not inferred from model results. No fine G1 `_agg.npy` slicing as candidate evidence; only token-based P0 scoring. Read no label file at this stage.
4. Compute all five allocations/memory pools, exact support masks, costs and manifests without labels. B reference union pool <12 is a whole-pilot preflight STOP, not reference substitution or selection of another seed.
5. Recompute only required per-window scores from saved tokens through unchanged P0 patch matching, row top25% aggregation and projection. No encoder functions. For all five verify MEAN value/mask parity to P0 `local_stitch_align`, shared A `V,M12,U`, shared B M12, finite maps, common affine/tau contract. Any failure preserves partial records and STOP before labels.
6. **Only after all-five barriers pass**, read the five series' timestamps and corresponding event entries, calculate requested quality once. Do not parse/evaluate another series' labels. Anomalies metadata may be shared on disk; only the fixed five entries enter interval construction. No parallel quality workers or hidden warm-up.

Missing dependency or unavailable source is `H4_TECH_BLOCKED`, not permission to install/change a private runtime or replace an evaluator. Preparation tests do not establish real-cache or upstream-runtime integration parity.

## 4. Frozen geometry, ranking and budgets

W=28, stride=7, render240px, patch16, m=12, cached coarse W240/stride60. Five A3 sequences use T1680, nA25, nB237. FC candidates: stable descending coarse 28-point window maximum, greedy index distance≥4, K10, then chronological return. Explicit rerank these ten by descending same maximum, tie smaller index, keep5 anchors. P5 views are anchor k plus k+1, except last valid k uses k−1; dedup, no refill. UNIFORM10 index i is `floor(i*(nB−1)/9+0.5)`, i0..9 (half up); uniqueness or spacing<4 blocks. RANDOM10 priorities sort SHA-256 bytes of UTF-8 `20261025:<series_id>:<index>`, tie index, then greedy spacing≥4; no refill/reseed. Memory seed20261024 uses NumPy default_rng without replacement from sorted eligible pool. RANDOM_OWNER uses deterministic component-specific SHA-256 priorities; components and scopes are fixed in the sealed source. No labels determine allocations. Integer/rounding/tie implementation is part of the sealed source and covered by fixtures.

A reference excludes ±3 around every P5 view, then draws fixed12. B reference excludes ±3 around the union of P5/S10/UNIFORM10/RANDOM10 and draws fixed12 once. A and B M12 may differ; persist both and never form A-vs-B paired effects. Every compared B allocation shares its B M12. No eligible reference can overlap an evaluated view.

Each candidate map uses the cached large/mid/patch features and lm/mm masks, original median memory/cosine matching/harmonic patch aggregation/top25% column aggregation. Same V scores feed all A operators. Global pixel start=60j, L=60(nB−1)+240, covered=28+7(nB−1), time coordinate x=t(L−1)/(covered−1). Both interpolation endpoints must be observed; otherwise fine NOT_OBSERVED and full series stays coarse. Zero-coverage pixels stay missing, not zero-normal evidence. Compare complete finite masks as well as finite values; MEAN versus unchanged P0 stitch maxabs≤1e−6. No last-write window assignment, mixed FC/P0 coordinate systems or label-based masking.

Accounting per allocation: deployment unique encoder images `nA+12+|V|` / `nA`, gate≤2.0, typical47/25=1.88. Actual pilot new encodes=0. The all237 embedding cache was produced historically; its existence cannot subsidize a deployment selector/calibrator. Diagnostic work across multiple references/configurations is recorded separately from per-allocation deployment cost. No system-speed claim from encode count; record actual CPU time and peak memory.

Report exact observable time mask counts, pixel/time multiplicity histograms and fraction with≥2 views, P5/S10 support intersections/loss/gain. Nominal P5 union≤175/1680 (10.42%), S10=280/1680 (16.67%): at least37.5% nominal opportunity loss; actual interpolation masks may be smaller. Future label evaluation must include lost anomaly points/events, gained points/events, fully versus partly dropped event locations and full-length AP/F1/coverage including every missed event. An interval is partly dropped if any of its S10-observed positions is lost while some P5 observation remains, even if newly observed positions offset the lost count; fully dropped means S10 had support and P5 has none. Newly observed events mean S10 had no support and P5 has some; gained-point counts separately include gains within already observed intervals. Local-U gains alone never imply deployed gain.

## 5. Fixed operators, fusion and numerical conventions

A operators OWNER/MEAN/MAX/MIN/CENTER/RANDOM_OWNER exactly as proposal. OWNER takes largest `1+min(u,239−u)`, tie smaller view index; CENTER uses those positive weights. RANDOM_OWNER assigns a reproducible priority per connected support component, taking first available view at each pixel; it cannot alter windows/support. No extra consistency candidate. All arrays/threshold statistics use float64 except pinned original token/patch-scoring dtype; variance ddof=0. Nonfinite output or zero affine denominator is terminal.

Key A mechanism check: raw fine AP on identical common U before affine; no positives gives NOT_EVALUABLE, not0. Full-length A: shared `a=std(coarse[U])/std(OWNER[U])`, `b=mean(coarse[U])−a*mean(OWNER[U])`, same a/b for all arms, replacement on U and coarse outside. Report dependence on OWNER-derived scale rather than implying calibration independence.

B primary measures coverage/selection tradeoff. Shared identity replacement a1/b0, same MEAN operator, coarse outside each allocation's own mask. Its quality is labeled `DESCRIPTIVE_IDENTITY_FUSION`; no formal method efficacy/novelty gate based on B AP/F1. No teacher S10 affine and no cross-A/B effect sizes.

EWMA span=max(1,floor(.01T)), pandas ewm(adjust=True). For each phase raw/EWMA, freeze coarse-only numerical `tau=mean(coarse_phase)+Phi^-1(1−alpha)*std(coarse_phase)`; use exactly that scalar for all arms/configurations of that series/phase. Primary alpha=.01, secondary .1/.001 descriptive; strictly score>tau, padding0. No per-arm threshold recomputation, data quantiles or oracle max-alpha selection. Ranking ties use average-precision threshold grouping (all equal scores enter together), not arbitrary point-order tie breaking. No threshold FP guarantee is claimed.

## 6. Output contract and interpretation

Private run output remains on kuo outside both the repository and fixed input root, containing a manifest (source/cache/current coarse hashes, auth ID, reference lists, allocation lists, a/b, masks/counts, numerical taus, costs, package versions, timings and stages), per-series metrics, aggregate summary and permanent claim. Main files are `run_manifest.json`, `no_label_preflight.json`, `h4_aggregate.json` and, on failure, `partial_failure.json`; exact schema and any additional per-series summaries are fixed in source. Commit only reviewed aggregate outputs in a later result commit; no raw scores, tokens, timestamps, labels, event coordinates or original images. Partial/error outputs retain completed stages and NOT_ASSESSED for later stages.

For each series: fine common-U raw AP; full-length coarse and each A/B raw AP and post-EWMA AP; Orion unweighted public-entry TP/FP/FN/P/R/F1 with inclusive event endpoints; event interval coverage and point coverage; predicted interval count, positive-time fraction; mask/coverage opportunity costs. Event interval coverage is the mean, over true intervals e, of the fraction of e's points alerted; the gate uses its macro mean over series. Any-hit event fraction and pooled positive-point coverage are separate named outputs, not substitutes for interval coverage. Orion event counts are **not** one-to-one interval matching and cannot alone certify localization. All-series summaries give macro AP, pooled event counts/F1 and leave-TS5-out versions; no significance/confirm claim.

Primary MEAN−OWNER diagnosis uses fine-only common-U raw AP: signed mean difference magnitude≥.02, ≥4/5 same-sign series, leave-TS5-out same direction. Classify HELPS/HARMS/NO_ACTIONABLE, preserve undefined denominator or no-positive cases explicitly. Report full-length OWNER-affine signed contrast separately as conditional corroboration; disagreement does not erase the uncalibrated finding. This refines the design proposal's full-length primary in response to reviewer P1; no result has been observed to choose it.

A positive method-benefit screen additionally requires post AP and pooled event F1≥OWNER−.02, FP≤max(1.2×OWNER FP,OWNER FP+2), event coverage≥OWNER−.05. CENTER is secondary, needs raw AP improvement≥.02 over MEAN/MAX/MIN/RANDOM_OWNER plus same alert safeguards. These are continuation screens, not new-method acceptance. Mature-operator effects remain `H4_MECHANISM_OBSERVED_LOW_NOVELTY`; negative mean effects remain useful mechanism evidence but never method PASS. B opportunity loss or S10 dominance prevents calling P5 an O1 success; identity-fusion dominance is descriptive, and formal deployment efficacy remains unassessed until a same-cost alignment method is separately frozen.

NAB Art and AdEx guardrails individually `NOT_ASSESSED`, no sparse-quality substitution from S2 full-memory CF; heldout/new-method confirm `NOT_ASSESSED`. Only five repeatedly explored A3 samples. No result authorizes a new variant, GPU, data acquisition or independent confirm.

## 7. Preparation verification and future invocation

Allowed now: run local unittest/pytest fixtures and `python h4_cpu_harness.py selftest` (or `prepare`) using algebraic vectors and temporary geometry only. They must not open a private root, call scorer/encoder or compute a real-label quality metric. Unit tests may use explicit event-count identities to validate evaluator plumbing; they are not simulated anomalies, model runs or new experimental evidence. Successful mock parity proves implementation geometry on those fixtures, not private-cache validity or method quality.

Future review-only invocation shape (requires externally issued grant; **do not execute now**):

```text
timeout --signal=TERM --kill-after=10s 900s python h4_cpu_harness.py run \
  --execute-authorized --authorization-json <owner-grant.json> \
  --out <fresh-private-output>
```

Invoke the harness from its tracked location in the clean sealed checkout; project root is derived from that path. Private input roots are fixed constants, with no CLI override. The displayed lines form one invocation. GNU timeout availability is a future execution prerequisite, not permission to install it or run now.

Do not create a grant while sealing. A protocol review may require amendment in a new pre-run commit; it still cannot unlock run without explicit owner authorization. Any future consumed claim failure is terminal and requires a new owner decision, not automatic retry. PR21 remains Draft, Issue20 open; protocol preparation is the entire authorized deliverable.


## Post-pilot repair amendment — 2026-10-25

The original sealed `06b158f` pilot consumed the permanent claim and terminated `H4_TECH_BLOCKED` before labels, as preserved in [H4_CPU_RESULT.md](H4_CPU_RESULT.md). The owner subsequently instructed “請自行修正”. This amendment permits the bounded bookkeeping fix and local no-label regression verification: `_preflight_summary` reads selection metadata from the original geometry records for completed score records. Research arms, allocations, metrics, thresholds, seeds, budgets, source/cache pins and execution barriers are unchanged.

This revised seal supersedes the source hashes only for future review; it does not retroactively replace the failed run's seal. No new grant, private scoring, claim removal, alternate claim path or retry is authorized by this amendment. A new execution requires a separate owner decision and an explicitly reviewed claim-handling protocol; the existing permanent claim remains enforced. The original protocol, tests and seal are recoverable at `06b158f5fa18cc01df388897cb4b51e00afc8fce`.


## Owner-authorized second attempt — 2026-10-25

After the repaired `eabdcc4` was pushed, the owner explicitly instructed “直接授權cpu pilot”. This new decision authorizes exactly one second cached-CPU pilot of the same five A3 series and research configuration. It supersedes the preceding amendment's pending-authorization state only for this one attempt. No new scoring patch, seed, threshold, budget, arm or evaluator is introduced.

Claim handling is explicit: retain the original `RUN/h4_cpu_pilot_once.claim` byte-for-byte (SHA-256 `301a30aee487937c4b0f3977291daac0a8eb3b6414e8f2c7f5fceb98f403a8c6`) and all attempt1 evidence. Attempt2 exclusively creates the new fixed `RUN/h4_cpu_pilot_attempt2_once.claim` using the existing O_EXCL path before private reads. This claim is permanent across output paths/grants/revisions for attempt2; failure, timeout or success consumes it, and any third invocation is refused. It is not a generic configurable retry mechanism. The operator verifies the original claim hash and absence of the new marker before invocation and retains both afterward.

The amended source/protocol/seal must be locally tested, independently reviewed and pushed before granting its exact commit/hash values. Use a fresh external output directory, four CPU threads, zero encoder forwards and the same outer GNU timeout TERM900s/KILL+10s. Any new technical failure is terminal: preserve partials, no automatic repair or third attempt. PR21 stays Draft; Issue20 stays open; n5 exploratory and NAB/A4/confirm NOT_ASSESSED boundaries remain.
