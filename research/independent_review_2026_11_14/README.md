# Independent adversarial review of PR #76 (ViT4TS / OEWK / G2) — 2026-11-14

Branch `research/independent-review-2026-11-14`, stacked on `codex/tsad-next-round-71-75` @ `ef9785b`. Draft only; not for
merge into main. Nothing under `research/next_round_2026_11_13/` or any other existing path is modified.

| Start here | |
|---|---|
| [`INDEPENDENT_REVIEW.md`](INDEPENDENT_REVIEW.md) | Owner-facing report (繁體中文): verdict, critical findings, missed opportunities, ranked candidates, experiments, GO/NO-GO, self-review |
| [`eread/EREAD_RESULT.md`](eread/EREAD_RESULT.md) | E-READ: factorial test of where local anomaly information is lost (pre-registered; internal hold-out) |
| [`eframe/EFRAME_RESULT.md`](eframe/EFRAME_RESULT.md) | E-FRAME: axis-frame render test (pre-registered; `FRAME_NO_GO`) |
| [`audits/`](audits/) | Four independent sub-agent audits (G2 code; feature/readout chain; prior-experiment trace; prior art) with their declared limits |
| [`MANIFEST.sha256`](MANIFEST.sha256) | SHA-256 of every file in this directory |

Order of records: `eread/EREAD_PROTOCOL.md` (seal) → `EREAD_AMENDMENT_1.md` → `EREAD_FREEZE.md` → `results/hold/` →
`EREAD_ADDENDUM_A_POSTHOC_CONTROLS.md` → `EREAD_ADDENDUM_B_POSTHOC_TRIVIEW.md` → `eframe/EFRAME_PROTOCOL.md` (seal) →
`eframe/EFRAME_RESULT.md`. Failed and stopped attempts are kept: the E-READ evaluator-parity TECH_STOP (Amendment 1) and
the E-FRAME smoke attempt with a wrong frame check (`EFRAME_PROTOCOL.md` §6).

`eread/eread_metrics.py` in the tree is the amended version (Amendment 1); the sealed version is at commit `bea3e36`.
All real data used here were previously exposed; every result is exploratory. Reserved G2 seeds 7201–7220 were not opened.
