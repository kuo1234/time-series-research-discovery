# PR #123 P0 LAYER handoff — index and SHA only

- Run: `S12-X-LAYER-FP32-v1-fcbb10b95707`
- Scope: 109 E1 series / 9 source groups only.
- Large artifacts remain on kuo: `/home/p76141495/layer_handoff_s12_layer_20261217`.
- Full manifest: `/home/p76141495/layer_handoff_s12_layer_20261217/handoff_index.json` (3,991 bytes, SHA-256 `03a9dad5d57c5157a58d1f8ce8577632f269e4d4181e85e770aae89a0d12b22c`).
- Complete report: `/home/p76141495/tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_X/LAYER/REPORT.md` (14,994 bytes, SHA-256 `81e346ba9cd0734dac533b704aac996304d8968b860987f70ddd4acb2e88432c`).

|Artifact|Bytes|SHA-256|kuo path|
|---|---:|---|---|
| `A_arms.csv` | 28,471 | `703ef0c8db741e1c6ccd1f006594b8078864778c092a08f4aff0a69c9d7fc0fc` | `/home/p76141495/layer_handoff_s12_layer_20261217/A_arms.csv` |
| `B_series_arms.csv` | 1,953,954 | `e7149079d79dc69da2ebe3ba6077b98ba753a0e36615ea41101872a68d00f056` | `/home/p76141495/layer_handoff_s12_layer_20261217/B_series_arms.csv` |
| `candidate_scores.f64le.bin` | 12,550,440 | `28309d12bc66f93dccddb588558fbb454438909681b9b4530d4aadd447c26f92` | `/home/p76141495/layer_handoff_s12_layer_20261217/candidate_scores.f64le.bin` |
| `candidate_scores.index.json` | 1,355,934 | `f419d66dd15c995b9ce6ed841648857e134213d9c638692fcbcb8aef14868210` | `/home/p76141495/layer_handoff_s12_layer_20261217/candidate_scores.index.json` |
| `candidate_records.csv.gz` | 35,160,433 | `25f14a5caa4d8efb9e80c29424954a2f491ab435d3b5666223b7c0afcae36ca3` | `/home/p76141495/layer_handoff_s12_layer_20261217/candidate_records.csv.gz` |
| `event_candidates.csv.gz` | 49,113 | `e8d96ad11a90b9b8aeff117b3c3b2e60e725ee81d7454150ee64b43ff576b8cc` | `/home/p76141495/layer_handoff_s12_layer_20261217/event_candidates.csv.gz` |
| `paired_event_details.csv.gz` | 13,464 | `23e0f839be89bbae29a4ebf1ae1559fd4a54c722de730a0aa729d1cc7a90522f` | `/home/p76141495/layer_handoff_s12_layer_20261217/paired_event_details.csv.gz` |
| `paired_group_results.csv` | 13,201 | `70d460fa2e2b35ddb52ce74a433990433cc82ac267c44b2ac3b85031f8aa3300` | `/home/p76141495/layer_handoff_s12_layer_20261217/paired_group_results.csv` |
| `leave_one_group_out.csv` | 15,665 | `4e3ac6666e69ed39fc1f15c55291c106967b0c3d977e4e54ead32259b8bc1397` | `/home/p76141495/layer_handoff_s12_layer_20261217/leave_one_group_out.csv` |

Candidate arrays use little-endian float64; offsets, shapes, per-array hashes, candidate starts, NMS ranks, event ranks, paired results, and leave-one-group-out rows are specified in `handoff_index.json` and its referenced files. No E0, EDB, CONFIRM, raw tokens, or model weights are included.
